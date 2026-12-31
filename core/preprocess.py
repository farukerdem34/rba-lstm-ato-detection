"""Profile-driven causal preprocessing, adaptive chronological splitting, and 3D windowing."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.preprocessing import StandardScaler

from core.features import FeatureEngine, normalize_binary_series, parse_timestamp_column
from core.schema import DatasetProfile


def load_sorted_entity_parquet(parquet_path: str, profile: DatasetProfile) -> pl.DataFrame:
    """Read a single-entity Parquet file and return it chronologically sorted by profile.timestamp_col."""
    return parse_timestamp_column(pl.read_parquet(parquet_path), profile)


def build_features(
    df: pl.DataFrame,
    profile: DatasetProfile,
    *,
    fail_window: int = 5,
    fast_switch_sec: int = 7200,
) -> tuple[pl.DataFrame, list[str], list[str]]:
    """Run profile-driven causal feature engineering and return (engineered_df, num_cols, cat_cols)."""
    engine = FeatureEngine(profile, fail_window=fail_window, fast_switch_sec=fast_switch_sec)
    feat_df = engine.transform_batch(df)
    return feat_df, engine.num_cols, engine.cat_cols


def create_windows(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    y: np.ndarray,
    seq_len: int,
    *,
    allow_pad: bool = False,
    exclude_any_positive: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create sliding 3D tensors (N, seq_len, num_dim), (N, seq_len, cat_dim), and end-of-window y."""
    n = len(X_num)
    cat_dim = X_cat.shape[1] if X_cat.ndim == 2 else 0
    if n < seq_len:
        if not allow_pad or n == 0:
            raise ValueError(f"Sequence length ({n}) is smaller than window size ({seq_len}).")
        pad = seq_len - n
        X_num = np.concatenate([np.repeat(X_num[:1], pad, axis=0), X_num], axis=0)
        if cat_dim > 0:
            X_cat = np.concatenate([np.repeat(X_cat[:1], pad, axis=0), X_cat], axis=0)
        else:
            X_cat = np.zeros((len(X_num), 0), dtype=np.int64)
        pad_label = -1 if int(y[0]) < 0 else 0
        y = np.concatenate([np.full(pad, pad_label, dtype=y.dtype), y], axis=0)

    X_num_win = (
        np.lib.stride_tricks.sliding_window_view(X_num, seq_len, axis=0)
        .swapaxes(1, 2)
        .astype(np.float32, copy=True)
    )
    if cat_dim > 0:
        X_cat_win = (
            np.lib.stride_tricks.sliding_window_view(X_cat, seq_len, axis=0)
            .swapaxes(1, 2)
            .astype(np.int64, copy=True)
        )
    else:
        X_cat_win = np.zeros((len(X_num_win), seq_len, 0), dtype=np.int64)

    y_win_matrix = np.lib.stride_tricks.sliding_window_view(y, seq_len, axis=0)
    y_win = y[seq_len - 1 :].astype(np.float32, copy=True)

    if exclude_any_positive and len(y_win_matrix) > 0:
        clean_mask = ~np.any(y_win_matrix == 1, axis=1)
        if not np.any(clean_mask):
            raise ValueError(
                f"No anomaly-free windows of length {seq_len} remain after filtering positive labels."
            )
        X_num_win = X_num_win[clean_mask]
        X_cat_win = X_cat_win[clean_mask]
        y_win = y_win[clean_mask]

    return (
        torch.from_numpy(np.ascontiguousarray(X_num_win, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(X_cat_win, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(y_win, dtype=np.float32)),
    )


def compute_split_indices(
    df: pl.DataFrame,
    profile: DatasetProfile,
    *,
    seq_len: int = 10,
    train_ratio: float = 0.8,
    test_buffer: int = 30,
    strict: bool = False,
) -> dict[str, Any]:
    """Compute leakage-free chronological Train/Val/Test boundaries adapting to label presence & layout."""
    total_rows = df.height
    if total_rows == 0:
        raise ValueError("Dataset is empty; at least 1 event is required.")

    effective_buffer = max(int(test_buffer), int(seq_len))
    has_label_col = bool(profile.label_col and profile.label_col in df.columns)
    pos_indices: list[int] = []
    if has_label_col:
        lbl = normalize_binary_series(df[profile.label_col])  # type: ignore[index]
        pos_indices = [i for i, v in enumerate(lbl.to_list()) if int(v) == 1]

    first_anomaly_idx: int | None = pos_indices[0] if pos_indices else None
    policy = profile.split_policy

    # Choose effective split strategy
    if not has_label_col or first_anomaly_idx is None or policy == "chronological_tail":
        strategy = "chronological_tail"
        filter_train_val_anomalies = bool(has_label_col and pos_indices)
        anchor_idx = total_rows
    elif policy == "chronological_filter":
        strategy = "chronological_filter"
        filter_train_val_anomalies = True
        anchor_idx = total_rows
    elif policy == "pre_anomaly_anchor":
        strategy = "pre_anomaly_anchor"
        filter_train_val_anomalies = False
        anchor_idx = first_anomaly_idx
    else:
        # policy == "auto": use pre_anomaly_anchor if clean prefix can support Train+Val+Buffer,
        # otherwise use chronological_filter (filtering anomalous windows out of Train/Val only).
        if first_anomaly_idx >= effective_buffer + seq_len * 2:
            strategy = "pre_anomaly_anchor"
            filter_train_val_anomalies = False
            anchor_idx = first_anomaly_idx
        else:
            strategy = "chronological_filter"
            filter_train_val_anomalies = True
            anchor_idx = total_rows

    val_end_idx = anchor_idx - effective_buffer
    train_end_idx = int(val_end_idx * train_ratio) if val_end_idx > 0 else 0

    if (
        val_end_idx >= seq_len * 2
        and train_end_idx >= seq_len
        and (val_end_idx - train_end_idx) >= seq_len
    ):
        return {
            "strategy": strategy,
            "has_labels": has_label_col,
            "anomaly_count": len(pos_indices),
            "first_anomaly_idx": first_anomaly_idx,
            "filter_train_val_anomalies": filter_train_val_anomalies,
            "train_end_idx": train_end_idx,
            "val_end_idx": val_end_idx,
            "total_rows": total_rows,
            "adapted": False,
        }

    if strict:
        raise ValueError(
            f"Insufficient history ({anchor_idx} rows before anchor) for seq_len={seq_len}, "
            f"test_buffer={effective_buffer}, train_ratio={train_ratio}."
        )

    # Adaptive chronological fallback for short-history entities
    if anchor_idx >= 3:
        eff_buf = min(effective_buffer, max(1, anchor_idx // 4))
        val_end_idx = anchor_idx - eff_buf
        train_end_idx = max(1, min(val_end_idx - 1, round(val_end_idx * train_ratio)))
    elif anchor_idx == 2:
        train_end_idx, val_end_idx = (1, 2) if (first_anomaly_idx is not None and strategy == "pre_anomaly_anchor") else (1, 1)
    elif anchor_idx == 1:
        train_end_idx, val_end_idx = 1, 1
    else:
        train_end_idx, val_end_idx = 0, 0

    return {
        "strategy": strategy,
        "has_labels": has_label_col,
        "anomaly_count": len(pos_indices),
        "first_anomaly_idx": first_anomaly_idx,
        "filter_train_val_anomalies": filter_train_val_anomalies,
        "train_end_idx": train_end_idx,
        "val_end_idx": val_end_idx,
        "total_rows": total_rows,
        "adapted": True,
    }


def run_preprocessing(
    input_parquet: str,
    profile: DatasetProfile,
    output_dir: str,
    *,
    seq_len: int = 10,
    train_ratio: float = 0.8,
    test_buffer: int = 30,
    fail_window: int = 5,
    fast_switch_sec: int = 7200,
) -> dict[str, Any]:
    """Run profile-driven causal feature engineering, leakage-free scaling/vocab, and 3D windowing."""
    if test_buffer < seq_len:
        raise ValueError(f"test_buffer ({test_buffer}) must be >= seq_len ({seq_len}).")

    os.makedirs(output_dir, exist_ok=True)
    raw_df = pl.read_parquet(input_parquet)
    df, num_cols, cat_cols = build_features(
        raw_df,
        profile,
        fail_window=fail_window,
        fast_switch_sec=fast_switch_sec,
    )

    splits = compute_split_indices(
        df,
        profile,
        seq_len=seq_len,
        train_ratio=train_ratio,
        test_buffer=test_buffer,
    )
    train_end_idx = int(splits["train_end_idx"])
    val_end_idx = int(splits["val_end_idx"])
    adapted = bool(splits["adapted"])
    has_labels = bool(splits["has_labels"])
    filter_tv = bool(splits["filter_train_val_anomalies"])
    label_col = profile.label_col if has_labels else None

    train_df = df.slice(0, train_end_idx)
    val_df = df.slice(train_end_idx, max(0, val_end_idx - train_end_idx))
    test_df = df.slice(val_end_idx, df.height - val_end_idx)

    test_left_context = 0
    test_left_pad = 0
    if adapted:
        pre_val_df = df.slice(0, val_end_idx) if val_end_idx > 0 else df.slice(0, 0)
        normal_pre_val = pre_val_df.filter(pl.col(label_col) == 0) if (label_col and not pre_val_df.is_empty()) else pre_val_df
        fallback_normal = (
            normal_pre_val.slice(0, 1)
            if normal_pre_val.height > 0
            else (pre_val_df.slice(0, 1) if pre_val_df.height > 0 else df.slice(0, 1))
        )
        if train_df.is_empty():
            train_df = fallback_normal
        if val_df.is_empty():
            if train_df.height >= 2:
                split_pt = max(1, min(train_df.height - 1, int(train_df.height * 0.8)))
                val_df = train_df.slice(split_pt, train_df.height - split_pt)
                train_df = train_df.slice(0, split_pt)
            else:
                val_df = train_df
        if test_df.is_empty():
            test_df = df.slice(df.height - 1, 1)
        elif seq_len > 1:
            # Guarantee seq_len - 1 causal left context so ATO events at the start of test_df are never dropped
            test_left_context = min(val_end_idx, seq_len - 1)
            test_df = df.slice(val_end_idx - test_left_context, df.height - (val_end_idx - test_left_context))
            test_left_pad = (seq_len - 1) - test_left_context
    splits["test_left_context"] = int(test_left_context)
    splits["test_left_pad"] = int(test_left_pad)

    # Fit StandardScaler and categorical vocab exclusively on normal Train rows (zero leakage!)
    normal_train_df = train_df.filter(pl.col(label_col) == 0) if label_col else None
    fit_df = normal_train_df if (normal_train_df is not None and normal_train_df.height > 0) else train_df
    scaler = StandardScaler()
    scaler.fit(fit_df.select(num_cols).to_numpy().astype(np.float64))
    scaler.scale_ = np.maximum(scaler.scale_, np.maximum(1e-3, 1e-4 * np.abs(scaler.mean_)))

    vocab: dict[str, dict[str, int]] = {col: {"<UNK>": 0} for col in cat_cols}
    for col in cat_cols:
        for idx, val in enumerate(fit_df[col].cast(pl.String).unique().sort().to_list(), start=1):
            vocab[col][val] = idx

    def _transform_split(
        split_df: pl.DataFrame,
        *,
        allow_pad: bool = False,
        exclude_any_positive: bool = False,
        left_pad: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        X_num = scaler.transform(split_df.select(num_cols).to_numpy().astype(np.float64))
        X_cat = np.zeros((split_df.height, len(cat_cols)), dtype=np.int64)
        for i, col in enumerate(cat_cols):
            vals = split_df[col].cast(pl.String).to_list()
            X_cat[:, i] = [vocab[col].get(v, 0) for v in vals]
        if label_col is not None:
            y = split_df[label_col].to_numpy().astype(np.int64)
        else:
            y = np.full(split_df.height, -1, dtype=np.int64)
        if left_pad > 0 and len(X_num) > 0:
            X_num = np.concatenate([np.repeat(X_num[:1], left_pad, axis=0), X_num], axis=0)
            if X_cat.shape[1] > 0:
                X_cat = np.concatenate([np.repeat(X_cat[:1], left_pad, axis=0), X_cat], axis=0)
            else:
                X_cat = np.zeros((len(X_num), 0), dtype=np.int64)
            pad_label = -1 if int(y[0]) < 0 else 0
            y = np.concatenate([np.full(left_pad, pad_label, dtype=y.dtype), y], axis=0)
        return create_windows(
            X_num,
            X_cat,
            y,
            seq_len,
            allow_pad=allow_pad,
            exclude_any_positive=exclude_any_positive,
        )

    train_tensors = _transform_split(train_df, allow_pad=adapted, exclude_any_positive=filter_tv)
    val_tensors = _transform_split(val_df, allow_pad=adapted, exclude_any_positive=filter_tv)
    test_tensors = _transform_split(
        test_df,
        allow_pad=adapted,
        exclude_any_positive=False,
        left_pad=test_left_pad,
    )

    torch.save({"X_num": train_tensors[0], "X_cat": train_tensors[1], "y": train_tensors[2]}, os.path.join(output_dir, "train.pt"))
    torch.save({"X_num": val_tensors[0], "X_cat": val_tensors[1], "y": val_tensors[2]}, os.path.join(output_dir, "val.pt"))
    torch.save({"X_num": test_tensors[0], "X_cat": test_tensors[1], "y": test_tensors[2]}, os.path.join(output_dir, "test.pt"))

    meta: dict[str, Any] = {
        "input_parquet": os.path.abspath(input_parquet),
        "profile_id": profile.profile_id,
        "profile_hash": profile.schema_hash(),
        "profile": profile.to_dict(),
        "has_labels": has_labels,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cat_dims": [len(vocab[c]) for c in cat_cols],
        "seq_len": int(seq_len),
        "train_ratio": float(train_ratio),
        "test_buffer": int(test_buffer),
        "fail_window": int(fail_window),
        "fast_switch_sec": int(fast_switch_sec),
        "splits": splits,
        "window_counts": {
            "train": len(train_tensors[0]),
            "val": len(val_tensors[0]),
            "test": len(test_tensors[0]),
        },
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "vocab": vocab,
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta
