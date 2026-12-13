"""Cached artifact loaders and workspace discovery helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st

from app.utils.i18n import (
    format_explanation_summary_localized,
    t,
    translate_rule_text,
)
from core.decision import (
    DecisionConfig,
    build_feature_rows_from_scaled,
    decide_batch,
    summarize_decisions,
)
from core.evaluate import compute_test_errors, compute_threshold_sweep, evaluate_predictions
from core.explain import explain_all_windows, load_scaler
from core.extract import list_all_user_ids, list_candidate_users
from core.preprocess import build_features, compute_split_indices, ensure_datetime_timestamp

DEFAULT_DATA_DIR = "data"
DEFAULT_PROCESSED_DIR = "artifacts/processed"
DEFAULT_MODEL_DIR = "artifacts/model"
DEFAULT_LOCAL_CSV = "rba-data/rba-dataset.csv"


def detect_local_csv() -> str | None:
    """Return the local RBA CSV path if present."""
    return DEFAULT_LOCAL_CSV if os.path.isfile(DEFAULT_LOCAL_CSV) else None


def discover_parquet_files(data_dir: str = DEFAULT_DATA_DIR) -> list[str]:
    """List extracted single-user Parquet files sorted by name."""
    base = Path(data_dir)
    if not base.is_dir():
        return []
    return sorted(str(p) for p in base.glob("*.parquet"))


def artifact_dirs_for_parquet(parquet_path: str | None) -> tuple[str | None, str | None]:
    """Return isolated (processed_dir, model_dir) paths scoped to a specific Parquet file."""
    if not parquet_path:
        return None, None
    stem = Path(parquet_path).stem
    base = os.path.join("artifacts", stem)
    return os.path.join(base, "processed"), os.path.join(base, "model")


def siem_dir_for_parquet(parquet_path: str | None) -> str | None:
    """Return isolated SIEM-only directory for a Parquet file, separate from Model & Analysis."""
    if not parquet_path:
        return None
    return os.path.join("artifacts", "siem", Path(parquet_path).stem)


def has_siem_artifacts(siem_dir: str | None) -> bool:
    """Check whether SIEM-only preprocessing metadata exists."""
    return bool(siem_dir and os.path.isfile(os.path.join(siem_dir, "siem_meta.json")))


def has_processed_artifacts(processed_dir: str | None = DEFAULT_PROCESSED_DIR) -> bool:
    """Check whether required preprocessed tensor and metadata files exist."""
    if not processed_dir:
        return False
    required = ("meta.json", "train.pt", "val.pt", "test.pt")
    return all(os.path.isfile(os.path.join(processed_dir, name)) for name in required)


def has_model_artifacts(model_dir: str | None = DEFAULT_MODEL_DIR) -> bool:
    """Check whether trained model weights, config, and validation errors exist."""
    if not model_dir:
        return False
    required = ("best_model.pt", "model_config.json", "val_errors.npy")
    return all(os.path.isfile(os.path.join(model_dir, name)) for name in required)


@st.cache_data(show_spinner=False)
def load_candidate_users(
    csv_path: str,
    min_logins: int = 100,
    top_k: int | None = 10,
) -> pd.DataFrame:
    """Scan RBA CSV for ATO-containing candidate users and cache the result."""
    return list_candidate_users(csv_path, min_logins=min_logins, top_k=top_k).to_pandas()


@st.cache_data(show_spinner=False)
def load_all_user_ids(csv_path: str) -> np.ndarray:
    """Scan RBA CSV for all unique User IDs and cache them as a compact int64 array."""
    return list_all_user_ids(csv_path).to_numpy()


@st.cache_data(show_spinner=False)
def load_user_parquet(parquet_path: str) -> pl.DataFrame:
    """Load a single-user Parquet file."""
    return pl.read_parquet(parquet_path)


@st.cache_data(show_spinner=False)
def load_engineered_features(
    parquet_path: str,
    fail_window: int = 5,
    fast_switch_sec: int = 7200,
) -> pl.DataFrame:
    """Load a user Parquet file and compute causal behavioral features."""
    raw_df = pl.read_parquet(parquet_path)
    return build_features(raw_df, fail_window=fail_window, fast_switch_sec=fast_switch_sec)


def _file_mtime(path: str) -> float:
    return os.path.getmtime(path) if os.path.isfile(path) else 0.0


@st.cache_data(show_spinner=False)
def _load_processed_meta_cached(processed_dir: str, mtime: float) -> dict:
    _ = mtime
    with open(os.path.join(processed_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_processed_meta(processed_dir: str = DEFAULT_PROCESSED_DIR) -> dict:
    """Load preprocessing metadata JSON (invalidates automatically when meta.json changes)."""
    return _load_processed_meta_cached(processed_dir, _file_mtime(os.path.join(processed_dir, "meta.json")))


@st.cache_data(show_spinner=False)
def _load_model_config_cached(model_dir: str, mtime: float) -> dict:
    _ = mtime
    with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_config(model_dir: str = DEFAULT_MODEL_DIR) -> dict:
    """Load model training configuration and loss history (invalidates on disk update)."""
    return _load_model_config_cached(model_dir, _file_mtime(os.path.join(model_dir, "model_config.json")))


@st.cache_data(show_spinner=False)
def _load_evaluation_bundle_cached(
    processed_dir: str,
    model_dir: str,
    batch_size: int,
    scoring_mode: str,
    meta_mtime: float,
    model_mtime: float,
) -> dict:
    _ = (meta_mtime, model_mtime)
    return compute_test_errors(
        data_dir=processed_dir,
        model_dir=model_dir,
        batch_size=batch_size,
        scoring_mode=scoring_mode,
    )


def load_evaluation_bundle(
    processed_dir: str = DEFAULT_PROCESSED_DIR,
    model_dir: str = DEFAULT_MODEL_DIR,
    batch_size: int = 32,
    scoring_mode: str = "mse",
) -> dict:
    """Run model inference on test windows and cache anomaly scores (invalidates on CLI retrain)."""
    return _load_evaluation_bundle_cached(
        processed_dir,
        model_dir,
        batch_size,
        scoring_mode,
        _file_mtime(os.path.join(processed_dir, "meta.json")),
        _file_mtime(os.path.join(model_dir, "best_model.pt")),
    )


def build_test_window_table(
    eval_bundle: dict,
    sigma: float,
    *,
    processed_dir: str | None = None,
    decision_mode: str = "sigma",
    enable_rule_escalation: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Combine test anomaly scores, 4-tier RBA decisions, explanations, and session metadata."""
    test_errors = eval_bundle["test_errors"]
    val_errors = eval_bundle["val_errors"]
    y_test = eval_bundle["y_test"]
    meta = eval_bundle["meta"]

    metrics = evaluate_predictions(test_errors, val_errors, y_test, sigma=sigma)
    threshold = metrics["threshold"]
    percentiles = metrics["percentiles"]

    scaler = load_scaler(processed_dir) if processed_dir else None
    num_cols = meta["num_cols"]
    feature_rows = build_feature_rows_from_scaled(
        eval_bundle["test_last_inputs"],
        num_cols,
        scaler=scaler,
    )
    decision_cfg = DecisionConfig.from_sigma(
        sigma,
        mode=decision_mode,
        enable_rule_escalation=enable_rule_escalation,
    )
    decisions = decide_batch(test_errors, val_errors, feature_rows=feature_rows, config=decision_cfg)
    explanations = explain_all_windows(
        eval_bundle["test_last_sq_errors"],
        num_cols,
        test_last_inputs=eval_bundle["test_last_inputs"],
        scaler=scaler,
        top_k=3,
    )

    metrics["decisions"] = decisions
    metrics["tier_summary"] = summarize_decisions(decisions)
    metrics["explanations"] = explanations
    metrics["scoring_mode"] = eval_bundle.get("scoring_mode", "mse")

    n_windows = len(test_errors)
    reason_summaries = []
    for dec, reasons in zip(decisions, explanations):
        summary = format_explanation_summary_localized(reasons, max_items=3)
        if dec["triggered_rules"]:
            localized_rules = [translate_rule_text(r) for r in dec["triggered_rules"]]
            summary = f"{summary} | {'; '.join(localized_rules)}"
        reason_summaries.append(summary)

    window_df = pd.DataFrame(
        {
            "window_idx": np.arange(n_windows, dtype=int),
            "score": np.round(test_errors, 6),
            "percentile_pct": np.round(percentiles * 100.0, 1),
            "rba_tier": [d["tier"] for d in decisions],
            "rule_escalated": [d["escalated"] for d in decisions],
            "is_ato": y_test.astype(int),
            "flagged": (test_errors > threshold).astype(int),
            "status": np.where(
                y_test == 1,
                "ATO",
                np.where(test_errors > threshold, "False alarm", "Normal"),
            ),
            "top_reasons": reason_summaries,
        }
    )

    # Enrich with end-of-window session context if the source parquet is available
    input_parquet = meta.get("input_parquet")
    seq_len = int(meta.get("seq_len", 10))
    splits = meta.get("splits")
    if input_parquet and os.path.isfile(input_parquet):
        raw_df = load_user_parquet(input_parquet)
        if splits is None:
            feat_df = build_features(
                raw_df,
                fail_window=int(meta.get("fail_window", 5)),
                fast_switch_sec=int(meta.get("fast_switch_sec", 7200)),
            )
            splits = compute_split_indices(
                feat_df,
                seq_len=seq_len,
                train_ratio=float(meta.get("train_ratio", 0.8)),
                test_buffer=int(meta.get("test_buffer", 30)),
            )
        val_end_idx = int(splits["val_end_idx"])
        sorted_raw = ensure_datetime_timestamp(raw_df)
        test_slice_start = val_end_idx + seq_len - 1
        if test_slice_start + n_windows <= sorted_raw.height:
            test_raw = sorted_raw.slice(test_slice_start, n_windows)
        else:
            test_raw = sorted_raw.slice(max(0, sorted_raw.height - n_windows), n_windows)
        if test_raw.height == n_windows:
            context_cols = [
                c
                for c in (
                    "Login Timestamp",
                    "Country",
                    "City",
                    "ASN",
                    "Device Type",
                    "Login Successful",
                    "Is Attack IP",
                )
                if c in test_raw.columns
            ]
            ctx_pd = test_raw.select(context_cols).to_pandas()
            if "Login Timestamp" in ctx_pd.columns:
                ctx_pd["Login Timestamp"] = ctx_pd["Login Timestamp"].astype(str)
            window_df = pd.concat([window_df, ctx_pd.reset_index(drop=True)], axis=1)

    return window_df, metrics


def compute_sigma_sweep(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    sigmas: np.ndarray | None = None,
    sampling: str = "linear",
    sigma_max: float = 20.0,
) -> pd.DataFrame:
    """Evaluate threshold sensitivity linearly in sigma or logarithmically over score range."""
    eff_max = max(1.0, float(sigma_max))
    if sampling == "log":
        raw_rows = compute_threshold_sweep(
            test_errors,
            val_errors,
            y_test,
            sampling="log",
            sigma_min=0.5,
            sigma_max=eff_max,
            steps=24,
        )
    elif sigmas is None:
        linear_steps = max(23, int(round((eff_max - 0.5) / 0.25)) + 1)
        linear_steps = min(linear_steps, 60)
        raw_rows = compute_threshold_sweep(
            test_errors,
            val_errors,
            y_test,
            sampling="linear",
            sigma_min=0.5,
            sigma_max=eff_max,
            steps=linear_steps,
        )
    else:
        sig_arr = np.asarray(sigmas, dtype=np.float64)
        raw_rows = compute_threshold_sweep(
            test_errors,
            val_errors,
            y_test,
            sampling="linear",
            sigma_min=float(np.min(sig_arr)),
            sigma_max=float(np.max(sig_arr)),
            steps=max(2, len(sig_arr)),
        )

    rows = [
        {
            "sigma": r["sigma"],
            "threshold": round(r["threshold"], 5),
            "far_pct": r["far_pct"],
            "flagged_count": r["flagged_count"],
            "ato_detected": 100.0 if r["detected"] else 0.0,
            "ato_status": t("common.detected") if r["detected"] else t("common.missed"),
            "f2_score": r["f2_score"],
            "f05_score": r["f05_score"],
        }
        for r in raw_rows
    ]
    return pd.DataFrame(rows)


def clear_model_artifacts(model_dir: str | None) -> bool:
    """Remove stale model artifacts from model_dir when preprocessing is re-run."""
    if not model_dir or not os.path.isdir(model_dir):
        return False
    removed = False
    for name in ("best_model.pt", "model_config.json", "val_errors.npy", "val_error_stats.npz"):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            os.remove(path)
            removed = True
    return removed


def clear_artifact_caches() -> None:
    """Clear artifact caches after generating new parquets, tensors, or models."""
    for fn in (
        load_user_parquet,
        load_engineered_features,
        _load_processed_meta_cached,
        _load_model_config_cached,
        _load_evaluation_bundle_cached,
    ):
        fn.clear()
