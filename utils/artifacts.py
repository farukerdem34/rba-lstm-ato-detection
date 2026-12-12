"""Cached artifact loaders and workspace discovery helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st

from src.evaluate import compute_test_errors, evaluate_predictions
from src.extract_user import list_candidate_users
from src.preprocess import build_features, compute_split_indices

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


@st.cache_data(show_spinner="Aday kullanıcılar taranıyor...")
def load_candidate_users(
    csv_path: str,
    min_logins: int = 100,
    top_k: int | None = 10,
) -> pd.DataFrame:
    """Scan RBA CSV for ATO-containing candidate users and cache the result."""
    return list_candidate_users(csv_path, min_logins=min_logins, top_k=top_k).to_pandas()


@st.cache_data(show_spinner="Kullanıcı oturumları yükleniyor...")
def load_user_parquet(parquet_path: str) -> pl.DataFrame:
    """Load a single-user Parquet file."""
    return pl.read_parquet(parquet_path)


@st.cache_data(show_spinner="Nedensel öznitelikler hesaplanıyor...")
def load_engineered_features(
    parquet_path: str,
    fail_window: int = 5,
    fast_switch_sec: int = 7200,
) -> pl.DataFrame:
    """Load a user Parquet file and compute causal behavioral features."""
    raw_df = pl.read_parquet(parquet_path)
    return build_features(raw_df, fail_window=fail_window, fast_switch_sec=fast_switch_sec)


@st.cache_data(show_spinner=False)
def load_processed_meta(processed_dir: str = DEFAULT_PROCESSED_DIR) -> dict:
    """Load preprocessing metadata JSON."""
    with open(os.path.join(processed_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_model_config(model_dir: str = DEFAULT_MODEL_DIR) -> dict:
    """Load model training configuration and loss history."""
    with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner="Test pencereleri değerlendiriliyor...")
def load_evaluation_bundle(
    processed_dir: str = DEFAULT_PROCESSED_DIR,
    model_dir: str = DEFAULT_MODEL_DIR,
    batch_size: int = 32,
) -> dict:
    """Run model inference on test windows and cache reconstruction errors."""
    return compute_test_errors(
        data_dir=processed_dir,
        model_dir=model_dir,
        batch_size=batch_size,
    )


def build_test_window_table(
    eval_bundle: dict,
    sigma: float,
) -> tuple[pd.DataFrame, dict]:
    """Combine test reconstruction errors with session metadata for inspection."""
    test_errors = eval_bundle["test_errors"]
    val_errors = eval_bundle["val_errors"]
    y_test = eval_bundle["y_test"]
    meta = eval_bundle["meta"]

    metrics = evaluate_predictions(test_errors, val_errors, y_test, sigma=sigma)
    threshold = metrics["threshold"]

    n_windows = len(test_errors)
    window_df = pd.DataFrame(
        {
            "window_idx": np.arange(n_windows, dtype=int),
            "mse": np.round(test_errors, 6),
            "is_ato": y_test.astype(int),
            "flagged": (test_errors > threshold).astype(int),
            "status": np.where(
                y_test == 1,
                "ATO",
                np.where(test_errors > threshold, "False alarm", "Normal"),
            ),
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
        test_raw = (
            raw_df.with_columns(
                pl.col("Login Timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S%.f")
            )
            .sort("Login Timestamp")
            .slice(val_end_idx + seq_len - 1, n_windows)
        )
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
) -> pd.DataFrame:
    """Evaluate threshold sensitivity across a grid of sigma multipliers."""
    if sigmas is None:
        sigmas = np.round(np.arange(0.5, 6.25, 0.25), 2)

    rows = []
    for s in sigmas:
        m = evaluate_predictions(test_errors, val_errors, y_test, sigma=float(s))
        rows.append(
            {
                "sigma": float(s),
                "threshold": round(m["threshold"], 5),
                "far_pct": round(m["far"] * 100.0, 2),
                "flagged_count": m["flagged_count"],
                "ato_detected": 100.0 if m["detected"] else 0.0,
                "ato_status": "Tespit edildi" if m["detected"] else "Kaçırıldı",
            }
        )
    return pd.DataFrame(rows)


def clear_artifact_caches() -> None:
    """Clear artifact caches after generating new parquets, tensors, or models."""
    for fn in (
        load_user_parquet,
        load_engineered_features,
        load_processed_meta,
        load_model_config,
        load_evaluation_bundle,
    ):
        fn.clear()
