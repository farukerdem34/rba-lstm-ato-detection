"""Thin Streamlit-cached wrappers around core artifact and evaluation functions."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st

from app.utils.i18n import (
    format_explanation_summary_localized,
    t,
    translate_rule_text,
)
from core.artifacts import (
    DEFAULT_DATA_DIR,
    DEFAULT_LOCAL_CSV,
    DEFAULT_MODEL_DIR,
    DEFAULT_PROCESSED_DIR,
    artifact_dirs_for_parquet,
    clear_model_artifacts,
    detect_local_csv,
    discover_parquet_files,
    has_model_artifacts,
    has_processed_artifacts,
    has_siem_artifacts,
    siem_dir_for_parquet,
)
from core.evaluate import (
    align_test_window_context,
    compute_sigma_sweep_rows,
    compute_test_errors,
    run_full_evaluation,
)
from core.extract import list_all_user_ids, list_candidate_users
from core.preprocess import build_features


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
    """Format core evaluation results, localized explanations, and aligned session context for UI display."""
    metrics = run_full_evaluation(
        eval_bundle,
        sigma=sigma,
        processed_dir=processed_dir,
        decision_mode=decision_mode,
        enable_rule_escalation=enable_rule_escalation,
        top_k=3,
    )
    test_errors = eval_bundle["test_errors"]
    y_test = eval_bundle["y_test"]
    meta = eval_bundle["meta"]
    threshold = metrics["threshold"]
    percentiles = metrics["percentiles"]
    decisions = metrics["decisions"]
    explanations = metrics["explanations"]

    reason_summaries = []
    for dec, reasons in zip(decisions, explanations):
        summary = format_explanation_summary_localized(reasons, max_items=3)
        if dec["triggered_rules"]:
            localized_rules = [translate_rule_text(r) for r in dec["triggered_rules"]]
            summary = f"{summary} | {'; '.join(localized_rules)}"
        reason_summaries.append(summary)

    n_windows = len(test_errors)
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

    input_parquet = meta.get("input_parquet")
    raw_df = load_user_parquet(input_parquet) if input_parquet and os.path.isfile(input_parquet) else None
    ctx_pd = align_test_window_context(meta, n_windows, raw_df=raw_df)
    if ctx_pd is not None:
        window_df = pd.concat([window_df, ctx_pd], axis=1)

    return window_df, metrics


def compute_sigma_sweep(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    sigmas: np.ndarray | None = None,
    sampling: str = "linear",
    sigma_max: float = 20.0,
) -> pd.DataFrame:
    """Format core threshold sensitivity rows with localized detection status."""
    raw_rows = compute_sigma_sweep_rows(
        test_errors,
        val_errors,
        y_test,
        sigmas=sigmas,
        sampling=sampling,
        sigma_max=sigma_max,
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


__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_LOCAL_CSV",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_PROCESSED_DIR",
    "artifact_dirs_for_parquet",
    "build_test_window_table",
    "clear_artifact_caches",
    "clear_model_artifacts",
    "compute_sigma_sweep",
    "detect_local_csv",
    "discover_parquet_files",
    "has_model_artifacts",
    "has_processed_artifacts",
    "has_siem_artifacts",
    "load_all_user_ids",
    "load_candidate_users",
    "load_engineered_features",
    "load_evaluation_bundle",
    "load_model_config",
    "load_processed_meta",
    "load_user_parquet",
    "siem_dir_for_parquet",
]
