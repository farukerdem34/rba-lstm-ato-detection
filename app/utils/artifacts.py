"""Thin Streamlit-cached wrappers around PipelineManager and core evaluation functions."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st

from app.utils.i18n import (
    format_explanation_summary_localized,
    get_lang,
    t,
    translate_rule_text,
)
from core.artifacts import (
    DEFAULT_ARTIFACTS_ROOT,
    clear_model_artifacts,
    discover_dataset_ids,
    discover_entity_slugs,
    entity_workspace,
    has_model_artifacts,
    has_processed_artifacts,
    has_siem_artifacts,
)
from core.evaluate import (
    align_test_window_context,
    compute_sigma_sweep_rows,
    compute_test_errors,
    run_full_evaluation,
)
from core.pipeline import PipelineManager
from core.preprocess import build_features
from core.schema import DatasetProfile


def get_pipeline_manager(root_dir: str = DEFAULT_ARTIFACTS_ROOT) -> PipelineManager:
    return PipelineManager(root_dir=root_dir)


def _file_mtime(path: str) -> float:
    return os.path.getmtime(path) if os.path.isfile(path) else 0.0


@st.cache_data(show_spinner=False)
def load_candidate_entities(
    dataset_id: str,
    root_dir: str = DEFAULT_ARTIFACTS_ROOT,
    min_events: int = 20,
    top_k: int | None = 50,
    require_positive_label: bool = False,
) -> pd.DataFrame:
    mgr = PipelineManager(root_dir=root_dir)
    return mgr.list_entities(
        dataset_id,
        min_events=min_events,
        top_k=top_k,
        require_positive_label=require_positive_label,
    ).to_pandas()


@st.cache_data(show_spinner=False)
def _load_entity_parquet_cached(parquet_path: str, mtime: float) -> pl.DataFrame:
    _ = mtime
    return pl.read_parquet(parquet_path)


def load_entity_parquet(parquet_path: str) -> pl.DataFrame:
    return _load_entity_parquet_cached(parquet_path, _file_mtime(parquet_path))


@st.cache_data(show_spinner=False)
def _load_engineered_features_cached(
    parquet_path: str,
    profile_json: str,
    fail_window: int,
    fast_switch_sec: int,
    mtime: float,
) -> tuple[pl.DataFrame, list[str], list[str]]:
    _ = mtime
    prof = DatasetProfile.from_dict(json.loads(profile_json))
    raw_df = pl.read_parquet(parquet_path)
    return build_features(raw_df, prof, fail_window=fail_window, fast_switch_sec=fast_switch_sec)


def load_engineered_features(
    parquet_path: str,
    profile: DatasetProfile,
    fail_window: int = 5,
    fast_switch_sec: int = 7200,
) -> tuple[pl.DataFrame, list[str], list[str]]:
    return _load_engineered_features_cached(
        parquet_path,
        json.dumps(profile.to_dict(), sort_keys=True),
        fail_window,
        fast_switch_sec,
        _file_mtime(parquet_path),
    )


@st.cache_data(show_spinner=False)
def _load_processed_meta_cached(processed_dir: str, mtime: float) -> dict[str, Any]:
    _ = mtime
    with open(os.path.join(processed_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_processed_meta(processed_dir: str) -> dict[str, Any]:
    return _load_processed_meta_cached(processed_dir, _file_mtime(os.path.join(processed_dir, "meta.json")))


@st.cache_data(show_spinner=False)
def _load_model_config_cached(model_dir: str, mtime: float) -> dict[str, Any]:
    _ = mtime
    with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_config(model_dir: str) -> dict[str, Any]:
    return _load_model_config_cached(model_dir, _file_mtime(os.path.join(model_dir, "model_config.json")))


@st.cache_data(show_spinner=False)
def _load_evaluation_bundle_cached(
    processed_dir: str,
    model_dir: str,
    batch_size: int,
    scoring_mode: str,
    meta_mtime: float,
    model_mtime: float,
) -> dict[str, Any]:
    _ = (meta_mtime, model_mtime)
    return compute_test_errors(
        data_dir=processed_dir,
        model_dir=model_dir,
        batch_size=batch_size,
        scoring_mode=scoring_mode,
    )


def load_evaluation_bundle(
    processed_dir: str,
    model_dir: str,
    batch_size: int = 32,
    scoring_mode: str = "mse",
) -> dict[str, Any]:
    return _load_evaluation_bundle_cached(
        processed_dir,
        model_dir,
        batch_size,
        scoring_mode,
        _file_mtime(os.path.join(processed_dir, "meta.json")),
        _file_mtime(os.path.join(model_dir, "best_model.pt")),
    )


@st.cache_data(show_spinner=False)
def _build_test_window_table_cached(
    eval_bundle: dict[str, Any],
    sigma: float,
    processed_dir: str | None,
    profile_json: str | None,
    decision_mode: str,
    enable_rule_escalation: bool,
    lang: str,
    parquet_mtime: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    _ = parquet_mtime
    profile = DatasetProfile.from_dict(json.loads(profile_json)) if profile_json else None
    metrics = run_full_evaluation(
        eval_bundle,
        sigma=sigma,
        processed_dir=processed_dir,
        profile=profile,
        decision_mode=decision_mode,
        enable_rule_escalation=enable_rule_escalation,
        top_k=3,
        lang=lang,
    )
    test_errors = eval_bundle["test_errors"]
    y_test = eval_bundle["y_test"]
    meta = eval_bundle["meta"]
    threshold = metrics["threshold"]
    percentiles = metrics["percentiles"]
    decisions = metrics["decisions"]
    explanations = metrics["explanations"]
    has_labels = bool(metrics["has_labels"])

    rule_label_map = {r.rule_id: r.label for r in (profile.rules if profile is not None else ())}
    reason_summaries: list[str] = []
    for dec, reasons in zip(decisions, explanations):
        summary = format_explanation_summary_localized(reasons, max_items=3, lang=lang)
        if dec["triggered_rules"]:
            localized_rules = [rule_label_map.get(r, translate_rule_text(r, lang=lang)) for r in dec["triggered_rules"]]
            summary = f"{summary} | {'; '.join(localized_rules)}"
        reason_summaries.append(summary)

    n_windows = len(test_errors)
    if has_labels:
        status_arr = np.where(
            y_test == 1,
            "Anomaly",
            np.where(test_errors > threshold, "False alarm", "Normal"),
        )
    else:
        status_arr = np.where(test_errors > threshold, "Flagged", "Normal")

    window_df = pd.DataFrame(
        {
            "window_idx": np.arange(n_windows, dtype=int),
            "score": np.round(test_errors, 6),
            "percentile_pct": np.round(percentiles * 100.0, 1),
            "tier": [d["tier"] for d in decisions],
            "rule_escalated": [d["escalated"] for d in decisions],
            "label": y_test.astype(int),
            "flagged": (test_errors > threshold).astype(int),
            "status": status_arr,
            "top_reasons": reason_summaries,
        }
    )

    input_parquet = meta.get("input_parquet")
    raw_df = load_entity_parquet(input_parquet) if input_parquet and os.path.isfile(input_parquet) else None
    ctx_pd = align_test_window_context(meta, n_windows, profile=profile, raw_df=raw_df)
    if ctx_pd is not None:
        new_cols = [c for c in ctx_pd.columns if c not in window_df.columns]
        if new_cols:
            window_df = pd.concat([window_df, ctx_pd[new_cols]], axis=1)

    return window_df, metrics


def build_test_window_table(
    eval_bundle: dict[str, Any],
    sigma: float,
    *,
    processed_dir: str | None = None,
    profile: DatasetProfile | None = None,
    decision_mode: str = "sigma",
    enable_rule_escalation: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Format adaptive supervised/unsupervised evaluation results and context columns for UI display."""
    profile_json = json.dumps(profile.to_dict(), sort_keys=True) if profile is not None else None
    input_parquet = eval_bundle.get("meta", {}).get("input_parquet")
    parquet_mtime = _file_mtime(input_parquet) if input_parquet else 0.0
    return _build_test_window_table_cached(
        eval_bundle,
        float(sigma),
        processed_dir,
        profile_json,
        decision_mode,
        bool(enable_rule_escalation),
        get_lang(),
        parquet_mtime,
    )


@st.cache_data(show_spinner=False)
def _compute_sigma_sweep_cached(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    sigmas: np.ndarray | None,
    sampling: str,
    sigma_max: float,
    lang: str,
) -> pd.DataFrame:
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
            "ato_status": t("common.detected", lang=lang) if r["detected"] else t("common.missed", lang=lang),
            "f2_score": r["f2_score"],
            "f05_score": r["f05_score"],
        }
        for r in raw_rows
    ]
    return pd.DataFrame(rows)


def compute_sigma_sweep(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    sigmas: np.ndarray | None = None,
    sampling: str = "linear",
    sigma_max: float = 20.0,
) -> pd.DataFrame:
    return _compute_sigma_sweep_cached(
        test_errors,
        val_errors,
        y_test,
        sigmas,
        sampling,
        float(sigma_max),
        get_lang(),
    )


def clear_artifact_caches() -> None:
    for fn in (
        load_candidate_entities,
        _load_entity_parquet_cached,
        _load_engineered_features_cached,
        _load_processed_meta_cached,
        _load_model_config_cached,
        _load_evaluation_bundle_cached,
        _build_test_window_table_cached,
        _compute_sigma_sweep_cached,
    ):
        fn.clear()


__all__ = [
    "DEFAULT_ARTIFACTS_ROOT",
    "build_test_window_table",
    "clear_artifact_caches",
    "clear_model_artifacts",
    "compute_sigma_sweep",
    "discover_dataset_ids",
    "discover_entity_slugs",
    "entity_workspace",
    "get_pipeline_manager",
    "has_model_artifacts",
    "has_processed_artifacts",
    "has_siem_artifacts",
    "load_candidate_entities",
    "load_engineered_features",
    "load_entity_parquet",
    "load_evaluation_bundle",
    "load_model_config",
    "load_processed_meta",
]
