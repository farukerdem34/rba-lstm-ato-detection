"""Profile-driven SDV 2.2.0 generative modeling, CAG constraints, and quality evaluation."""

from __future__ import annotations

import json
import math
import os
import warnings
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch

from core.features.parsing import (
    clean_categorical_value,
    normalize_binary_series,
    parse_timestamp_column,
)
from core.schema import DatasetProfile

SYNTHESIZER_CHOICES = ("gaussian_copula", "ctgan", "tvae", "par", "heuristic")
_TABLE_NAME = "entity_events"


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _modeling_columns(profile: DatasetProfile) -> tuple[list[str], dict[str, str]]:
    """Return ordered SDV modeling column list and sdtype map for a DatasetProfile."""
    sdtypes: dict[str, str] = {
        "log_delta_sec": "numerical",
        "hour_of_day": "numerical",
        "is_weekend": "boolean",
    }
    cols = ["log_delta_sec", "hour_of_day", "is_weekend"]
    for col in profile.feature_columns():
        if col.name in sdtypes:
            continue
        if col.dtype == "numeric":
            sdtypes[col.name] = "numerical"
        elif col.dtype == "binary":
            sdtypes[col.name] = "boolean"
        else:
            sdtypes[col.name] = "categorical"
        cols.append(col.name)
    return cols, sdtypes


def prepare_normal_training_frame(df: pl.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Extract strictly normal (label == 0) rows into a profile-driven SDV tabular DataFrame.

    Never includes label_col or attack_ip columns in the synthesizer training table.
    """
    normal_df = parse_timestamp_column(df, profile)
    if profile.label_col and profile.label_col in normal_df.columns:
        lbl = normalize_binary_series(normal_df[profile.label_col])
        normal_df = normal_df.filter(lbl == 0)

    if normal_df.height < 20:
        raise ValueError(
            f"At least 20 normal rows are required for SDV training (found {normal_df.height})."
        )

    ts_col = profile.timestamp_col
    deltas = (
        normal_df[ts_col].diff().dt.total_milliseconds().cast(pl.Float64) / 1000.0
    )
    med_delta = max(60.0, float(deltas.drop_nulls().median() or 3600.0))

    exprs: list[pl.Expr | pl.Series] = [
        deltas.fill_null(med_delta).clip(lower_bound=5.0, upper_bound=86400.0 * 7).log1p().alias("log_delta_sec"),
        normal_df[ts_col].dt.hour().cast(pl.Float64).alias("hour_of_day"),
        (normal_df[ts_col].dt.weekday() >= 6).cast(pl.Boolean).alias("is_weekend"),
    ]

    cols, _ = _modeling_columns(profile)
    for col in profile.feature_columns():
        if col.name not in normal_df.columns:
            if col.dtype == "numeric":
                exprs.append(pl.lit(0.0).alias(col.name))
            elif col.dtype == "binary":
                exprs.append(pl.lit(True).alias(col.name))
            else:
                exprs.append(pl.lit("Unknown").alias(col.name))
            continue
        if col.dtype == "numeric":
            exprs.append(
                pl.col(col.name).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(col.name)
            )
        elif col.dtype == "binary":
            exprs.append((normalize_binary_series(normal_df[col.name]) == 1).alias(col.name))
        else:
            cleaned = [clean_categorical_value(v, col.null_sentinels) for v in normal_df[col.name].to_list()]
            exprs.append(pl.Series(col.name, cleaned, dtype=pl.String))

    prepared = normal_df.with_columns(exprs).select(cols)
    return prepared.to_pandas()


def _build_tabular_metadata(sdtypes: dict[str, str]) -> Any:
    from sdv.metadata import Metadata

    return Metadata.load_from_dict(
        {
            "METADATA_SPEC_VERSION": "V1",
            "tables": {
                _TABLE_NAME: {
                    "columns": {col: {"sdtype": sdtype} for col, sdtype in sdtypes.items()}
                }
            },
        }
    )


def _build_cag_constraints(profile: DatasetProfile, cols: list[str]) -> tuple[list[Any], list[str]]:
    from sdv.cag import FixedCombinations

    constraints: list[Any] = []
    labels: list[str] = []
    col_set = set(cols)

    geo_group = [
        c.name
        for r in ("country", "region", "city", "asn")
        if (c := profile.column_by_role(r)) is not None and c.name in col_set
    ]
    if len(geo_group) >= 2:
        constraints.append(FixedCombinations(column_names=geo_group, table_name=_TABLE_NAME))
        labels.append(f"FixedCombinations({','.join(geo_group)})")

    ua_group = [
        c.name
        for r in ("device", "os", "browser", "user_agent")
        if (c := profile.column_by_role(r)) is not None and c.name in col_set
    ]
    if len(ua_group) >= 2:
        constraints.append(FixedCombinations(column_names=ua_group, table_name=_TABLE_NAME))
        labels.append(f"FixedCombinations({','.join(ua_group)})")

    return constraints, labels


def _evaluate_sdv_reports(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    cols: list[str],
    metadata: Any,
) -> dict[str, Any]:
    from sdv.evaluation import evaluate_quality, run_diagnostic

    real_ordered = real_df[cols].reset_index(drop=True)
    synth_ordered = synth_df[cols].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quality = evaluate_quality(
            real_data={_TABLE_NAME: real_ordered},
            synthetic_data={_TABLE_NAME: synth_ordered},
            metadata=metadata,
            verbose=False,
        )
        diagnostic = run_diagnostic(
            real_data={_TABLE_NAME: real_ordered},
            synthetic_data={_TABLE_NAME: synth_ordered},
            metadata=metadata,
            verbose=False,
        )
    props = {
        str(row["Property"]): round(float(row["Score"]) * 100.0, 2)
        for _, row in quality.get_properties().iterrows()
    }
    diag_props = {
        str(row["Property"]): round(float(row["Score"]) * 100.0, 2)
        for _, row in diagnostic.get_properties().iterrows()
    }
    return {
        "overall_quality_pct": round(float(quality.get_score()) * 100.0, 2),
        "column_shapes_pct": props.get("Column Shapes", 0.0),
        "column_pair_trends_pct": props.get("Column Pair Trends", 0.0),
        "diagnostic_pct": round(float(diagnostic.get_score()) * 100.0, 2),
        "diagnostic_properties": diag_props,
    }


def _fit_and_sample_single_table(
    train_df: pd.DataFrame,
    metadata: Any,
    constraints: list[Any],
    *,
    num_rows: int,
    synthesizer: str,
    epochs: int,
    seed: int,
) -> pd.DataFrame:
    from sdv.single_table import (
        CTGANSynthesizer,
        GaussianCopulaSynthesizer,
        TVAESynthesizer,
    )

    _seed_everything(seed)
    safe_batch = max(20, min(200, (len(train_df) // 10) * 10))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if synthesizer == "gaussian_copula":
            model = GaussianCopulaSynthesizer(
                metadata,
                enforce_min_max_values=True,
                enforce_rounding=False,
            )
        elif synthesizer == "ctgan":
            model = CTGANSynthesizer(
                metadata,
                enforce_min_max_values=True,
                enforce_rounding=False,
                epochs=max(10, int(epochs)),
                batch_size=safe_batch,
                enable_gpu=False,
                verbose=False,
            )
        else:
            model = TVAESynthesizer(
                metadata,
                enforce_min_max_values=True,
                enforce_rounding=False,
                epochs=max(10, int(epochs)),
                batch_size=safe_batch,
                enable_gpu=False,
            )
        if constraints:
            model.add_constraints(constraints)
        model.fit({_TABLE_NAME: train_df})
        sampled = model.sample(num_rows=int(num_rows))
        return sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled


def _fit_and_sample_par(
    train_df: pd.DataFrame,
    sdtypes: dict[str, str],
    *,
    num_rows: int,
    epochs: int,
    seed: int,
    block_size: int = 24,
) -> pd.DataFrame:
    from sdv.metadata import Metadata
    from sdv.sequential import PARSynthesizer

    _seed_everything(seed)
    n = len(train_df)
    eff_block = max(6, min(block_size, n // 3))
    n_blocks = max(2, n // eff_block)
    trimmed = train_df.iloc[: n_blocks * eff_block].copy().reset_index(drop=True)
    trimmed["sequence_id"] = [f"seq_{i // eff_block}" for i in range(len(trimmed))]
    trimmed["step_idx"] = [i % eff_block for i in range(len(trimmed))]

    seq_cols = {"sequence_id": {"sdtype": "id"}, "step_idx": {"sdtype": "numerical"}}
    for col, sdtype in sdtypes.items():
        seq_cols[col] = {"sdtype": sdtype}

    seq_meta = Metadata.load_from_dict(
        {
            "METADATA_SPEC_VERSION": "V1",
            "tables": {
                _TABLE_NAME: {
                    "sequence_key": "sequence_id",
                    "sequence_index": "step_idx",
                    "columns": seq_cols,
                }
            },
        }
    )

    n_synth_seqs = max(2, math.ceil(num_rows / eff_block))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        par = PARSynthesizer(
            seq_meta,
            epochs=max(10, int(epochs)),
            enforce_min_max_values=True,
            cuda=False,
            verbose=False,
        )
        par.fit({_TABLE_NAME: trimmed})
        sampled = par.sample_sequences(num_sequences=n_synth_seqs, sequence_length=eff_block)
    out_df = sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled
    out_df = out_df.sort_values(["sequence_id", "step_idx"]).drop(columns=["sequence_id", "step_idx"], errors="ignore")
    return out_df.iloc[:num_rows].reset_index(drop=True)


def fit_and_sample_normal_events(
    train_df: pd.DataFrame,
    profile: DatasetProfile,
    num_rows: int,
    *,
    synthesizer: str = "gaussian_copula",
    epochs: int = 40,
    seed: int = 42,
    evaluate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit an SDV 2.2.0 synthesizer on normal events for ANY DatasetProfile and sample rows."""
    synth_key = synthesizer.lower()
    if synth_key not in ("gaussian_copula", "ctgan", "tvae", "par"):
        raise ValueError(
            f"Unsupported SDV synthesizer: {synthesizer!r}. Choose gaussian_copula, ctgan, tvae, or par."
        )

    _seed_everything(seed)
    cols, sdtypes = _modeling_columns(profile)
    train_df = train_df[cols].reset_index(drop=True)
    metadata = _build_tabular_metadata(sdtypes)
    constraints, constraint_labels = _build_cag_constraints(profile, cols)

    if synth_key == "par":
        sampled = _fit_and_sample_par(train_df, sdtypes, num_rows=num_rows, epochs=epochs, seed=seed)
    else:
        sampled = _fit_and_sample_single_table(
            train_df,
            metadata,
            constraints,
            num_rows=num_rows,
            synthesizer=synth_key,
            epochs=epochs,
            seed=seed,
        )

    sampled = sampled[cols].reset_index(drop=True)
    sampled["log_delta_sec"] = sampled["log_delta_sec"].astype(float).clip(lower=1.6, upper=13.5)
    sampled["hour_of_day"] = sampled["hour_of_day"].astype(float).clip(lower=0.0, upper=23.99)
    sampled["is_weekend"] = sampled["is_weekend"].astype(bool)
    for col in profile.feature_columns():
        if col.dtype == "numeric":
            sampled[col.name] = sampled[col.name].astype(float)
        elif col.dtype == "binary":
            sampled[col.name] = sampled[col.name].astype(bool)
        else:
            sampled[col.name] = sampled[col.name].astype(str)

    report: dict[str, Any] = {
        "profile_id": profile.profile_id,
        "synthesizer": synth_key,
        "training_rows": len(train_df),
        "sampled_normal_rows": len(sampled),
        "cag_constraints": [] if synth_key == "par" else constraint_labels,
    }
    if evaluate:
        report.update(_evaluate_sdv_reports(train_df, sampled, cols, metadata))

    return sampled, report


def save_sdv_report(report: dict[str, Any], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return path
