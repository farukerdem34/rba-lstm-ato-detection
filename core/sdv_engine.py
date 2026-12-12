"""SDV 2.2.0-powered generative modeling, CAG constraints, and quality evaluation for RBA sessions.

Supports:
- Single-table synthesizers: GaussianCopulaSynthesizer, CTGANSynthesizer, TVAESynthesizer
- Sequential synthesizer: PARSynthesizer (multi-block chronological sequences)
- Constraint-Augmented Generation (CAG): FixedCombinations for geographic/network and device/UA stacks
- Official SDV evaluation: evaluate_quality (Column Shapes + Column Pair Trends) & run_diagnostic
"""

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

SYNTHESIZER_CHOICES = ("gaussian_copula", "ctgan", "tvae", "par", "heuristic")

GEO_COMBO_COLS = ["Country", "Region", "City", "ASN", "ip_subnet_16"]
DEVICE_COMBO_COLS = [
    "Device Type",
    "OS Name and Version",
    "Browser Name and Version",
    "User Agent String",
]

TABULAR_MODEL_COLS = [
    "log_delta_sec",
    "hour_of_day",
    "is_weekend",
    "Round-Trip Time [ms]",
    "Login Successful",
    *GEO_COMBO_COLS,
    *DEVICE_COMBO_COLS,
]

_TABLE_NAME = "rba_sessions"


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_normal_training_frame(df: pl.DataFrame) -> pd.DataFrame:
    """Extract strictly normal (ATO == 0) behavioral rows into the SDV tabular modeling schema.

    Never includes Is Account Takeover or Is Attack IP in the synthesizer training table.
    """
    if "Is Account Takeover" in df.columns:
        normal_df = df.filter(pl.col("Is Account Takeover").cast(pl.Int8) == 0)
    else:
        normal_df = df

    if normal_df.height < 20:
        raise ValueError(
            f"SDV eğitimi için en az 20 normal (ATO==0) oturum gerekir (bulunan: {normal_df.height})."
        )

    ts_col = normal_df["Login Timestamp"]
    if ts_col.dtype == pl.String or ts_col.dtype == pl.Utf8:
        normal_df = normal_df.with_columns(
            pl.col("Login Timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False)
        )

    normal_df = normal_df.sort("Login Timestamp")

    # Compute strictly positive inter-arrival log_delta_sec
    deltas = (
        normal_df["Login Timestamp"]
        .diff()
        .dt.total_milliseconds()
        .cast(pl.Float64)
        / 1000.0
    )
    med_delta = float(deltas.drop_nulls().median() or 3600.0)
    med_delta = max(60.0, med_delta)

    # Extract /16 subnet from IP Address
    normal_df = normal_df.with_columns([
        deltas.fill_null(med_delta).clip(lower_bound=5.0, upper_bound=86400.0 * 7).log1p().alias("log_delta_sec"),
        normal_df["Login Timestamp"].dt.hour().cast(pl.Float64).alias("hour_of_day"),
        (normal_df["Login Timestamp"].dt.weekday() >= 6).cast(pl.Boolean).alias("is_weekend"),
        pl.col("Round-Trip Time [ms]").cast(pl.Float64).fill_null(45.0).clip(lower_bound=5.0, upper_bound=5000.0),
        pl.col("Login Successful").cast(pl.Boolean).fill_null(True),
        pl.col("Country").cast(pl.String).fill_null("Unknown"),
        pl.when(pl.col("Region").is_null() | (pl.col("Region") == "-"))
        .then(pl.lit("Unknown"))
        .otherwise(pl.col("Region").cast(pl.String))
        .alias("Region"),
        pl.when(pl.col("City").is_null() | (pl.col("City") == "-"))
        .then(pl.lit("Unknown"))
        .otherwise(pl.col("City").cast(pl.String))
        .alias("City"),
        pl.col("ASN").cast(pl.String).fill_null("0").alias("ASN"),
        pl.col("IP Address").cast(pl.String).str.extract(r"^(\d+\.\d+)", 1).fill_null("10.0").alias("ip_subnet_16"),
        pl.col("Device Type").cast(pl.String).fill_null("desktop"),
        pl.col("OS Name and Version").cast(pl.String).fill_null("Unknown OS"),
        pl.col("Browser Name and Version").cast(pl.String).fill_null("Unknown Browser"),
        pl.col("User Agent String").cast(pl.String).fill_null("Unknown UA"),
    ])

    return normal_df.select(TABULAR_MODEL_COLS).to_pandas()


def _build_tabular_metadata() -> Any:
    from sdv.metadata import Metadata

    columns = {
        "log_delta_sec": {"sdtype": "numerical"},
        "hour_of_day": {"sdtype": "numerical"},
        "is_weekend": {"sdtype": "boolean"},
        "Round-Trip Time [ms]": {"sdtype": "numerical"},
        "Login Successful": {"sdtype": "boolean"},
    }
    for col in GEO_COMBO_COLS + DEVICE_COMBO_COLS:
        columns[col] = {"sdtype": "categorical"}

    return Metadata.load_from_dict({
        "METADATA_SPEC_VERSION": "V1",
        "tables": {_TABLE_NAME: {"columns": columns}},
    })


def _build_sequential_metadata() -> Any:
    from sdv.metadata import Metadata

    columns = {
        "sequence_id": {"sdtype": "id"},
        "step_idx": {"sdtype": "numerical"},
        "log_delta_sec": {"sdtype": "numerical"},
        "hour_of_day": {"sdtype": "numerical"},
        "is_weekend": {"sdtype": "boolean"},
        "Round-Trip Time [ms]": {"sdtype": "numerical"},
        "Login Successful": {"sdtype": "boolean"},
        "geo_profile_token": {"sdtype": "categorical"},
        "device_profile_token": {"sdtype": "categorical"},
    }
    return Metadata.load_from_dict({
        "METADATA_SPEC_VERSION": "V1",
        "tables": {
            _TABLE_NAME: {
                "sequence_key": "sequence_id",
                "sequence_index": "step_idx",
                "columns": columns,
            }
        },
    })


def _build_cag_constraints(df: pd.DataFrame) -> list[Any]:
    from sdv.cag import FixedCombinations

    constraints: list[Any] = []
    # Only add FixedCombinations if there is more than 1 unique combination or multiple columns
    geo_combos = df[GEO_COMBO_COLS].drop_duplicates()
    if len(geo_combos) >= 1:
        constraints.append(FixedCombinations(column_names=GEO_COMBO_COLS, table_name=_TABLE_NAME))

    dev_combos = df[DEVICE_COMBO_COLS].drop_duplicates()
    if len(dev_combos) >= 1:
        constraints.append(FixedCombinations(column_names=DEVICE_COMBO_COLS, table_name=_TABLE_NAME))

    return constraints


def _evaluate_sdv_reports(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    metadata: Any,
) -> dict[str, Any]:
    """Run official SDV QualityReport and DiagnosticReport on the modeling columns."""
    from sdv.evaluation import evaluate_quality, run_diagnostic

    real_ordered = real_df[TABULAR_MODEL_COLS].reset_index(drop=True)
    synth_ordered = synth_df[TABULAR_MODEL_COLS].reset_index(drop=True)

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


def fit_and_sample_normal_sessions(
    train_df: pd.DataFrame,
    num_rows: int,
    *,
    synthesizer: str = "gaussian_copula",
    epochs: int = 50,
    seed: int = 42,
    evaluate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit an SDV 2.2.0 synthesizer on normal RBA sessions and sample realistic normal rows."""
    synth_key = synthesizer.lower()
    if synth_key not in ("gaussian_copula", "ctgan", "tvae", "par"):
        raise ValueError(
            f"SDV motoru için desteklenmeyen synthesizer: {synthesizer!r}. "
            "Seçenekler: 'gaussian_copula', 'ctgan', 'tvae', 'par'."
        )

    _seed_everything(seed)
    train_df = train_df[TABULAR_MODEL_COLS].reset_index(drop=True)
    tabular_meta = _build_tabular_metadata()

    if synth_key == "par":
        sampled_df = _fit_and_sample_par(train_df, num_rows=num_rows, epochs=epochs, seed=seed)
    else:
        sampled_df = _fit_and_sample_single_table(
            train_df,
            tabular_meta,
            num_rows=num_rows,
            synthesizer=synth_key,
            epochs=epochs,
            seed=seed,
        )

    # Guarantee exact column order and clean types
    sampled_df = sampled_df[TABULAR_MODEL_COLS].reset_index(drop=True)
    sampled_df["log_delta_sec"] = sampled_df["log_delta_sec"].astype(float).clip(lower=1.6, upper=13.5)
    sampled_df["hour_of_day"] = sampled_df["hour_of_day"].astype(float).clip(lower=0.0, upper=23.99)
    sampled_df["is_weekend"] = sampled_df["is_weekend"].astype(bool)
    sampled_df["Round-Trip Time [ms]"] = sampled_df["Round-Trip Time [ms]"].astype(float).clip(lower=5.0)
    sampled_df["Login Successful"] = sampled_df["Login Successful"].astype(bool)
    for col in GEO_COMBO_COLS + DEVICE_COMBO_COLS:
        sampled_df[col] = sampled_df[col].astype(str)

    report: dict[str, Any] = {
        "synthesizer": synth_key,
        "training_rows": int(len(train_df)),
        "sampled_normal_rows": int(len(sampled_df)),
        "cag_constraints": [
            f"FixedCombinations({','.join(GEO_COMBO_COLS)})",
            f"FixedCombinations({','.join(DEVICE_COMBO_COLS)})",
        ],
    }

    if evaluate:
        report.update(_evaluate_sdv_reports(train_df, sampled_df, tabular_meta))

    return sampled_df, report


def _fit_and_sample_single_table(
    train_df: pd.DataFrame,
    metadata: Any,
    *,
    num_rows: int,
    synthesizer: str,
    epochs: int,
    seed: int,
) -> pd.DataFrame:
    from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

    _seed_everything(seed)
    constraints = _build_cag_constraints(train_df)

    # Choose safe batch_size divisible by pac=10 for small single-user tables
    safe_batch = max(20, min(200, (len(train_df) // 10) * 10))
    if safe_batch < 10:
        safe_batch = 10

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
        else:  # tvae
            model = TVAESynthesizer(
                metadata,
                enforce_min_max_values=True,
                enforce_rounding=False,
                epochs=max(10, int(epochs)),
                batch_size=safe_batch,
                enable_gpu=False,
                verbose=False,
            )

        model.add_constraints(constraints)
        model.fit({_TABLE_NAME: train_df})
        sampled = model.sample(num_rows=num_rows)

    return sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled


def _fit_and_sample_par(
    train_df: pd.DataFrame,
    *,
    num_rows: int,
    epochs: int,
    seed: int,
) -> pd.DataFrame:
    """Fit SDV PARSynthesizer on multi-sequence blocks with composite geo/device profile tokens."""
    from sdv.sequential import PARSynthesizer

    _seed_everything(seed)

    # Encode exact geo & device tuples as tokens so PAR preserves 100% stack consistency
    geo_map: dict[str, tuple[str, ...]] = {}
    geo_tokens: list[str] = []
    for row in train_df[GEO_COMBO_COLS].itertuples(index=False, name=None):
        key = "||".join(str(x) for x in row)
        if key not in geo_map:
            geo_map[key] = tuple(str(x) for x in row)
        geo_tokens.append(key)

    dev_map: dict[str, tuple[str, ...]] = {}
    dev_tokens: list[str] = []
    for row in train_df[DEVICE_COMBO_COLS].itertuples(index=False, name=None):
        key = "||".join(str(x) for x in row)
        if key not in dev_map:
            dev_map[key] = tuple(str(x) for x in row)
        dev_tokens.append(key)

    n = len(train_df)
    seq_len = min(24, max(8, n // 8))
    n_seqs = max(2, n // seq_len)
    usable = n_seqs * seq_len

    seq_df = pd.DataFrame({
        "sequence_id": [f"blk_{i // seq_len:04d}" for i in range(usable)],
        "step_idx": [i % seq_len for i in range(usable)],
        "log_delta_sec": train_df["log_delta_sec"].iloc[:usable].to_numpy(dtype=float),
        "hour_of_day": train_df["hour_of_day"].iloc[:usable].to_numpy(dtype=float),
        "is_weekend": train_df["is_weekend"].iloc[:usable].to_numpy(dtype=bool),
        "Round-Trip Time [ms]": train_df["Round-Trip Time [ms]"].iloc[:usable].to_numpy(dtype=float),
        "Login Successful": train_df["Login Successful"].iloc[:usable].to_numpy(dtype=bool),
        "geo_profile_token": geo_tokens[:usable],
        "device_profile_token": dev_tokens[:usable],
    })

    seq_meta = _build_sequential_metadata()
    num_out_seqs = max(1, math.ceil(num_rows / seq_len))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        par = PARSynthesizer(
            seq_meta,
            enforce_min_max_values=True,
            enforce_rounding=False,
            epochs=max(8, int(epochs)),
            cuda=False,
            verbose=False,
        )
        par.fit({_TABLE_NAME: seq_df})
        sampled = par.sample_sequences(num_sequences=num_out_seqs, sequence_length=seq_len)

    out_df = sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled
    out_df = out_df.sort_values(["sequence_id", "step_idx"]).iloc[:num_rows].reset_index(drop=True)

    # Decode composite geo & device tokens back into exact RBA columns
    default_geo = next(iter(geo_map.values()))
    default_dev = next(iter(dev_map.values()))
    decoded_geo = [geo_map.get(str(tok), default_geo) for tok in out_df["geo_profile_token"]]
    decoded_dev = [dev_map.get(str(tok), default_dev) for tok in out_df["device_profile_token"]]

    result = pd.DataFrame({
        "log_delta_sec": out_df["log_delta_sec"].to_numpy(dtype=float),
        "hour_of_day": out_df["hour_of_day"].to_numpy(dtype=float),
        "is_weekend": out_df["is_weekend"].to_numpy(dtype=bool),
        "Round-Trip Time [ms]": out_df["Round-Trip Time [ms]"].to_numpy(dtype=float),
        "Login Successful": out_df["Login Successful"].to_numpy(dtype=bool),
    })
    for idx, col in enumerate(GEO_COMBO_COLS):
        result[col] = [g[idx] for g in decoded_geo]
    for idx, col in enumerate(DEVICE_COMBO_COLS):
        result[col] = [d[idx] for d in decoded_dev]

    return result


def sdv_report_path(parquet_path: str) -> str:
    """Return the sidecar JSON path for an SDV quality & diagnostic report."""
    return f"{parquet_path}.sdv_report.json"


def save_sdv_report(parquet_path: str, report: dict[str, Any]) -> str:
    path = sdv_report_path(parquet_path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return path


def load_sdv_report(parquet_path: str | None) -> dict[str, Any] | None:
    if not parquet_path:
        return None
    path = sdv_report_path(parquet_path)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
