"""Profile-driven lazy entity discovery and chronological single-entity extraction."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import polars as pl

from core.connectors import SourceConnector, open_lazy_frame
from core.features.parsing import normalize_binary_series, parse_timestamp_column
from core.schema import DatasetProfile, SourceSpec, slugify_name


def _resolve_source(
    source: str | SourceSpec | SourceConnector | None,
    profile: DatasetProfile,
) -> pl.LazyFrame:
    effective = source if source is not None else profile.source
    if effective is None:
        raise ValueError("A data source (path, SourceSpec, or profile.source) must be provided.")
    return open_lazy_frame(effective)


def list_candidate_entities(
    source: str | SourceSpec | SourceConnector | None,
    profile: DatasetProfile,
    *,
    min_events: int = 100,
    top_k: int | None = 20,
    require_positive_label: bool = False,
) -> pl.DataFrame:
    """List candidate entities ranked by event volume (and positive label counts when labeled)."""
    lf = _resolve_source(source, profile)
    if profile.entity_col is None:
        df = lf.collect()
        row: dict[str, object] = {"entity_id": "default", "total_events": int(df.height)}
        if profile.label_col and profile.label_col in df.columns:
            lbl = normalize_binary_series(df[profile.label_col])
            row["anomaly_count"] = int(lbl.sum())
        return pl.DataFrame([row])

    entity_col = profile.entity_col
    schema = lf.collect_schema()
    aggs: list[pl.Expr] = [pl.len().alias("total_events")]

    label_col = profile.label_col if (profile.label_col and profile.label_col in schema) else None
    if label_col is not None:
        lbl_dtype = schema[label_col]
        if lbl_dtype in (pl.Boolean, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64):
            aggs.append((pl.col(label_col).fill_null(0) != 0).cast(pl.Int64).sum().alias("anomaly_count"))
        else:
            aggs.append(
                pl.col(label_col)
                .cast(pl.String)
                .str.to_lowercase()
                .is_in(["1", "true", "yes", "fraud", "anomaly", "attack"])
                .cast(pl.Int64)
                .sum()
                .alias("anomaly_count")
            )

    outcome_spec = profile.column_by_role("outcome")
    if outcome_spec is not None and outcome_spec.name in schema:
        oc = outcome_spec.name
        oc_dtype = schema[oc]
        if oc_dtype in (pl.Boolean, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.Float32, pl.Float64):
            aggs.append((pl.col(oc).fill_null(0) != 0).cast(pl.Float64).mean().alias("outcome_rate"))
        else:
            aggs.append(
                pl.col(oc)
                .cast(pl.String)
                .str.to_lowercase()
                .is_in(["1", "true", "success", "succeeded", "allow", "allowed", "ok"])
                .cast(pl.Float64)
                .mean()
                .alias("outcome_rate")
            )

    query = (
        lf.filter(pl.col(entity_col).is_not_null())
        .group_by(pl.col(entity_col).cast(pl.String).alias("entity_id"))
        .agg(aggs)
        .filter(pl.col("total_events") >= int(min_events))
    )
    if require_positive_label and label_col is not None:
        query = query.filter(pl.col("anomaly_count") > 0)

    sort_cols = ["anomaly_count", "total_events"] if (label_col is not None and not require_positive_label) else ["total_events"]
    query = query.sort(sort_cols, descending=True)
    if top_k is not None:
        query = query.limit(int(top_k))
    return query.collect()


def list_all_entity_ids(
    source: str | SourceSpec | SourceConnector | None,
    profile: DatasetProfile,
) -> pl.Series:
    """Return all distinct non-null entity IDs as strings."""
    if profile.entity_col is None:
        return pl.Series("entity_id", ["default"], dtype=pl.String)
    lf = _resolve_source(source, profile)
    return (
        lf.select(pl.col(profile.entity_col).drop_nulls().cast(pl.String).unique().alias("entity_id"))
        .collect()
        .get_column("entity_id")
    )


def select_random_entity_id(
    source: str | SourceSpec | SourceConnector | None,
    profile: DatasetProfile,
    *,
    seed: int | None = None,
    entity_ids: pl.Series | np.ndarray | Sequence[str] | None = None,
) -> str:
    """Select one reproducible random entity ID from the source."""
    if entity_ids is None:
        ids = sorted(str(x) for x in list_all_entity_ids(source, profile).to_list())
    elif isinstance(entity_ids, pl.Series):
        ids = sorted(str(x) for x in entity_ids.to_list())
    else:
        ids = sorted(str(x) for x in entity_ids)
    if not ids:
        raise ValueError("No valid entity IDs found in source.")
    rng = np.random.default_rng(seed)
    return str(ids[int(rng.integers(0, len(ids)))])


def sanitize_entity_slug(entity_id: str) -> str:
    """Produce a filesystem-safe slug for an entity ID."""
    text = str(entity_id).strip()
    if text.lstrip("-").isdigit():
        return text
    return slugify_name(text)


def extract_entity_events(
    source: str | SourceSpec | SourceConnector | None,
    profile: DatasetProfile,
    entity_id: str | None = None,
    *,
    output_path: str | None = None,
    output_dir: str = "data",
) -> tuple[pl.DataFrame, str]:
    """Filter a single entity's chronological events from any lazy source and write Parquet."""
    lf = _resolve_source(source, profile)

    if profile.entity_col is not None:
        if entity_id is None:
            raise ValueError(
                f"entity_id is required because profile.entity_col={profile.entity_col!r} is set."
            )
        target = str(entity_id)
        entity_df = lf.filter(pl.col(profile.entity_col).cast(pl.String) == target).collect()
        if entity_df.is_empty():
            raise ValueError(f"No records found for entity {target!r} in column {profile.entity_col!r}.")
        resolved_entity = target
    else:
        entity_df = lf.collect()
        if entity_df.is_empty():
            raise ValueError("Source dataset is empty.")
        resolved_entity = str(entity_id or "default")

    entity_df = parse_timestamp_column(entity_df, profile)

    if output_path is None:
        os.makedirs(output_dir, exist_ok=True)
        slug = sanitize_entity_slug(resolved_entity)
        output_path = os.path.join(output_dir, f"entity_{slug}.parquet")
    else:
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

    entity_df.write_parquet(output_path)
    return entity_df, output_path
