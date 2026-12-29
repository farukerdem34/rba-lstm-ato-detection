"""Automatic schema, column-type, cardinality, and semantic-role profiler for sequential datasets."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl

from core.connectors import LocalFileConnector, SourceConnector, open_lazy_frame
from core.presets import ecs_auth_profile, rba_dataset_profile, splunk_cim_profile
from core.schema import ColumnSpec, DatasetProfile, SourceSpec, slugify_name

_IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_IPV6_RE = re.compile(r"^[0-9a-fA-F:]{3,}$")
_ISO2_RE = re.compile(r"^[A-Z]{2}$")
_TIMESTAMP_STR_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$"
)
_UA_VALUE_RE = re.compile(r"(?i)(mozilla/|curl/|python-requests|applewebkit|gecko|chrome/|safari/|edge/|okhttp)")

_TIMESTAMP_NAME_HINTS = (
    "timestamp",
    "login_timestamp",
    "event_time",
    "event_timestamp",
    "created_at",
    "occurred_at",
    "datetime",
    "_time",
    "time",
    "ts",
    "date",
)
_ENTITY_NAME_HINTS = (
    "user_id",
    "userid",
    "account_id",
    "entity_id",
    "customer_id",
    "actor_id",
    "principal_id",
    "client_id",
    "subject_id",
    "user_name",
    "username",
    "user",
    "account",
    "entity",
    "actor",
    "uid",
)
_LABEL_NAME_HINTS = (
    "is_account_takeover",
    "account_takeover",
    "is_ato",
    "ato",
    "is_fraud",
    "fraud",
    "is_anomaly",
    "anomaly",
    "is_malicious",
    "is_attack",
    "label",
    "target",
    "y",
)
_IGNORE_NAME_HINTS = {"index", "unnamed_0", "row_id", "row_num", "event_id", "uuid"}

_OUTCOME_STR_VALUES = {
    "success",
    "succeeded",
    "ok",
    "allow",
    "allowed",
    "pass",
    "passed",
    "true",
    "1",
    "failure",
    "failed",
    "fail",
    "deny",
    "denied",
    "blocked",
    "false",
    "0",
}

_RBA_SIGNATURE = {"Login Timestamp", "User ID", "IP Address", "Country", "Login Successful"}
_ECS_SIGNATURE = {"@timestamp", "user.name", "source.ip", "event.outcome"}
_SPLUNK_SIGNATURE = {"_time", "user", "src_ip", "action"}


def _is_numeric_dtype(dtype: pl.DataType) -> bool:
    return dtype in (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
    )


def _is_temporal_dtype(dtype: pl.DataType) -> bool:
    return isinstance(dtype, (pl.Datetime, pl.Date)) or dtype in (pl.Datetime, pl.Date)


def _is_boolean_or_binary(series: pl.Series, *, require_both: bool = False) -> bool:
    if series.dtype == pl.Boolean:
        return True
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return False
    if _is_numeric_dtype(series.dtype):
        uniq = set(non_null.unique().to_list())
        if require_both:
            return uniq == {0, 1}
        return uniq.issubset({0, 1}) and len(uniq) <= 2
    if series.dtype in (pl.String, pl.Utf8):
        uniq = {str(v).strip().lower() for v in non_null.unique().to_list()}
        return len(uniq) <= 2 and uniq.issubset(_OUTCOME_STR_VALUES)
    return False


def _sample_strings(series: pl.Series, limit: int = 100) -> list[str]:
    vals = series.drop_nulls().cast(pl.String).head(limit).to_list()
    return [v.strip() for v in vals if v is not None and v.strip() != ""]


def _looks_like_timestamp(name: str, series: pl.Series) -> int:
    """Return a confidence score (0 = not a timestamp, higher = stronger match)."""
    slug = slugify_name(name)
    if _is_temporal_dtype(series.dtype):
        return 100 if any(h in slug for h in _TIMESTAMP_NAME_HINTS) else 80
    if series.dtype in (pl.String, pl.Utf8):
        samples = _sample_strings(series, 50)
        if not samples:
            return 0
        hits = sum(1 for s in samples if _TIMESTAMP_STR_RE.match(s))
        ratio = hits / len(samples)
        if ratio >= 0.8:
            return 90 if any(h in slug for h in _TIMESTAMP_NAME_HINTS) else 70
    if _is_numeric_dtype(series.dtype) and slug in ("timestamp", "ts", "_time", "epoch", "event_time"):
        non_null = series.drop_nulls()
        if non_null.len() > 0:
            med = float(non_null.median())  # type: ignore[arg-type]
            if 1_000_000_000 <= med <= 4_000_000_000:
                return 75
    return 0


def _infer_semantic_role(name: str, series: pl.Series) -> str:
    slug = slugify_name(name)
    if slug in ("is_attack_ip", "attack_ip"):
        return "attack_ip"

    if slug in ("ip", "ip_address", "src_ip", "source_ip", "client_ip", "remote_ip"):
        return "ip"
    if series.dtype in (pl.String, pl.Utf8):
        samples = _sample_strings(series, 50)
        if samples:
            ip_ratio = sum(1 for s in samples if _IPV4_RE.match(s) or (":" in s and _IPV6_RE.match(s))) / len(samples)
            if ip_ratio >= 0.8:
                return "ip"

    if any(k in slug for k in ("country",)):
        return "country"
    if any(k in slug for k in ("region", "state", "province")):
        return "region"
    if any(k in slug for k in ("city",)):
        return "city"
    if slug == "asn" or slug.endswith("_asn") or "as_number" in slug or "autonomous_system" in slug:
        return "asn"
    if "user_agent" in slug or slug in ("ua", "http_user_agent"):
        return "user_agent"
    if "browser" in slug:
        return "browser"
    if slug in ("os", "os_name", "operating_system") or slug.startswith("os_") or "_os_" in slug:
        return "os"
    if "device" in slug or slug == "channel":
        return "device"
    if slug in (
        "login_successful",
        "is_success",
        "success",
        "succeeded",
        "outcome",
        "event_outcome",
        "auth_result",
        "action",
    ) and _is_boolean_or_binary(series):
        return "outcome"
    if _is_numeric_dtype(series.dtype) and any(
        k in slug for k in ("amount", "price", "value", "bytes", "duration", "latency", "volume")
    ):
        return "amount"

    # Value-based fallbacks for unlabeled names
    if series.dtype in (pl.String, pl.Utf8):
        samples = _sample_strings(series, 50)
        if samples and sum(1 for s in samples if _UA_VALUE_RE.search(s)) / len(samples) >= 0.6:
            return "user_agent"
        if samples and sum(1 for s in samples if _ISO2_RE.match(s)) / len(samples) >= 0.9 and series.n_unique() <= 260 and "curr" not in slug and "lang" not in slug:
            return "country"
    return "none"


def _detect_null_sentinels(series: pl.Series) -> tuple[str, ...]:
    if series.dtype not in (pl.String, pl.Utf8):
        return ()
    uniq = {str(v) for v in series.drop_nulls().unique().head(500).to_list()}
    sentinels = [s for s in ("-", "", "N/A", "null", "NULL") if s in uniq]
    return tuple(sentinels)


def _should_log_scale(series: pl.Series, role: str) -> bool:
    if not _is_numeric_dtype(series.dtype):
        return False
    non_null = series.drop_nulls().cast(pl.Float64)
    if non_null.len() < 10:
        return role == "amount"
    arr = non_null.to_numpy()
    arr = arr[np.isfinite(arr)]
    if arr.size < 10 or float(np.min(arr)) < 0.0:
        return False
    med = float(np.median(arr))
    p99 = float(np.quantile(arr, 0.99))
    if role == "amount":
        return True
    if med > 0.0 and p99 / med >= 20.0:
        return True
    return bool(med == 0.0 and p99 >= 100.0)


def _pick_preset_match(
    df: pl.DataFrame,
    *,
    profile_id: str | None,
    name: str | None,
    timestamp_col: str | None,
    entity_col: str | None,
    label_col: str | None,
    source: SourceSpec | None,
) -> DatasetProfile | None:
    cols = set(df.columns)
    base: DatasetProfile | None = None
    if _RBA_SIGNATURE.issubset(cols):
        base = rba_dataset_profile(source=source, profile_id=profile_id or "rba_dataset")
    elif _ECS_SIGNATURE.issubset(cols):
        base = ecs_auth_profile(source=source, profile_id=profile_id or "ecs_auth")
    elif _SPLUNK_SIGNATURE.issubset(cols):
        base = splunk_cim_profile(source=source, profile_id=profile_id or "splunk_cim")
    if base is None:
        return None

    # Keep only columns actually present in df, and append any extra columns via generic inference
    present_specs: list[ColumnSpec] = [c for c in base.columns if c.name in cols]
    present_names = {c.name for c in present_specs}
    for extra in df.columns:
        if extra not in present_names:
            slug = slugify_name(extra)
            if slug in ("is_attack_ip", "attack_ip"):
                present_specs.append(ColumnSpec(extra, dtype="ignore", role="attack_ip"))
                continue
            series = df[extra]
            if slug in _IGNORE_NAME_HINTS or series.null_count() == df.height:
                present_specs.append(ColumnSpec(extra, dtype="ignore", role="none"))
                continue
            if any(slug == h or slug.endswith(f"_{h}") for h in _LABEL_NAME_HINTS) and _is_boolean_or_binary(series):
                present_specs.append(ColumnSpec(extra, dtype="ignore", role="none"))
                continue
            dtype = "numeric" if _is_numeric_dtype(series.dtype) else "categorical"
            present_specs.append(ColumnSpec(extra, dtype=dtype, track_novelty=(dtype == "categorical")))

    resolved_ts = timestamp_col or base.timestamp_col
    resolved_entity = entity_col if entity_col is not None else (base.entity_col if base.entity_col in cols else None)
    resolved_label = label_col if label_col is not None else (base.label_col if base.label_col in cols else None)

    # Apply explicit overrides to column dtypes if caller overrode entity/label/timestamp
    adjusted: list[ColumnSpec] = []
    for spec in present_specs:
        if spec.name == resolved_ts:
            adjusted.append(ColumnSpec(spec.name, dtype="timestamp", role="none"))
        elif resolved_entity and spec.name == resolved_entity:
            adjusted.append(ColumnSpec(spec.name, dtype="entity", role="none"))
        elif resolved_label and spec.name == resolved_label:
            adjusted.append(ColumnSpec(spec.name, dtype="label", role="none"))
        else:
            adjusted.append(spec)

    return DatasetProfile(
        profile_id=profile_id or base.profile_id,
        name=name or base.name,
        timestamp_col=resolved_ts,
        timestamp_format=base.timestamp_format,
        entity_col=resolved_entity,
        label_col=resolved_label,
        feature_packs=base.feature_packs,
        split_policy=base.split_policy if resolved_label else "chronological_tail",
        context_cols=tuple(c for c in base.context_cols if c in cols),
        columns=tuple(adjusted),
        rules=base.rules,
        source=source or base.source,
        metadata={**base.metadata, "auto_matched_preset": base.profile_id},
    )


class AutoProfiler:
    """Infer a complete, leakage-free DatasetProfile from any tabular/event Polars DataFrame or source."""

    def __init__(self, *, max_embed_cardinality: int = 256, max_change_cardinality: int = 64) -> None:
        self.max_embed_cardinality = max(2, int(max_embed_cardinality))
        self.max_change_cardinality = max(2, int(max_change_cardinality))

    def profile_dataframe(
        self,
        df: pl.DataFrame,
        *,
        profile_id: str | None = None,
        name: str | None = None,
        timestamp_col: str | None = None,
        entity_col: str | None = None,
        label_col: str | None = None,
        source: SourceSpec | None = None,
        match_presets: bool = True,
    ) -> DatasetProfile:
        if df.width == 0:
            raise ValueError("Cannot profile an empty DataFrame with 0 columns.")

        if match_presets:
            preset_match = _pick_preset_match(
                df,
                profile_id=profile_id,
                name=name,
                timestamp_col=timestamp_col,
                entity_col=entity_col,
                label_col=label_col,
                source=source,
            )
            if preset_match is not None:
                return preset_match

        n_rows = max(1, df.height)

        # 1. Timestamp column
        if timestamp_col is not None:
            if timestamp_col not in df.columns:
                raise ValueError(f"Explicit timestamp_col {timestamp_col!r} not found in columns.")
            resolved_ts = timestamp_col
        else:
            ts_scores = [(col, _looks_like_timestamp(col, df[col])) for col in df.columns]
            ts_scores.sort(key=lambda item: item[1], reverse=True)
            if not ts_scores or ts_scores[0][1] == 0:
                raise ValueError(
                    "Could not auto-detect a timestamp column. Pass timestamp_col explicitly."
                )
            resolved_ts = ts_scores[0][0]

        # 2. Label column (optional)
        if label_col is not None:
            if label_col not in df.columns:
                raise ValueError(f"Explicit label_col {label_col!r} not found in columns.")
            resolved_label: str | None = label_col
        else:
            resolved_label = None
            for col in df.columns:
                if col == resolved_ts:
                    continue
                slug = slugify_name(col)
                if slug in ("is_attack_ip", "attack_ip", "login_successful", "is_success"):
                    continue
                if any(slug == h or slug.endswith(f"_{h}") for h in _LABEL_NAME_HINTS) and _is_boolean_or_binary(df[col]):
                    resolved_label = col
                    break

        # 3. Entity column (optional)
        if entity_col is not None:
            if entity_col not in df.columns:
                raise ValueError(f"Explicit entity_col {entity_col!r} not found in columns.")
            resolved_entity: str | None = entity_col
        else:
            resolved_entity = None
            best_entity_score = 0
            for col in df.columns:
                if col in (resolved_ts, resolved_label):
                    continue
                slug = slugify_name(col)
                score = 0
                for idx, hint in enumerate(_ENTITY_NAME_HINTS):
                    if slug == hint:
                        score = 100 - idx
                        break
                    if hint in slug:
                        score = max(score, 60 - idx)
                if score > best_entity_score:
                    best_entity_score = score
                    resolved_entity = col

        # 4. Build ColumnSpecs
        col_specs: list[ColumnSpec] = []
        detected_roles: set[str] = set()

        for col in df.columns:
            series = df[col]
            slug = slugify_name(col)

            if col == resolved_ts:
                col_specs.append(ColumnSpec(col, dtype="timestamp", role="none"))
                continue
            if resolved_entity is not None and col == resolved_entity:
                col_specs.append(ColumnSpec(col, dtype="entity", role="none"))
                continue
            if resolved_label is not None and col == resolved_label:
                col_specs.append(ColumnSpec(col, dtype="label", role="none"))
                continue

            # Ignore pure row-index / all-null columns
            if slug in _IGNORE_NAME_HINTS or series.null_count() == n_rows:
                col_specs.append(ColumnSpec(col, dtype="ignore", role="none"))
                continue

            role = _infer_semantic_role(col, series)
            if role == "attack_ip":
                col_specs.append(ColumnSpec(col, dtype="ignore", role="attack_ip"))
                continue

            if role != "none":
                detected_roles.add(role)

            n_unique = int(series.drop_nulls().n_unique())

            if role == "outcome" or (
                _is_boolean_or_binary(series, require_both=True)
                and series.dtype not in (pl.String, pl.Utf8)
            ):
                col_specs.append(ColumnSpec(col, dtype="binary", role=role))
            elif role in ("ip", "country", "region", "city", "asn", "user_agent", "browser", "os", "device"):
                is_high_card = role in ("ip", "user_agent", "city") or n_unique > self.max_embed_cardinality
                embed = (not is_high_card) and role not in ("region", "browser", "os") and n_unique >= 1
                track_novelty = role not in ("region", "browser", "os")
                track_change = role in ("country", "asn", "device")
                distinct_24h = role in ("ip", "country")
                col_specs.append(
                    ColumnSpec(
                        col,
                        dtype="categorical",
                        role=role,
                        embed=embed,
                        track_novelty=track_novelty,
                        track_change=track_change,
                        distinct_24h=distinct_24h,
                        null_sentinels=_detect_null_sentinels(series),
                    )
                )
            elif _is_numeric_dtype(series.dtype):
                # Treat low-cardinality integer IDs (like port/code) as numeric unless clearly categorical
                col_specs.append(
                    ColumnSpec(
                        col,
                        dtype="numeric",
                        role=role,
                        log_scale=_should_log_scale(series, role),
                    )
                )
            else:
                # Generic categorical column
                embed = 1 <= n_unique <= self.max_embed_cardinality
                track_change = 2 <= n_unique <= self.max_change_cardinality
                col_specs.append(
                    ColumnSpec(
                        col,
                        dtype="categorical",
                        role=role,
                        embed=embed,
                        track_novelty=True,
                        track_change=track_change,
                        distinct_24h=False,
                        null_sentinels=_detect_null_sentinels(series),
                    )
                )

        # 5. Determine active feature packs
        packs = ["temporal", "numeric", "categorical_novelty"]
        if "ip" in detected_roles:
            packs.append("ip")
        if "country" in detected_roles:
            packs.append("geo")
        if "outcome" in detected_roles:
            packs.append("outcome")
        if any(r in detected_roles for r in ("user_agent", "browser", "os")):
            packs.append("user_agent")

        # 6. Context display columns
        context_cols: list[str] = [resolved_ts]
        for spec in col_specs:
            if spec.dtype in ("numeric", "categorical", "binary") and len(context_cols) < 7:
                context_cols.append(spec.name)

        resolved_id = profile_id or (
            slugify_name(Path(source.path).stem)
            if source is not None and source.path
            else slugify_name(source.dataset.split("/")[-1])
            if source is not None and source.dataset
            else "custom_dataset"
        )
        resolved_name = name or resolved_id.replace("_", " ").title()

        return DatasetProfile(
            profile_id=resolved_id,
            name=resolved_name,
            timestamp_col=resolved_ts,
            entity_col=resolved_entity,
            label_col=resolved_label,
            feature_packs=tuple(packs),
            split_policy="auto",
            context_cols=tuple(context_cols),
            columns=tuple(col_specs),
            source=source,
            metadata={"auto_profiled": True, "sample_rows": int(df.height)},
        )

    def profile_source(
        self,
        source: str | SourceSpec | SourceConnector,
        *,
        sample_rows: int = 5000,
        profile_id: str | None = None,
        name: str | None = None,
        timestamp_col: str | None = None,
        entity_col: str | None = None,
        label_col: str | None = None,
        match_presets: bool = True,
    ) -> DatasetProfile:
        source_spec: SourceSpec | None
        if isinstance(source, str):
            source_spec = LocalFileConnector(source).source_spec()
        elif isinstance(source, SourceSpec):
            source_spec = source
        else:
            source_spec = source.source_spec()

        lf = open_lazy_frame(source)
        sample_df = lf.head(max(1, int(sample_rows))).collect()
        return self.profile_dataframe(
            sample_df,
            profile_id=profile_id,
            name=name,
            timestamp_col=timestamp_col,
            entity_col=entity_col,
            label_col=label_col,
            source=source_spec,
            match_presets=match_presets,
        )
