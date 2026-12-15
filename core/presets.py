"""Built-in DatasetProfile presets for common sequential event & authentication schemas."""

from __future__ import annotations

from collections.abc import Callable

from core.schema import ColumnSpec, DatasetProfile, SourceSpec


def rba_dataset_profile(
    *,
    source: SourceSpec | None = None,
    profile_id: str = "rba_dataset",
    name: str = "Kaggle RBA Authentication Dataset",
) -> DatasetProfile:
    """Built-in profile matching dasgroup/rba-dataset."""
    resolved_source = source or SourceSpec(
        kind="kagglehub",
        dataset="dasgroup/rba-dataset",
        filename="rba-dataset.csv",
        format="csv",
    )
    return DatasetProfile(
        profile_id=profile_id,
        name=name,
        timestamp_col="Login Timestamp",
        timestamp_format="%Y-%m-%d %H:%M:%S%.f",
        entity_col="User ID",
        label_col="Is Account Takeover",
        feature_packs=(
            "temporal",
            "numeric",
            "categorical_novelty",
            "ip",
            "geo",
            "outcome",
            "user_agent",
        ),
        split_policy="pre_anomaly_anchor",
        context_cols=(
            "Login Timestamp",
            "Country",
            "City",
            "ASN",
            "Device Type",
            "Login Successful",
            "Is Attack IP",
        ),
        columns=(
            ColumnSpec("index", dtype="ignore"),
            ColumnSpec("Login Timestamp", dtype="timestamp"),
            ColumnSpec("User ID", dtype="entity"),
            ColumnSpec("Round-Trip Time [ms]", dtype="ignore"),
            ColumnSpec(
                "IP Address",
                dtype="categorical",
                role="ip",
                embed=False,
                track_novelty=True,
                distinct_24h=True,
            ),
            ColumnSpec(
                "Country",
                dtype="categorical",
                role="country",
                embed=True,
                track_novelty=True,
                track_change=True,
                distinct_24h=True,
            ),
            ColumnSpec(
                "Region",
                dtype="categorical",
                role="region",
                embed=False,
                track_novelty=False,
                null_sentinels=("-", ""),
            ),
            ColumnSpec(
                "City",
                dtype="categorical",
                role="city",
                embed=False,
                track_novelty=True,
                null_sentinels=("-", ""),
            ),
            ColumnSpec(
                "ASN",
                dtype="categorical",
                role="asn",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec(
                "User Agent String",
                dtype="categorical",
                role="user_agent",
                embed=False,
                track_novelty=True,
            ),
            ColumnSpec(
                "Browser Name and Version",
                dtype="categorical",
                role="browser",
                embed=False,
                track_novelty=False,
            ),
            ColumnSpec(
                "OS Name and Version",
                dtype="categorical",
                role="os",
                embed=False,
                track_novelty=False,
            ),
            ColumnSpec(
                "Device Type",
                dtype="categorical",
                role="device",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec("Login Successful", dtype="binary", role="outcome"),
            ColumnSpec("Is Attack IP", dtype="ignore", role="attack_ip"),
            ColumnSpec("Is Account Takeover", dtype="label"),
        ),
        source=resolved_source,
        metadata={"preset": "rba_dataset", "domain": "authentication"},
    )


def ecs_auth_profile(
    *,
    source: SourceSpec | None = None,
    profile_id: str = "ecs_auth",
    name: str = "Elasticsearch ECS Authentication Logs",
) -> DatasetProfile:
    """Built-in profile for flattened Elasticsearch Common Schema (ECS) authentication logs."""
    return DatasetProfile(
        profile_id=profile_id,
        name=name,
        timestamp_col="@timestamp",
        entity_col="user.name",
        label_col=None,
        feature_packs=(
            "temporal",
            "numeric",
            "categorical_novelty",
            "ip",
            "geo",
            "outcome",
            "user_agent",
        ),
        split_policy="auto",
        context_cols=(
            "@timestamp",
            "source.geo.country_iso_code",
            "source.geo.city_name",
            "source.as.number",
            "user_agent.device.name",
            "event.outcome",
        ),
        columns=(
            ColumnSpec("@timestamp", dtype="timestamp"),
            ColumnSpec("user.name", dtype="entity"),
            ColumnSpec(
                "source.ip",
                dtype="categorical",
                role="ip",
                embed=False,
                track_novelty=True,
                distinct_24h=True,
            ),
            ColumnSpec(
                "source.geo.country_iso_code",
                dtype="categorical",
                role="country",
                embed=True,
                track_novelty=True,
                track_change=True,
                distinct_24h=True,
            ),
            ColumnSpec(
                "source.geo.region_name",
                dtype="categorical",
                role="region",
                null_sentinels=("-", ""),
            ),
            ColumnSpec(
                "source.geo.city_name",
                dtype="categorical",
                role="city",
                track_novelty=True,
                null_sentinels=("-", ""),
            ),
            ColumnSpec(
                "source.as.number",
                dtype="categorical",
                role="asn",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec(
                "user_agent.original",
                dtype="categorical",
                role="user_agent",
                track_novelty=True,
            ),
            ColumnSpec("user_agent.name", dtype="categorical", role="browser"),
            ColumnSpec("user_agent.os.full", dtype="categorical", role="os"),
            ColumnSpec(
                "user_agent.device.name",
                dtype="categorical",
                role="device",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec("event.outcome", dtype="binary", role="outcome"),
        ),
        source=source,
        metadata={"preset": "ecs_auth", "domain": "authentication"},
    )


def splunk_cim_profile(
    *,
    source: SourceSpec | None = None,
    profile_id: str = "splunk_cim",
    name: str = "Splunk CIM Authentication Logs",
) -> DatasetProfile:
    """Built-in profile for Splunk Common Information Model (CIM) authentication events."""
    return DatasetProfile(
        profile_id=profile_id,
        name=name,
        timestamp_col="_time",
        entity_col="user",
        label_col=None,
        feature_packs=(
            "temporal",
            "numeric",
            "categorical_novelty",
            "ip",
            "geo",
            "outcome",
            "user_agent",
        ),
        split_policy="auto",
        context_cols=("_time", "src_country", "src_city", "src_asn", "device_type", "action"),
        columns=(
            ColumnSpec("_time", dtype="timestamp"),
            ColumnSpec("user", dtype="entity"),
            ColumnSpec(
                "src_ip",
                dtype="categorical",
                role="ip",
                track_novelty=True,
                distinct_24h=True,
            ),
            ColumnSpec(
                "src_country",
                dtype="categorical",
                role="country",
                embed=True,
                track_novelty=True,
                track_change=True,
                distinct_24h=True,
            ),
            ColumnSpec(
                "src_region",
                dtype="categorical",
                role="region",
                null_sentinels=("-", ""),
            ),
            ColumnSpec(
                "src_city",
                dtype="categorical",
                role="city",
                track_novelty=True,
                null_sentinels=("-", ""),
            ),
            ColumnSpec(
                "src_asn",
                dtype="categorical",
                role="asn",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec(
                "http_user_agent",
                dtype="categorical",
                role="user_agent",
                track_novelty=True,
            ),
            ColumnSpec("browser", dtype="categorical", role="browser"),
            ColumnSpec("os", dtype="categorical", role="os"),
            ColumnSpec(
                "device_type",
                dtype="categorical",
                role="device",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec("action", dtype="binary", role="outcome"),
        ),
        source=source,
        metadata={"preset": "splunk_cim", "domain": "authentication"},
    )


def transaction_fraud_profile(
    *,
    source: SourceSpec | None = None,
    profile_id: str = "transactions",
    name: str = "Entity Payment Transactions",
) -> DatasetProfile:
    """Built-in profile for entity-level payment/transaction fraud detection."""
    return DatasetProfile(
        profile_id=profile_id,
        name=name,
        timestamp_col="timestamp",
        entity_col="account_id",
        label_col="is_fraud",
        feature_packs=("temporal", "numeric", "categorical_novelty", "geo"),
        split_policy="auto",
        context_cols=("timestamp", "amount", "currency", "merchant_category", "country", "channel"),
        columns=(
            ColumnSpec("timestamp", dtype="timestamp"),
            ColumnSpec("account_id", dtype="entity"),
            ColumnSpec("amount", dtype="numeric", role="amount", log_scale=True),
            ColumnSpec(
                "currency",
                dtype="categorical",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec(
                "merchant_category",
                dtype="categorical",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec(
                "merchant_id",
                dtype="categorical",
                embed=False,
                track_novelty=True,
                distinct_24h=True,
            ),
            ColumnSpec(
                "country",
                dtype="categorical",
                role="country",
                embed=True,
                track_novelty=True,
                track_change=True,
                distinct_24h=True,
            ),
            ColumnSpec(
                "channel",
                dtype="categorical",
                role="device",
                embed=True,
                track_novelty=True,
                track_change=True,
            ),
            ColumnSpec("is_fraud", dtype="label"),
        ),
        source=source,
        metadata={"preset": "transactions", "domain": "transactions"},
    )


_PRESET_REGISTRY: dict[str, Callable[..., DatasetProfile]] = {
    "rba_dataset": rba_dataset_profile,
    "ecs_auth": ecs_auth_profile,
    "splunk_cim": splunk_cim_profile,
    "transactions": transaction_fraud_profile,
}


def list_presets() -> list[str]:
    """Return sorted names of all built-in DatasetProfile presets."""
    return sorted(_PRESET_REGISTRY.keys())


def get_preset(
    name: str,
    *,
    source: SourceSpec | None = None,
    profile_id: str | None = None,
) -> DatasetProfile:
    """Instantiate a built-in DatasetProfile preset by name."""
    key = name.strip().lower()
    if key not in _PRESET_REGISTRY:
        raise ValueError(
            f"Unknown preset {name!r}. Available presets: {', '.join(list_presets())}."
        )
    kwargs: dict[str, object] = {}
    if source is not None:
        kwargs["source"] = source
    if profile_id is not None:
        kwargs["profile_id"] = profile_id
    return _PRESET_REGISTRY[key](**kwargs)
