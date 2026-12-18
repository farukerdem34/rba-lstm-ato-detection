"""Composable causal feature engineering with batch-stream parity."""

from core.features.engine import (
    CausalStreamState,
    FeatureEngine,
    FeaturePlan,
    build_feature_plan,
)
from core.features.parsing import (
    AUTO_UA_REGEX,
    LEGACY_OS_REGEX,
    clean_categorical_value,
    normalize_binary_series,
    normalize_binary_value,
    parse_timestamp_column,
    parse_timestamp_value,
)

__all__ = [
    "AUTO_UA_REGEX",
    "LEGACY_OS_REGEX",
    "CausalStreamState",
    "FeatureEngine",
    "FeaturePlan",
    "build_feature_plan",
    "clean_categorical_value",
    "normalize_binary_series",
    "normalize_binary_value",
    "parse_timestamp_column",
    "parse_timestamp_value",
]
