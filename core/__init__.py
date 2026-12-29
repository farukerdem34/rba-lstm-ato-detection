"""Core ML, profiling, feature engineering, and adaptive pipeline package.

Public names are resolved lazily (PEP 562) so lightweight subpackages such as
``core.siem`` can be imported without the heavy research extras (polars, sdv, ...).
"""

from __future__ import annotations

import importlib
import threading
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
    "AlertTier": "core.decision",
    "AutoProfiler": "core.profiler",
    "CausalStreamState": "core.features",
    "ColumnSpec": "core.schema",
    "CustomRuleSpec": "core.schema",
    "DatasetProfile": "core.schema",
    "DecisionConfig": "core.decision",
    "ECSDocument": "core.ecs",
    "FeatureEngine": "core.features",
    "FeatureEqualizer": "core.scoring",
    "FeaturePlan": "core.features",
    "KaggleHubConnector": "core.connectors",
    "LSTMAutoencoder": "core.model",
    "LocalFileConnector": "core.connectors",
    "OneOfNScoreModel": "core.scoring",
    "PipelineManager": "core.pipeline",
    "RBADataset": "core.model",
    "RuleCondition": "core.schema",
    "ScoreNormalizer": "core.scoring",
    "SourceConnector": "core.connectors",
    "SourceSpec": "core.schema",
    "VersionCompatibilityError": "core.registry",
    "available_devices": "core.train",
    "build_features": "core.preprocess",
    "compute_split_indices": "core.preprocess",
    "compute_test_errors": "core.evaluate",
    "connector_from_spec": "core.connectors",
    "create_windows": "core.preprocess",
    "decide_batch": "core.decision",
    "decide_window": "core.decision",
    "evaluate_predictions": "core.evaluate",
    "explain_all_windows": "core.explain",
    "explain_window": "core.explain",
    "extract_entity_events": "core.extract",
    "find_optimal_sigma": "core.autotune",
    "format_ecs_timestamp": "core.ecs",
    "get_preset": "core.presets",
    "list_candidate_entities": "core.extract",
    "list_presets": "core.presets",
    "list_versions": "core.registry",
    "open_lazy_frame": "core.connectors",
    "piecewise_raw_score": "core.scoring",
    "prune_versions": "core.registry",
    "rba_dataset_profile": "core.presets",
    "resolve_device": "core.train",
    "rollback_model": "core.registry",
    "run_full_evaluation": "core.evaluate",
    "run_preprocessing": "core.preprocess",
    "save_anomaly_plot": "core.evaluate",
    "suggest_preprocess_params": "core.autotune",
    "summarize_decisions": "core.decision",
    "train_model": "core.train",
    "tune_model_hyperparams": "core.autotune",
    "validate_required_siem_fields": "core.ecs",
}


_LAZY_LOCK = threading.Lock()


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'core' has no attribute {name!r}")
    with _LAZY_LOCK:
        if name in globals():
            return globals()[name]
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = list(_LAZY_EXPORTS)  # type: ignore[assignment]
