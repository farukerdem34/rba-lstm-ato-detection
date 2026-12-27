"""Core ML, profiling, feature engineering, and adaptive pipeline package.

Public names are resolved lazily (PEP 562) so lightweight subpackages such as
``core.siem`` can be imported without the heavy research extras (polars, sdv, ...).
"""

from __future__ import annotations

import importlib
import threading
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
    "AutoProfiler": "core.profiler",
    "CausalStreamState": "core.features",
    "ColumnSpec": "core.schema",
    "CustomRuleSpec": "core.schema",
    "DatasetProfile": "core.schema",
    "FeatureEngine": "core.features",
    "FeaturePlan": "core.features",
    "KaggleHubConnector": "core.connectors",
    "LSTMAutoencoder": "core.model",
    "LocalFileConnector": "core.connectors",
    "PipelineManager": "core.pipeline",
    "RBADataset": "core.model",
    "RuleCondition": "core.schema",
    "SourceConnector": "core.connectors",
    "SourceSpec": "core.schema",
    "available_devices": "core.train",
    "build_features": "core.preprocess",
    "compute_split_indices": "core.preprocess",
    "compute_test_errors": "core.evaluate",
    "connector_from_spec": "core.connectors",
    "create_windows": "core.preprocess",
    "evaluate_predictions": "core.evaluate",
    "extract_entity_events": "core.extract",
    "find_optimal_sigma": "core.autotune",
    "get_preset": "core.presets",
    "list_candidate_entities": "core.extract",
    "list_presets": "core.presets",
    "open_lazy_frame": "core.connectors",
    "rba_dataset_profile": "core.presets",
    "resolve_device": "core.train",
    "run_full_evaluation": "core.evaluate",
    "run_preprocessing": "core.preprocess",
    "save_anomaly_plot": "core.evaluate",
    "suggest_preprocess_params": "core.autotune",
    "train_model": "core.train",
    "tune_model_hyperparams": "core.autotune",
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
