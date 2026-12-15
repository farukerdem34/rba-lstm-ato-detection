"""Core ML and data processing package for RBA-LSTM Account Takeover detection.

Public names are resolved lazily (PEP 562) so lightweight subpackages such as
``core.siem`` can be imported without the heavy research extras (polars, sdv, ...).
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
    "find_optimal_sigma": "core.autotune",
    "suggest_preprocess_params": "core.autotune",
    "tune_model_hyperparams": "core.autotune",
    "compute_test_errors": "core.evaluate",
    "evaluate_predictions": "core.evaluate",
    "save_anomaly_plot": "core.evaluate",
    "extract_user_sessions": "core.extract",
    "list_candidate_users": "core.extract",
    "resolve_csv_path": "core.extract",
    "LSTMAutoencoder": "core.model",
    "RBADataset": "core.model",
    "build_features": "core.preprocess",
    "compute_split_indices": "core.preprocess",
    "create_windows": "core.preprocess",
    "run_preprocessing": "core.preprocess",
    "SCENARIO_CHOICES": "core.synthetic",
    "generate_synthetic_user": "core.synthetic",
    "available_devices": "core.train",
    "resolve_device": "core.train",
    "train_model": "core.train",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'core' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "LSTMAutoencoder",
    "RBADataset",
    "SCENARIO_CHOICES",
    "available_devices",
    "build_features",
    "compute_split_indices",
    "compute_test_errors",
    "create_windows",
    "evaluate_predictions",
    "extract_user_sessions",
    "find_optimal_sigma",
    "generate_synthetic_user",
    "list_candidate_users",
    "resolve_csv_path",
    "resolve_device",
    "run_preprocessing",
    "save_anomaly_plot",
    "suggest_preprocess_params",
    "train_model",
    "tune_model_hyperparams",
]
