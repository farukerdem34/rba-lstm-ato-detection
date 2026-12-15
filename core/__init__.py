"""Core ML, profiling, feature engineering, and adaptive pipeline package."""

from core.autotune import (
    find_optimal_sigma,
    suggest_preprocess_params,
    tune_model_hyperparams,
)
from core.connectors import (
    KaggleHubConnector,
    LocalFileConnector,
    SourceConnector,
    connector_from_spec,
    open_lazy_frame,
)
from core.evaluate import (
    compute_test_errors,
    evaluate_predictions,
    run_full_evaluation,
    save_anomaly_plot,
)
from core.extract import (
    extract_entity_events,
    list_all_entity_ids,
    list_candidate_entities,
    select_random_entity_id,
)
from core.features import CausalStreamState, FeatureEngine, FeaturePlan
from core.model import LSTMAutoencoder, RBADataset
from core.pipeline import PipelineManager
from core.preprocess import (
    build_features,
    compute_split_indices,
    create_windows,
    run_preprocessing,
)
from core.presets import get_preset, list_presets, rba_dataset_profile
from core.profiler import AutoProfiler
from core.schema import ColumnSpec, CustomRuleSpec, DatasetProfile, RuleCondition, SourceSpec
from core.train import available_devices, resolve_device, train_model

__all__ = [
    "AutoProfiler",
    "CausalStreamState",
    "ColumnSpec",
    "CustomRuleSpec",
    "DatasetProfile",
    "FeatureEngine",
    "FeaturePlan",
    "KaggleHubConnector",
    "LSTMAutoencoder",
    "LocalFileConnector",
    "PipelineManager",
    "RBADataset",
    "RuleCondition",
    "SourceConnector",
    "SourceSpec",
    "available_devices",
    "build_features",
    "compute_split_indices",
    "compute_test_errors",
    "connector_from_spec",
    "create_windows",
    "evaluate_predictions",
    "extract_entity_events",
    "find_optimal_sigma",
    "get_preset",
    "list_all_entity_ids",
    "list_candidate_entities",
    "list_presets",
    "open_lazy_frame",
    "rba_dataset_profile",
    "resolve_device",
    "run_full_evaluation",
    "run_preprocessing",
    "save_anomaly_plot",
    "select_random_entity_id",
    "suggest_preprocess_params",
    "train_model",
    "tune_model_hyperparams",
]
