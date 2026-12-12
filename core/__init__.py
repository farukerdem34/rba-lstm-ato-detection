"""Core ML and data processing package for RBA-LSTM Account Takeover detection."""

from core.autotune import (
    find_optimal_sigma,
    suggest_preprocess_params,
    tune_model_hyperparams,
)
from core.evaluate import (
    compute_test_errors,
    evaluate_predictions,
    save_anomaly_plot,
)
from core.extract import (
    extract_user_sessions,
    list_candidate_users,
    resolve_csv_path,
)
from core.model import LSTMAutoencoder, RBADataset
from core.preprocess import (
    build_features,
    compute_split_indices,
    create_windows,
    run_preprocessing,
)
from core.synthetic import SCENARIO_CHOICES, generate_synthetic_user
from core.train import available_devices, resolve_device, train_model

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
