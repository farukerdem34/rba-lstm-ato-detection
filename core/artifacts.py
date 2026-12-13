"""Workspace discovery, per-user artifact path layout, and stale checkpoint cleanup."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATA_DIR = "data"
DEFAULT_PROCESSED_DIR = "artifacts/processed"
DEFAULT_MODEL_DIR = "artifacts/model"
DEFAULT_LOCAL_CSV = "rba-data/rba-dataset.csv"


def detect_local_csv() -> str | None:
    """Return the local RBA CSV path if present."""
    return DEFAULT_LOCAL_CSV if os.path.isfile(DEFAULT_LOCAL_CSV) else None


def discover_parquet_files(data_dir: str = DEFAULT_DATA_DIR) -> list[str]:
    """List extracted single-user Parquet files sorted by name."""
    base = Path(data_dir)
    if not base.is_dir():
        return []
    return sorted(str(p) for p in base.glob("*.parquet"))


def artifact_dirs_for_parquet(parquet_path: str | None) -> tuple[str | None, str | None]:
    """Return isolated (processed_dir, model_dir) paths scoped to a specific Parquet file."""
    if not parquet_path:
        return None, None
    stem = Path(parquet_path).stem
    base = os.path.join("artifacts", stem)
    return os.path.join(base, "processed"), os.path.join(base, "model")


def siem_dir_for_parquet(parquet_path: str | None) -> str | None:
    """Return isolated SIEM-only directory for a Parquet file, separate from Model & Analysis."""
    if not parquet_path:
        return None
    return os.path.join("artifacts", "siem", Path(parquet_path).stem)


def has_siem_artifacts(siem_dir: str | None) -> bool:
    """Check whether SIEM-only preprocessing metadata exists."""
    return bool(siem_dir and os.path.isfile(os.path.join(siem_dir, "siem_meta.json")))


def has_processed_artifacts(processed_dir: str | None = DEFAULT_PROCESSED_DIR) -> bool:
    """Check whether required preprocessed tensor and metadata files exist."""
    if not processed_dir:
        return False
    required = ("meta.json", "train.pt", "val.pt", "test.pt")
    return all(os.path.isfile(os.path.join(processed_dir, name)) for name in required)


def has_model_artifacts(model_dir: str | None = DEFAULT_MODEL_DIR) -> bool:
    """Check whether trained model weights, config, and validation errors exist."""
    if not model_dir:
        return False
    required = ("best_model.pt", "model_config.json", "val_errors.npy")
    return all(os.path.isfile(os.path.join(model_dir, name)) for name in required)


def clear_model_artifacts(model_dir: str | None) -> bool:
    """Remove stale model artifacts from model_dir when preprocessing is re-run."""
    if not model_dir or not os.path.isdir(model_dir):
        return False
    removed = False
    for name in ("best_model.pt", "model_config.json", "val_errors.npy", "val_error_stats.npz"):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            os.remove(path)
            removed = True
    return removed
