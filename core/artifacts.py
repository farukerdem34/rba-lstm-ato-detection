"""Workspace directory layout, dataset/entity artifact discovery, and stale checkpoint cleanup."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from core.extract import sanitize_entity_slug
from core.schema import slugify_name

DEFAULT_ARTIFACTS_ROOT = "artifacts"
DATASETS_DIRNAME = "datasets"
ENTITIES_DIRNAME = "entities"
PROFILE_FILENAME = "profile.json"
EVENTS_FILENAME = "events.parquet"


@dataclass(frozen=True)
class EntityWorkspace:
    """Isolated artifact directories for a single (dataset_id, entity_id) pair."""

    root_dir: str
    dataset_id: str
    entity_id: str
    entity_slug: str
    dataset_dir: str
    profile_path: str
    entity_dir: str
    events_path: str
    processed_dir: str
    model_dir: str
    siem_dir: str
    eval_dir: str


def dataset_dir(dataset_id: str, root_dir: str = DEFAULT_ARTIFACTS_ROOT) -> str:
    return os.path.join(root_dir, DATASETS_DIRNAME, slugify_name(dataset_id))


def dataset_profile_path(dataset_id: str, root_dir: str = DEFAULT_ARTIFACTS_ROOT) -> str:
    return os.path.join(dataset_dir(dataset_id, root_dir), PROFILE_FILENAME)


def entity_workspace(
    dataset_id: str,
    entity_id: str,
    *,
    root_dir: str = DEFAULT_ARTIFACTS_ROOT,
) -> EntityWorkspace:
    d_dir = dataset_dir(dataset_id, root_dir)
    slug = sanitize_entity_slug(entity_id)
    e_dir = os.path.join(d_dir, ENTITIES_DIRNAME, slug)
    return EntityWorkspace(
        root_dir=root_dir,
        dataset_id=dataset_id,
        entity_id=str(entity_id),
        entity_slug=slug,
        dataset_dir=d_dir,
        profile_path=os.path.join(d_dir, PROFILE_FILENAME),
        entity_dir=e_dir,
        events_path=os.path.join(e_dir, EVENTS_FILENAME),
        processed_dir=os.path.join(e_dir, "processed"),
        model_dir=os.path.join(e_dir, "model"),
        siem_dir=os.path.join(e_dir, "siem"),
        eval_dir=os.path.join(e_dir, "eval"),
    )


def discover_dataset_ids(root_dir: str = DEFAULT_ARTIFACTS_ROOT) -> list[str]:
    """List registered dataset IDs that have a profile.json under root_dir/datasets/."""
    base = Path(root_dir) / DATASETS_DIRNAME
    if not base.is_dir():
        return []
    return sorted(
        p.name for p in base.iterdir() if p.is_dir() and (p / PROFILE_FILENAME).is_file()
    )


def discover_entity_slugs(
    dataset_id: str,
    root_dir: str = DEFAULT_ARTIFACTS_ROOT,
) -> list[str]:
    """List extracted entity slugs for a given dataset_id."""
    base = Path(dataset_dir(dataset_id, root_dir)) / ENTITIES_DIRNAME
    if not base.is_dir():
        return []
    return sorted(
        p.name for p in base.iterdir() if p.is_dir() and (p / EVENTS_FILENAME).is_file()
    )


def has_processed_artifacts(processed_dir: str | None) -> bool:
    if not processed_dir:
        return False
    return all(
        os.path.isfile(os.path.join(processed_dir, name))
        for name in ("meta.json", "train.pt", "val.pt", "test.pt")
    )


def has_model_artifacts(model_dir: str | None) -> bool:
    if not model_dir:
        return False
    return all(
        os.path.isfile(os.path.join(model_dir, name))
        for name in ("best_model.pt", "model_config.json", "val_errors.npy")
    )


def has_siem_artifacts(siem_dir: str | None) -> bool:
    return bool(siem_dir and os.path.isfile(os.path.join(siem_dir, "siem_meta.json")))


def clear_model_artifacts(model_dir: str | None, *, allowed_root: str | None = None) -> bool:
    if not model_dir:
        return False
    if os.path.islink(model_dir):
        raise ValueError(f"Refusing to clear symlinked model directory: {model_dir}")
    model_path = Path(model_dir).resolve()
    if allowed_root is not None:
        root_path = Path(allowed_root).resolve()
        if not model_path.is_relative_to(root_path):
            raise ValueError(
                f"Refusing to clear model directory outside allowed root {root_path}: {model_path}"
            )
    if not model_path.is_dir():
        return False
    removed = False
    for name in ("best_model.pt", "model_config.json", "val_errors.npy", "val_error_stats.npz"):
        path = os.path.join(model_dir, name)
        if os.path.islink(path):
            raise ValueError(f"Refusing to remove symlinked artifact: {path}")
        if os.path.isfile(path):
            if not Path(path).resolve().is_relative_to(model_path):
                raise ValueError(f"Refusing to remove artifact outside model directory: {path}")
            os.remove(path)
            removed = True
    from core.registry import REGISTRY_FILENAME, _registry_lock, load_registry
    from core.schema import atomic_write_json

    reg_path = os.path.join(model_dir, REGISTRY_FILENAME)
    if os.path.islink(reg_path):
        raise ValueError(f"Refusing to modify symlinked registry file: {reg_path}")
    if os.path.isfile(reg_path):
        with _registry_lock(model_dir):
            registry = load_registry(model_dir)
            if registry.get("active_version") is not None:
                registry["active_version"] = None
                atomic_write_json(reg_path, registry)
                removed = True
    return removed
