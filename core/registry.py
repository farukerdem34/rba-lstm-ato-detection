"""Immutable model versioning, rollback, and pruning for RBA-LSTM artifacts."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from core.schema import atomic_write_json

logger = logging.getLogger(__name__)

REGISTRY_FILENAME = "registry.json"
REGISTRY_LOCK_FILENAME = ".registry.lock"
VERSIONS_DIRNAME = "versions"
REQUIRED_ARTIFACT_FILES = ("best_model.pt", "val_errors.npy", "model_config.json")
OPTIONAL_ARTIFACT_FILES = ("val_error_stats.npz",)
ALL_ARTIFACT_FILES = REQUIRED_ARTIFACT_FILES + OPTIONAL_ARTIFACT_FILES


class VersionCompatibilityError(ValueError):
    """Raised when a target model version does not match the current data schema."""


def compute_meta_hash(meta: dict[str, Any]) -> str:
    """Return a stable short SHA-256 hash of schema-defining dataset metadata."""
    payload = {
        "profile_hash": meta.get("profile_hash"),
        "num_cols": list(meta.get("num_cols", [])),
        "cat_dims": [int(d) for d in meta.get("cat_dims", [])],
        "seq_len": meta.get("seq_len"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _registry_path(model_dir: str) -> str:
    return os.path.join(model_dir, REGISTRY_FILENAME)


def _versions_root(model_dir: str) -> str:
    return os.path.join(model_dir, VERSIONS_DIRNAME)


@contextmanager
def _registry_lock(model_dir: str) -> Iterator[None]:
    """Serialize registry mutations using an advisory flock file."""
    os.makedirs(model_dir, exist_ok=True)
    lock_path = os.path.join(model_dir, REGISTRY_LOCK_FILENAME)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _atomic_copy_file(src: str, dst: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".tmp_")
    os.close(fd)
    try:
        shutil.copy2(src, tmp_path)
        with open(tmp_path, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _mirror_version_to_root(model_dir: str, version_dir: str) -> None:
    """Mirror an immutable version directory's files into model_dir root atomically."""
    for fname in REQUIRED_ARTIFACT_FILES:
        src = os.path.join(version_dir, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Model version artifact missing: {src}")
    for fname in REQUIRED_ARTIFACT_FILES:
        _atomic_copy_file(os.path.join(version_dir, fname), os.path.join(model_dir, fname))

    for fname in OPTIONAL_ARTIFACT_FILES:
        src = os.path.join(version_dir, fname)
        dst = os.path.join(model_dir, fname)
        if os.path.exists(src):
            _atomic_copy_file(src, dst)
        elif os.path.exists(dst):
            os.unlink(dst)


def load_registry(model_dir: str) -> dict[str, Any]:
    """Load registry.json from model_dir, returning an empty registry if absent or corrupt."""
    path = _registry_path(model_dir)
    if not os.path.exists(path):
        return {"active_version": None, "versions": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("registry.json root must be a JSON object")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Corrupt registry at %s (%s); treating as empty.", path, exc)
        return {"active_version": None, "versions": []}
    return {
        "active_version": data.get("active_version"),
        "versions": list(data.get("versions", [])),
    }


def _next_version_seq(registry: dict[str, Any]) -> int:
    max_seq = 0
    for entry in registry.get("versions", []):
        vid = str(entry.get("version_id", ""))
        if vid.startswith("v"):
            head = vid[1:].split("_", 1)[0]
            if head.isdigit():
                max_seq = max(max_seq, int(head))
    return max_seq + 1


def _snapshot_legacy_if_needed(model_dir: str, registry: dict[str, Any]) -> None:
    """Preserve pre-versioning root artifacts as v0001_legacy before overwriting."""
    if registry["versions"]:
        return
    if not all(os.path.exists(os.path.join(model_dir, f)) for f in REQUIRED_ARTIFACT_FILES):
        return

    legacy_id = "v0001_legacy"
    legacy_dir = os.path.join(_versions_root(model_dir), legacy_id)
    os.makedirs(legacy_dir, exist_ok=True)
    for fname in ALL_ARTIFACT_FILES:
        src = os.path.join(model_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(legacy_dir, fname))

    with open(os.path.join(legacy_dir, "model_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    registry["versions"].append({
        "version_id": legacy_id,
        "created_at": datetime.now(UTC).isoformat(),
        "best_val_loss": cfg.get("best_val_loss"),
        "best_epoch": cfg.get("best_epoch"),
        "rnn_type": cfg.get("rnn_type"),
        "hidden_dim": cfg.get("hidden_dim"),
        "num_layers": cfg.get("num_layers"),
        "seq_len": cfg.get("seq_len"),
        "data_meta_hash": cfg.get("data_meta_hash"),
        "note": "Migrated from pre-versioning model artifacts",
    })
    registry["active_version"] = legacy_id


def allocate_version_dir(model_dir: str) -> tuple[str, str]:
    """Allocate a new immutable version ID and directory (migrating legacy root if present)."""
    with _registry_lock(model_dir):
        registry = load_registry(model_dir)
        _snapshot_legacy_if_needed(model_dir, registry)
        if registry["versions"] and not os.path.exists(_registry_path(model_dir)):
            atomic_write_json(_registry_path(model_dir), registry)

        seq = _next_version_seq(registry)
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        versions_root = _versions_root(model_dir)
        os.makedirs(versions_root, exist_ok=True)
        version_id = f"v{seq:04d}_{stamp}"
        while True:
            version_dir = os.path.join(versions_root, version_id)
            try:
                os.makedirs(version_dir, exist_ok=False)
                return version_id, version_dir
            except FileExistsError:
                version_id = f"v{seq:04d}_{stamp}_{uuid.uuid4().hex[:6]}"


def commit_version(
    model_dir: str,
    version_id: str,
    train_config: dict[str, Any],
    *,
    data_meta_hash: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Register an immutable version directory and atomically promote it as active."""
    with _registry_lock(model_dir):
        version_dir = os.path.join(_versions_root(model_dir), version_id)
        _mirror_version_to_root(model_dir, version_dir)

        registry = load_registry(model_dir)
        entry = {
            "version_id": version_id,
            "created_at": datetime.now(UTC).isoformat(),
            "best_val_loss": train_config.get("best_val_loss"),
            "best_epoch": train_config.get("best_epoch"),
            "rnn_type": train_config.get("rnn_type"),
            "hidden_dim": train_config.get("hidden_dim"),
            "num_layers": train_config.get("num_layers"),
            "seq_len": train_config.get("seq_len"),
            "data_meta_hash": data_meta_hash or train_config.get("data_meta_hash"),
            "note": note or "",
        }
        registry["versions"] = [
            v for v in registry["versions"] if v.get("version_id") != version_id
        ]
        registry["versions"].append(entry)
        registry["active_version"] = version_id
        atomic_write_json(_registry_path(model_dir), registry)
        return entry


def list_versions(model_dir: str) -> list[dict[str, Any]]:
    """Return registered versions (newest first), annotated with `is_active`."""
    registry = load_registry(model_dir)
    active = registry.get("active_version")
    items = []
    for entry in reversed(registry.get("versions", [])):
        row = dict(entry)
        row["is_active"] = row.get("version_id") == active
        items.append(row)
    return items


def check_version_compatibility(
    model_dir: str,
    version_id: str,
    data_dir: str,
) -> tuple[bool, str]:
    """Check whether a stored model version matches data_dir/meta.json."""
    if os.path.basename(version_id) != version_id or version_id in ("", ".", ".."):
        return False, f"Invalid version_id: {version_id!r}."
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(meta_path):
        return True, "meta.json not found; compatibility check skipped."

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    current_hash = compute_meta_hash(meta)

    version_cfg_path = os.path.join(_versions_root(model_dir), version_id, "model_config.json")
    if not os.path.exists(version_cfg_path):
        return False, f"Missing model_config.json for version {version_id}."

    with open(version_cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    stored_hash = cfg.get("data_meta_hash")
    if stored_hash is not None:
        if stored_hash == current_hash:
            return True, "ok"
        return (
            False,
            (f"Dataset schema hash mismatch for {version_id}: "
            f"model={stored_hash} vs data={current_hash}."),
        )

    # Fallback for legacy versions without data_meta_hash
    if (
        cfg.get("num_dim") != len(meta.get("num_cols", []))
        or list(cfg.get("cat_dims", [])) != list(meta.get("cat_dims", []))
        or (cfg.get("seq_len") is not None and cfg.get("seq_len") != meta.get("seq_len"))
    ):
        return False, f"Model schema in {version_id} does not match {meta_path}."
    return True, "ok"


def rollback_model(
    model_dir: str,
    version_id: str | None = None,
    *,
    data_dir: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Activate a target version (or the previous version when version_id is None)."""
    with _registry_lock(model_dir):
        registry = load_registry(model_dir)
        versions = registry.get("versions", [])
        if not versions:
            raise ValueError(f"No registered model versions in {model_dir}.")

        active = registry.get("active_version")
        if version_id is None:
            candidates = [v for v in versions if v.get("version_id") != active]
            if not candidates:
                raise ValueError("No previous model version available to roll back to.")
            target = candidates[-1]
            version_id = str(target["version_id"])
        else:
            matches = [v for v in versions if v.get("version_id") == version_id]
            if not matches:
                raise ValueError(f"Model version '{version_id}' not found in {model_dir}.")
            target = matches[0]

        if data_dir is not None and not force:
            ok, reason = check_version_compatibility(model_dir, version_id, data_dir)
            if not ok:
                raise VersionCompatibilityError(reason)

        version_dir = os.path.join(_versions_root(model_dir), version_id)
        _mirror_version_to_root(model_dir, version_dir)

        registry["active_version"] = version_id
        atomic_write_json(_registry_path(model_dir), registry)
        result = dict(target)
        result["is_active"] = True
        return result


def prune_versions(model_dir: str, keep_last: int = 5) -> list[str]:
    """Delete older versions beyond keep_last while always preserving active_version."""
    if keep_last < 1:
        raise ValueError("keep_last must be >= 1.")

    with _registry_lock(model_dir):
        registry = load_registry(model_dir)
        versions = registry.get("versions", [])
        if len(versions) <= keep_last:
            return []

        active = registry.get("active_version")
        keep_ids = {v["version_id"] for v in versions[-keep_last:]}
        if active is not None:
            keep_ids.add(active)

        pruned: list[str] = []
        remaining: list[dict[str, Any]] = []
        for entry in versions:
            vid = str(entry["version_id"])
            if vid in keep_ids:
                remaining.append(entry)
            else:
                pruned.append(vid)

        # Persist registry before deleting directories so a crash never leaves dangling refs.
        registry["versions"] = remaining
        atomic_write_json(_registry_path(model_dir), registry)

        for vid in pruned:
            vdir = os.path.join(_versions_root(model_dir), vid)
            if os.path.isdir(vdir):
                shutil.rmtree(vdir)
        return pruned
