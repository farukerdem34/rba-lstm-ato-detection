"""Tests for immutable model versioning, rollback, compatibility checks, and pruning."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from cli.main import main as cli_main
from core.preprocess import run_preprocessing
from core.presets import rba_dataset_profile
from core.registry import (
    VersionCompatibilityError,
    list_versions,
    load_registry,
    prune_versions,
    rollback_model,
)
from core.synthetic import generate_synthetic_entity
from core.train import train_model


@pytest.fixture()
def processed_dir(tmp_path: Path) -> Path:
    profile = rba_dataset_profile()
    _, parquet_path, _ = generate_synthetic_entity(
        profile,
        output_dir=str(tmp_path),
        num_events=120,
        scenario="impossible_travel",
        seed=42,
        synthesizer="heuristic",
    )
    out = tmp_path / "processed"
    run_preprocessing(
        input_parquet=str(parquet_path),
        profile=profile,
        output_dir=str(out),
        seq_len=5,
        test_buffer=10,
    )
    return out


def test_train_creates_immutable_versions_and_rollback_restores_weights(
    processed_dir: Path, tmp_path: Path
) -> None:
    model_dir = tmp_path / "model"

    cfg1 = train_model(
        data_dir=str(processed_dir),
        output_dir=str(model_dir),
        hidden_dim=8,
        num_layers=1,
        epochs=2,
        seed=1,
        device_arg="cpu",
        version_note="first",
    )
    cfg2 = train_model(
        data_dir=str(processed_dir),
        output_dir=str(model_dir),
        hidden_dim=12,
        num_layers=1,
        epochs=2,
        seed=2,
        device_arg="cpu",
        version_note="second",
    )

    v1 = cfg1["version_id"]
    v2 = cfg2["version_id"]
    assert v1 != v2

    versions = list_versions(str(model_dir))
    assert len(versions) == 2
    assert versions[0]["version_id"] == v2 and versions[0]["is_active"] is True
    assert versions[1]["version_id"] == v1 and versions[1]["is_active"] is False

    # Root mirrors active version (v2)
    with open(model_dir / "model_config.json", "r", encoding="utf-8") as f:
        assert json.load(f)["hidden_dim"] == 12

    # Roll back to previous (v1)
    activated = rollback_model(str(model_dir), data_dir=str(processed_dir))
    assert activated["version_id"] == v1

    with open(model_dir / "model_config.json", "r", encoding="utf-8") as f:
        assert json.load(f)["hidden_dim"] == 8
    root_state = torch.load(model_dir / "best_model.pt", weights_only=True)
    v1_state = torch.load(model_dir / "versions" / v1 / "best_model.pt", weights_only=True)
    for k in v1_state:
        assert torch.equal(root_state[k], v1_state[k])

    # Roll forward back to v2
    activated2 = rollback_model(str(model_dir), version_id=v2, data_dir=str(processed_dir))
    assert activated2["version_id"] == v2


def test_rollback_schema_compatibility_check_and_force(
    processed_dir: Path, tmp_path: Path
) -> None:
    model_dir = tmp_path / "model"
    cfg1 = train_model(
        data_dir=str(processed_dir),
        output_dir=str(model_dir),
        hidden_dim=8,
        num_layers=1,
        epochs=1,
        seed=1,
        device_arg="cpu",
    )
    train_model(
        data_dir=str(processed_dir),
        output_dir=str(model_dir),
        hidden_dim=8,
        num_layers=1,
        epochs=1,
        seed=2,
        device_arg="cpu",
    )

    # Mutate data meta.json to simulate incompatible re-preprocessing
    meta_path = processed_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["seq_len"] = 99
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(VersionCompatibilityError):
        rollback_model(str(model_dir), version_id=cfg1["version_id"], data_dir=str(processed_dir))

    # Force bypasses schema mismatch
    activated = rollback_model(
        str(model_dir),
        version_id=cfg1["version_id"],
        data_dir=str(processed_dir),
        force=True,
    )
    assert activated["version_id"] == cfg1["version_id"]


def test_legacy_unversioned_model_is_migrated_before_overwrite(
    processed_dir: Path, tmp_path: Path
) -> None:
    model_dir = tmp_path / "legacy_model"
    model_dir.mkdir()
    torch.save({"dummy": torch.zeros(1)}, model_dir / "best_model.pt")
    np.save(model_dir / "val_errors.npy", np.array([0.1, 0.2]))
    (model_dir / "model_config.json").write_text(
        json.dumps({"hidden_dim": 4, "best_val_loss": 0.15}), encoding="utf-8"
    )

    cfg = train_model(
        data_dir=str(processed_dir),
        output_dir=str(model_dir),
        hidden_dim=8,
        num_layers=1,
        epochs=1,
        seed=1,
        device_arg="cpu",
    )
    reg = load_registry(str(model_dir))
    ids = [v["version_id"] for v in reg["versions"]]
    assert ids[0] == "v0001_legacy"
    assert ids[1] == cfg["version_id"]
    assert (model_dir / "versions" / "v0001_legacy" / "best_model.pt").exists()


def test_prune_preserves_active_rolled_back_version(
    processed_dir: Path, tmp_path: Path
) -> None:
    model_dir = tmp_path / "model"
    v_ids = []
    for seed in (1, 2, 3):
        cfg = train_model(
            data_dir=str(processed_dir),
            output_dir=str(model_dir),
            hidden_dim=8,
            num_layers=1,
            epochs=1,
            seed=seed,
            device_arg="cpu",
        )
        v_ids.append(cfg["version_id"])

    # Roll back to oldest version v1, then prune keeping last 1
    rollback_model(str(model_dir), version_id=v_ids[0])
    pruned = prune_versions(str(model_dir), keep_last=1)
    assert pruned == [v_ids[1]]
    remaining_ids = {v["version_id"] for v in list_versions(str(model_dir))}
    assert remaining_ids == {v_ids[0], v_ids[2]}
    assert not os.path.exists(model_dir / "versions" / v_ids[1])


def test_cli_model_list_rollback_prune(
    processed_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = tmp_path / "cli_model"
    for seed in (1, 2):
        train_model(
            data_dir=str(processed_dir),
            output_dir=str(model_dir),
            hidden_dim=8,
            num_layers=1,
            epochs=1,
            seed=seed,
            device_arg="cpu",
        )

    cli_main(["model", "list", "--model-dir", str(model_dir), "--json"])
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 2

    cli_main(["model", "rollback", "--model-dir", str(model_dir), "--data-dir", str(processed_dir)])
    assert "rolled back" in capsys.readouterr().out.lower()

    cli_main(["model", "prune", "--model-dir", str(model_dir), "--keep-last", "2"])
    assert "nothing to prune" in capsys.readouterr().out.lower()


def test_mirror_version_validates_all_files_and_rejects_traversal(tmp_path: Path) -> None:
    from core.registry import _mirror_version_to_root, check_version_compatibility

    model_dir = tmp_path / "model"
    version_dir = tmp_path / "incomplete_v"
    model_dir.mkdir()
    version_dir.mkdir()
    (model_dir / "best_model.pt").write_bytes(b"good")
    (version_dir / "best_model.pt").write_bytes(b"bad")

    with pytest.raises(FileNotFoundError):
        _mirror_version_to_root(str(model_dir), str(version_dir))
    assert (model_dir / "best_model.pt").read_bytes() == b"good"

    ok, msg = check_version_compatibility(str(model_dir), "../escape", str(tmp_path))
    assert not ok
    assert "Invalid version_id" in msg


def test_prune_writes_registry_before_rmtree(
    processed_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    model_dir = tmp_path / "model"
    v_ids = [
        train_model(
            data_dir=str(processed_dir),
            output_dir=str(model_dir),
            hidden_dim=8,
            num_layers=1,
            epochs=1,
            seed=seed,
            device_arg="cpu",
        )["version_id"]
        for seed in (1, 2, 3)
    ]

    seen_during_rmtree: list[list[str]] = []
    real_rmtree = shutil.rmtree

    def spy_rmtree(path, *args, **kwargs):
        reg = load_registry(str(model_dir))
        seen_during_rmtree.append([v["version_id"] for v in reg["versions"]])
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", spy_rmtree)
    pruned = prune_versions(str(model_dir), keep_last=1)
    assert pruned == v_ids[:2]
    assert len(seen_during_rmtree) == 2
    for ids_on_disk in seen_during_rmtree:
        assert ids_on_disk == [v_ids[2]]


def test_clear_model_artifacts_resets_active_version(
    processed_dir: Path, tmp_path: Path
) -> None:
    from core.artifacts import clear_model_artifacts

    model_dir = tmp_path / "model"
    cfg = train_model(
        data_dir=str(processed_dir),
        output_dir=str(model_dir),
        hidden_dim=8,
        num_layers=1,
        epochs=1,
        seed=1,
        device_arg="cpu",
    )
    assert load_registry(str(model_dir))["active_version"] == cfg["version_id"]

    assert clear_model_artifacts(str(model_dir)) is True
    reg = load_registry(str(model_dir))
    assert reg["active_version"] is None
    assert len(reg["versions"]) == 1


def test_load_registry_handles_corrupt_json_and_allocate_avoids_collision(
    tmp_path: Path,
) -> None:
    from core.registry import allocate_version_dir

    model_dir = tmp_path / "corrupt"
    model_dir.mkdir()
    (model_dir / "registry.json").write_text("{not valid json", encoding="utf-8")
    assert load_registry(str(model_dir)) == {"active_version": None, "versions": []}

    vid1, vdir1 = allocate_version_dir(str(model_dir))
    vid2, vdir2 = allocate_version_dir(str(model_dir))
    assert vid1 != vid2
    assert os.path.isdir(vdir1) and os.path.isdir(vdir2)


def test_clear_model_artifacts_rejects_symlinks_and_outside_root(tmp_path: Path) -> None:
    from core.artifacts import clear_model_artifacts

    root = tmp_path / "artifacts"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_file = outside / "best_model.pt"
    secret_file.write_bytes(b"do-not-delete")

    # Outside allowed_root rejected
    with pytest.raises(ValueError, match="outside allowed root"):
        clear_model_artifacts(str(outside), allowed_root=str(root))
    assert secret_file.exists()

    # Symlinked model_dir rejected
    link_dir = root / "linked_model"
    link_dir.symlink_to(outside)
    with pytest.raises(ValueError, match="symlinked model directory"):
        clear_model_artifacts(str(link_dir), allowed_root=str(root))
    assert secret_file.exists()

    # Symlinked artifact file inside model_dir rejected
    model_dir = root / "real_model"
    model_dir.mkdir()
    (model_dir / "best_model.pt").symlink_to(secret_file)
    with pytest.raises(ValueError, match="symlinked artifact"):
        clear_model_artifacts(str(model_dir), allowed_root=str(root))
    assert secret_file.exists()
