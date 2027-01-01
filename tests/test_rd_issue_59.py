"""Regression tests for Issue #59 opt-in R&D features."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from core.evaluate import align_window_errors, compute_test_errors, evaluate_predictions
from core.explain import select_timestep_sq_errors
from core.model import LSTMAutoencoder
from core.presets import rba_dataset_profile
from core.siem.detector import StreamingDetector
from core.siem.schema import EventRecord
from core.train import _fit_mahalanobis_stats, _fit_oof_mahalanobis_stats, train_model


def _make_synthetic_dataset(tmp_path, *, seed: int = 7, n_train: int = 40, n_val: int = 24, n_test: int = 30):
    rng = np.random.default_rng(seed)
    seq_len = 5
    num_cols = ["f0", "f1", "f2", "f3"]
    cat_dims = [5, 4]

    def _sample(n: int, anomaly: bool = False):
        x_num = rng.normal(0.0, 0.5, size=(n, seq_len, len(num_cols))).astype(np.float32)
        x_cat = np.stack(
            [rng.integers(1, d, size=(n, seq_len)) for d in cat_dims],
            axis=-1,
        ).astype(np.int64)
        y = np.zeros(n, dtype=np.int64)
        if anomaly:
            idx = n // 2
            x_num[idx, -1, :] += 4.0
            y[idx] = 1
        return {
            "X_num": torch.from_numpy(x_num),
            "X_cat": torch.from_numpy(x_cat),
            "y": torch.from_numpy(y),
        }

    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    meta = {
        "num_cols": num_cols,
        "cat_cols": ["c0", "c1"],
        "cat_dims": cat_dims,
        "seq_len": seq_len,
    }
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    torch.save(_sample(n_train, anomaly=False), data_dir / "train.pt")
    torch.save(_sample(n_val, anomaly=False), data_dir / "val.pt")
    torch.save(_sample(n_test, anomaly=True), data_dir / "test.pt")
    return str(data_dir)


def test_model_default_state_dict_unchanged_and_opt_in_flags():
    torch.manual_seed(0)
    m_default = LSTMAutoencoder(num_dim=4, cat_dims=[5, 4], hidden_dim=8, num_layers=1)
    assert "cat_heads.0.weight" not in m_default.state_dict()
    assert not m_default.use_cat_heads
    assert not m_default.transfer_encoder_state

    x_num = torch.randn(3, 5, 4)
    x_cat = torch.randint(0, 4, (3, 5, 2))
    out, cat_logits = m_default.forward_with_cat(x_num, x_cat)
    assert out.shape == (3, 5, 4)
    assert cat_logits == []

    # transfer_encoder_state keeps exact same state_dict keys but changes forward output
    m_transfer = LSTMAutoencoder(
        num_dim=4,
        cat_dims=[5, 4],
        hidden_dim=8,
        num_layers=1,
        transfer_encoder_state=True,
    )
    m_transfer.load_state_dict(m_default.state_dict())
    out_transfer = m_transfer(x_num, x_cat)
    assert out_transfer.shape == (3, 5, 4)
    assert not torch.allclose(out, out_transfer)

    # use_cat_heads adds per-feature linear heads
    m_cat = LSTMAutoencoder(
        num_dim=4,
        cat_dims=[5, 4],
        hidden_dim=8,
        num_layers=1,
        use_cat_heads=True,
    )
    assert "cat_heads.0.weight" in m_cat.state_dict()
    assert "cat_heads.1.weight" in m_cat.state_dict()
    out_num, out_cats = m_cat.forward_with_cat(x_num, x_cat)
    assert out_num.shape == (3, 5, 4)
    assert [c.shape for c in out_cats] == [(3, 5, 5), (3, 5, 4)]

    # GRU transfer_encoder_state works
    m_gru = LSTMAutoencoder(
        num_dim=4,
        cat_dims=[5, 4],
        hidden_dim=8,
        num_layers=1,
        rnn_type="gru",
        transfer_encoder_state=True,
    )
    assert m_gru(x_num, x_cat).shape == (3, 5, 4)


def test_oof_mahalanobis_differs_from_insample_and_saves_weights_only(tmp_path):
    rng = np.random.default_rng(123)
    res = rng.normal(0.0, 1.0, size=(30, 4))
    insample = _fit_mahalanobis_stats(res)
    oof = _fit_oof_mahalanobis_stats(res, n_folds=3)
    assert int(oof["oof_folds"]) == 3
    assert oof["val_mahalanobis"].shape == (30,)
    assert np.all(oof["val_mahalanobis"] >= 0.0)
    assert not np.allclose(insample["val_mahalanobis"], oof["val_mahalanobis"])
    # Test scoring matrix matches full-data normal fit
    assert np.allclose(insample["precision"], oof["precision"])

    data_dir = _make_synthetic_dataset(tmp_path)
    out_dir = str(tmp_path / "model")
    cfg = train_model(
        data_dir=data_dir,
        output_dir=out_dir,
        hidden_dim=8,
        num_layers=1,
        epochs=3,
        batch_size=8,
        seed=42,
        device_arg="cpu",
        use_cat_heads=True,
        transfer_encoder_state=True,
        oof_mahalanobis_folds=3,
    )
    assert cfg["use_cat_heads"] is True
    assert cfg["transfer_encoder_state"] is True
    assert cfg["oof_mahalanobis_folds"] == 3

    bundle = compute_test_errors(data_dir, out_dir, scoring_mode="mahalanobis")
    metrics = evaluate_predictions(bundle["test_errors"], bundle["val_errors"], bundle["y_test"])
    assert metrics["roc_auc"] is not None
    assert metrics["pr_auc"] is not None


def test_alignment_helpers():
    recon = torch.zeros(2, 4, 3)
    target = torch.zeros(2, 4, 3)
    target[:, -1, :] = 2.0
    last_err, last_res = align_window_errors(recon, target, last_step_only=True)
    full_err, full_res = align_window_errors(recon, target, last_step_only=False)
    assert torch.allclose(last_err, torch.tensor([4.0, 4.0]))
    assert torch.allclose(full_err, torch.tensor([1.0, 1.0]))
    assert torch.allclose(last_res, full_res)

    sq = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(select_timestep_sq_errors(sq, alignment="last_step"), [3.0, 4.0])
    assert np.allclose(select_timestep_sq_errors(sq, alignment="full_window"), [2.0, 3.0])
    with pytest.raises(ValueError):
        select_timestep_sq_errors(sq, alignment="invalid")


def test_streaming_detector_time_decayed_stats_opt_in_and_state_roundtrip():
    profile = rba_dataset_profile()
    base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

    det_default = StreamingDetector.from_cold_start(
        profile=profile,
        seq_len=4,
        warmup_events=12,
        hidden_dim=8,
        num_layers=1,
        seed=42,
    )
    det_tds = StreamingDetector.from_cold_start(
        profile=profile,
        seq_len=4,
        warmup_events=12,
        hidden_dim=8,
        num_layers=1,
        seed=42,
        use_time_decayed_stats=True,
        decay_half_life_sec=3600.0,
    )
    assert det_default.use_time_decayed_stats is False
    assert det_tds.use_time_decayed_stats is True

    for i in range(25):
        ev = EventRecord(
            event_id=f"ev-{i}",
            entity_id="user-1",
            timestamp=base + timedelta(minutes=15 * i),
            fields={
                "IP Address": "10.0.0.1",
                "Country": "US",
                "City": "NYC",
                "ASN": "AS1234",
                "User Agent String": "Mozilla/5.0",
                "Browser Name and Version": "Chrome 120",
                "OS Name and Version": "Windows 11",
                "Device Type": "desktop",
                "Login Successful": True,
            },
        )
        det_default.score_event(ev)
        det_tds.score_event(ev)

    assert det_tds._tds_mse.count >= 12
    assert det_default._tds_mse.count == 0

    payload = det_tds.save_state()
    restored = StreamingDetector.from_state(payload)
    assert restored.use_time_decayed_stats is True
    assert restored._tds_mse.count == det_tds._tds_mse.count
    assert np.isclose(restored._tds_mse.mean, det_tds._tds_mse.mean)
