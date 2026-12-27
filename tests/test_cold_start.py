"""P0.2: Parquet-free / Polars-free cold start of the StreamingDetector."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from core.presets import rba_dataset_profile, transaction_fraud_profile
from core.siem import AnomalyInjectorFactory, EventRecord, StreamingDetector

PROFILE = rba_dataset_profile()


def _normal_events(n: int, *, start: datetime | None = None, vary: bool = False) -> list[EventRecord]:
    ts = start or datetime(2024, 1, 1, 9, 0, 0)
    rng = np.random.default_rng(0)
    events = []
    for i in range(n):
        ts = ts + timedelta(hours=float(20 + rng.integers(0, 8)))
        events.append(
            EventRecord.from_row(
                {
                    "Login Timestamp": ts,
                    "User ID": "u1",
                    "IP Address": f"10.0.0.{1 + i % 3}",
                    "Country": "US",
                    "Region": "CA",
                    "City": "San Francisco",
                    "ASN": str(7922 + (i % 6 if vary else 0)),
                    "User Agent String": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0",
                    "OS Name and Version": "Windows 10",
                    "Browser Name and Version": "Chrome 120",
                    "Device Type": "desktop",
                    "Login Successful": bool(i % 7),
                },
                PROFILE,
                entity_id="u1",
            )
        )
    return events


def _detector(**kw) -> StreamingDetector:
    base = {"seq_len": 5, "warmup_events": 30, "hidden_dim": 8, "num_layers": 1, "dropout": 0.0}
    base.update(kw)
    return StreamingDetector.from_cold_start(**base)


def _require_polars():
    """Require polars in CI so parity tests fail loudly instead of silently skipping."""
    if os.environ.get("CI"):
        import polars as pl

        return pl
    return pytest.importorskip("polars")


def test_cold_start_feature_columns_match_batch_build_features(tmp_path) -> None:
    pl = _require_polars()
    from core.preprocess import build_features
    from core.synthetic import generate_synthetic_entity

    for profile in (rba_dataset_profile(), transaction_fraud_profile()):
        _, parquet, _ = generate_synthetic_entity(
            profile, num_events=120, seed=1, output_dir=str(tmp_path), synthesizer="heuristic"
        )
        _, num_cols, cat_cols = build_features(pl.read_parquet(parquet), profile)
        det = _detector(profile=profile)
        assert det.num_cols == num_cols
        assert det.cat_cols == cat_cols


def test_cold_start_warmup_to_monitoring_without_polars() -> None:
    code = (
        "import sys\n"
        "from tests.test_cold_start import _detector, _normal_events\n"
        "det = _detector()\n"
        "assert not det.is_initialized\n"
        "alerts = [det.score_event(e) for e in _normal_events(55)]\n"
        "assert det.is_initialized and det.current_phase == 'MONITORING'\n"
        "assert alerts[0].phase == 'WARMUP' and alerts[-1].phase == 'MONITORING'\n"
        "import math; assert all(math.isfinite(a.score) for a in alerts)\n"
        "meta = det.export_meta()\n"
        "assert meta['warmup_events'] == 30 and len(meta['scaler_mean']) == len(meta['num_cols'])\n"
        "assert 'polars' not in sys.modules, 'polars was imported'\n"
    )
    root = Path(__file__).resolve().parents[1]
    res = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, cwd=root)
    assert res.returncode == 0, res.stderr


def test_export_meta_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        _detector().export_meta()


def test_poisoning_guard_excludes_rule_escalated_warmup_attack() -> None:
    normal = _normal_events(40)
    det = _detector()
    for ev in normal[:10]:
        det.score_event(ev)
    attack = AnomalyInjectorFactory.impossible_travel(
        profile=PROFILE,
        entity_id="u1",
        last_timestamp=det.last_timestamp,
        baseline_fields=det.last_baseline_fields,
    )
    attack_alerts = [det.score_event(a) for a in attack]
    escalated = [a for a in attack_alerts if a.tier in ("ALERT", "BLOCK")]
    assert escalated, "attack should trigger deterministic rule escalation during warmup"
    escalated_ids = {a.event_index for a in escalated}
    assert escalated_ids & {b[0] for b in det._cold_buffer} == set()
    attack_countries = {str(a.event.fields["Country"]) for a in escalated}

    for ev in normal[10:]:
        if det.is_initialized:
            break
        det.score_event(ev)
    assert det.is_initialized
    meta = det.export_meta()
    assert not (attack_countries - {"US"}) & set(meta["vocab"]["Country"])
    for _, _, _, win_ids in det._replay_windows:
        assert not escalated_ids & set(win_ids)


def test_cold_scaler_matches_preprocess_siem_stream(tmp_path) -> None:
    pl = _require_polars()
    from core.siem import ParquetReplaySource, preprocess_siem_stream
    from core.synthetic import generate_synthetic_entity

    _, parquet, _ = generate_synthetic_entity(
        PROFILE,
        num_events=120,
        scenario="impossible_travel",
        seed=7,
        output_dir=str(tmp_path),
        synthesizer="heuristic",
    )
    ref = preprocess_siem_stream(parquet, PROFILE, seq_len=5, warmup_events=30)
    # First 30 rows of this synthetic user are attack-free; use them as the live stream.
    df = pl.read_parquet(parquet).sort("Login Timestamp")
    assert df.head(30)["Is Account Takeover"].sum() == 0
    events = ParquetReplaySource(parquet, PROFILE, replay_all=True)
    det = _detector(profile=PROFILE, enable_rule_escalation=False)
    while not det.is_initialized:
        ev = events.next_event()
        assert ev is not None
        det.score_event(ev)
    meta = det.export_meta()
    assert meta["num_cols"] == ref["num_cols"]
    np.testing.assert_allclose(meta["scaler_mean"], ref["scaler_mean"], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(meta["scaler_var"], ref["scaler_var"], rtol=1e-6, atol=1e-9)
    assert meta["vocab"] == ref["vocab"]
    assert meta["cat_dims"] == ref["cat_dims"]


def test_constant_features_produce_finite_scaling() -> None:
    det = _detector()
    alerts = [det.score_event(e) for e in _normal_events(40)]
    meta = det.export_meta()
    assert np.all(np.isfinite(meta["scaler_scale"])) and np.all(np.asarray(meta["scaler_scale"]) > 0)
    idx = meta["num_cols"].index("is_private_ip")
    assert meta["scaler_var"][idx] == 0.0 and meta["scaler_scale"][idx] == 1.0
    assert all(np.isfinite(a.score) for a in alerts)


def test_max_cat_vocab_caps_vocab_size() -> None:
    events = _normal_events(35, vary=True)
    det = _detector(max_cat_vocab=3)
    for ev in events:
        det.score_event(ev)
    assert all(len(v) <= 3 for v in det.export_meta()["vocab"].values())
