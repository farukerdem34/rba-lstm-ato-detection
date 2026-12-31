"""Focused regression tests for core ML training, preprocessing, evaluation, and autotune fixes."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
import torch

import core
from core.autotune import _estimate_acf_lag
from core.evaluate import ModelCompatibilityError, compute_test_errors
from core.model import LSTMAutoencoder
from core.preprocess import create_windows, run_preprocessing
from core.schema import ColumnSpec, DatasetProfile
from core.train import available_devices, resolve_device


def test_create_windows_pads_labeled_y_with_zero_not_first_label() -> None:
    """Short-history padding must not copy an initial anomaly label into padded prefix slots."""
    captured: list[np.ndarray] = []
    orig_swv = np.lib.stride_tricks.sliding_window_view

    def _spy(x, window_shape, axis=None, **kwargs):
        arr = np.asarray(x)
        if arr.ndim == 1:
            captured.append(arr.copy())
        return orig_swv(x, window_shape, axis=axis, **kwargs)

    x_num = np.ones((2, 3), dtype=np.float32)
    x_cat = np.zeros((2, 1), dtype=np.int64)
    y_labeled = np.array([1, 0], dtype=np.int64)

    with patch("core.preprocess.np.lib.stride_tricks.sliding_window_view", side_effect=_spy):
        _, _, y_win = create_windows(x_num, x_cat, y_labeled, seq_len=4, allow_pad=True)

    assert len(captured) == 1
    assert captured[0].tolist() == [0, 0, 1, 0]
    assert y_win.tolist() == [0.0]

    captured.clear()
    y_unlabeled = np.array([-1, -1], dtype=np.int64)
    with patch("core.preprocess.np.lib.stride_tricks.sliding_window_view", side_effect=_spy):
        _, _, y_win_unl = create_windows(x_num, x_cat, y_unlabeled, seq_len=4, allow_pad=True)

    assert captured[0].tolist() == [-1, -1, -1, -1]
    assert y_win_unl.tolist() == [-1.0]


def test_create_windows_uses_zero_copy_from_numpy() -> None:
    """create_windows must construct output tensors via torch.from_numpy (no double 3D copy)."""
    x_num = np.arange(24, dtype=np.float32).reshape(8, 3)
    x_cat = np.zeros((8, 1), dtype=np.int64)
    y = np.zeros(8, dtype=np.int64)

    with patch("core.preprocess.torch.from_numpy", wraps=torch.from_numpy) as spy:
        X_num_t, X_cat_t, y_t = create_windows(x_num, x_cat, y, seq_len=4)

    assert spy.call_count == 3
    assert X_num_t.shape == (5, 4, 3)
    assert X_cat_t.shape == (5, 4, 1)
    assert y_t.shape == (5,)
    assert X_num_t.dtype == torch.float32
    assert X_cat_t.dtype == torch.int64
    assert y_t.dtype == torch.float32


def test_reconstruct_from_sdv_samples_aligns_hour_and_weekend_monotonically() -> None:
    """_reconstruct_from_sdv_samples must honor SDV hour_of_day and is_weekend while staying strictly monotonic."""
    import pandas as pd
    from core.synthetic import _reconstruct_from_sdv_samples

    profile = DatasetProfile(
        profile_id="sdv_align",
        name="SDV Align",
        timestamp_col="ts",
        entity_col="uid",
        label_col="label",
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("uid", dtype="categorical"),
            ColumnSpec("amount", dtype="numeric", role="amount"),
            ColumnSpec("label", dtype="label"),
        ),
    )
    sampled = pd.DataFrame(
        {
            "log_delta_sec": [5.0, 4.0, 6.0, 4.5],
            "hour_of_day": [14.5, 9.25, 22.0, 8.75],
            "is_weekend": [False, True, True, False],
            "amount": [10.0, 20.0, 30.0, 40.0],
        }
    )
    start = datetime(2025, 1, 15, 9, 0, 0)  # Wednesday
    rows = _reconstruct_from_sdv_samples(sampled, profile, entity_id="u1", start_time=start)
    timestamps = [r["ts"] for r in rows]

    for prev, curr in zip(timestamps, timestamps[1:]):
        assert curr > prev

    for ts, (_, srow) in zip(timestamps, sampled.iterrows()):
        expected_hour = int(srow["hour_of_day"])
        expected_min = min(59, int(round((float(srow["hour_of_day"]) - expected_hour) * 60.0)))
        assert ts.hour == expected_hour
        assert ts.minute == expected_min
        assert (ts.isoweekday() >= 6) == bool(srow["is_weekend"])


def test_list_candidate_entities_single_entity_uses_lazy_select_not_full_collect(tmp_path: Path) -> None:
    """Single-entity listing must aggregate lazily via .select(pl.len(), ...) instead of full collect()."""
    from core.extract import list_candidate_entities

    src = tmp_path / "single.parquet"
    pl.DataFrame(
        {
            "ts": [datetime(2025, 1, 1, 0, i) for i in range(5)],
            "label": [0, 0, 1, 0, 1],
        }
    ).write_parquet(src)
    profile = DatasetProfile(
        profile_id="single_ent",
        name="Single",
        timestamp_col="ts",
        entity_col=None,
        label_col="label",
        columns=(ColumnSpec("ts", dtype="timestamp"), ColumnSpec("label", dtype="label")),
    )

    with patch.object(pl.LazyFrame, "select", wraps=pl.LazyFrame.select, autospec=True) as select_spy:
        df = list_candidate_entities(str(src), profile)

    assert select_spy.call_count >= 1
    assert df["entity_id"][0] == "default"
    assert df["total_events"][0] == 5
    assert df["anomaly_count"][0] == 2


def test_compute_test_errors_mahalanobis_missing_keys_raises_clear_error(tmp_path: Path) -> None:
    """Older val_error_stats.npz without val_mahalanobis must raise ModelCompatibilityError."""
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "model"
    data_dir.mkdir()
    model_dir.mkdir()

    meta = {"num_cols": ["f1", "f2"], "cat_dims": []}
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    torch.save(
        {
            "X_num": torch.zeros((2, 4, 2), dtype=torch.float32),
            "X_cat": torch.zeros((2, 4, 0), dtype=torch.int64),
            "y": torch.zeros(2, dtype=torch.float32),
        },
        data_dir / "test.pt",
    )

    model = LSTMAutoencoder(num_dim=2, cat_dims=[], hidden_dim=4, num_layers=1, dropout=0.0)
    torch.save(model.state_dict(), model_dir / "best_model.pt")
    mcfg = {"hidden_dim": 4, "num_layers": 1, "dropout": 0.0, "num_dim": 2, "num_cols": ["f1", "f2"], "cat_dims": []}
    (model_dir / "model_config.json").write_text(json.dumps(mcfg), encoding="utf-8")
    np.save(model_dir / "val_errors.npy", np.array([0.1, 0.2], dtype=np.float64))
    np.savez(
        model_dir / "val_error_stats.npz",
        mu=np.zeros(2, dtype=np.float64),
        precision=np.eye(2, dtype=np.float64),
    )

    with pytest.raises(ModelCompatibilityError, match="retrain"):
        compute_test_errors(str(data_dir), str(model_dir), scoring_mode="mahalanobis")


def test_core_lazy_export_is_thread_safe() -> None:
    """Concurrent lazy attribute access on core should import once and return the same object."""
    target = "resolve_device"
    existed = target in core.__dict__
    saved = core.__dict__.pop(target, None)
    import_calls = 0
    orig_import = core.importlib.import_module
    barrier = threading.Barrier(4)
    results: list[object] = []
    lock = threading.Lock()

    def _counting_import(name: str, package=None):
        nonlocal import_calls
        if name == "core.train":
            with lock:
                import_calls += 1
        return orig_import(name, package)

    def _worker():
        barrier.wait()
        val = getattr(core, target)
        with lock:
            results.append(val)

    try:
        with patch.object(core.importlib, "import_module", side_effect=_counting_import):
            threads = [threading.Thread(target=_worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert import_calls == 1
        assert len(results) == 4
        assert all(r is results[0] for r in results)
    finally:
        if existed:
            core.__dict__[target] = saved
        else:
            core.__dict__.pop(target, None)


def test_run_preprocessing_tail_split_fits_scaler_on_normal_rows_only(tmp_path: Path) -> None:
    """Even with chronological_tail split, labeled anomalous rows must not leak into StandardScaler."""
    n = 60
    start = datetime(2025, 1, 1, 8, 0, 0)
    timestamps = [start + timedelta(minutes=15 * i) for i in range(n)]
    amounts = [10.0] * n
    labels = [0] * n
    # Inject extreme anomaly inside the train split prefix
    amounts[5] = 10000.0
    labels[5] = 1

    df = pl.DataFrame(
        {
            "ts": timestamps,
            "user": ["u1"] * n,
            "amount": amounts,
            "is_anom": labels,
        }
    )
    parquet_path = tmp_path / "events.parquet"
    df.write_parquet(parquet_path)

    profile = DatasetProfile(
        profile_id="test-tail-scaler",
        name="Test Tail Scaler",
        timestamp_col="ts",
        entity_col="user",
        label_col="is_anom",
        split_policy="chronological_tail",
        columns=(
            ColumnSpec(name="ts", dtype="timestamp"),
            ColumnSpec(name="user", dtype="entity"),
            ColumnSpec(name="amount", dtype="numeric", role="amount"),
            ColumnSpec(name="is_anom", dtype="label"),
        ),
    )

    meta = run_preprocessing(
        str(parquet_path),
        profile,
        str(tmp_path / "processed"),
        seq_len=5,
        train_ratio=0.7,
        test_buffer=10,
    )
    assert meta["splits"]["strategy"] == "chronological_tail"
    amount_cols = [i for i, c in enumerate(meta["num_cols"]) if "amount" in c]
    assert amount_cols, f"No amount column found in {meta['num_cols']}"
    assert meta["scaler_mean"][amount_cols[0]] == pytest.approx(10.0, abs=1e-6)


def test_available_devices_prefers_cuda_over_mps() -> None:
    """CUDA must take priority over MPS when both accelerators are available."""
    with (
        patch("core.train.torch.cuda.is_available", return_value=True),
        patch("core.train.torch.backends.mps.is_available", return_value=True),
    ):
        assert available_devices() == ["cuda", "mps", "cpu"]
        assert resolve_device("auto") == torch.device("cuda")


def test_estimate_acf_lag_divides_by_n_minus_lag() -> None:
    """ACF denominator must be n - lag (not n) for the dot product of length n - lag."""
    # Alternating series length 12: s = [-1, 1, -1, 1, ...]
    # For lag = 4: dot(s[:-4], s[4:]) = 8.
    # Dividing by n-lag (8) -> 1.0 >= 1.96/sqrt(12) (~0.566) -> lag 4 is significant.
    # For a smaller signal constructed to fall strictly between dot/n and dot/(n-lag):
    # n = 12, threshold = 1.96 / sqrt(12) = 0.565803.
    # With lag = 4, n - lag = 8. If normalized dot == 5.5:
    #   5.5 / 12 = 0.4583 < 0.5658 (missed when dividing by n)
    #   5.5 / 8  = 0.6875 >= 0.5658 (detected when dividing by n - lag)
    arr = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # Verify exact math against n-lag normalization
    s = (arr - arr.mean()) / arr.std()
    lag = 4
    n = len(arr)
    threshold = 1.96 / np.sqrt(n)
    acf_n = abs(float(np.dot(s[:-lag], s[lag:]) / n))
    acf_n_minus_lag = abs(float(np.dot(s[:-lag], s[lag:]) / (n - lag)))
    assert acf_n < threshold <= acf_n_minus_lag

    df = pl.DataFrame({"log_time_delta": arr})
    assert _estimate_acf_lag(df, min_lag=4, max_lag=4) == 4
