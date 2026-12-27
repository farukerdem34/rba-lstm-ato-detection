"""Regression tests for Cluster 1 ML rigor fixes."""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from scipy import special, stats

from core.autotune import find_optimal_sigma
from core.benchmark import format_markdown_report, run_scenario_eval
from core.evaluate import compute_test_errors
from core.model import LSTMAutoencoder
from core.preprocess import run_preprocessing
from core.schema import ColumnSpec, DatasetProfile
from core.scoring import OneOfNScoreModel


def test_one_of_n_bic_includes_log_jacobian_in_x_space() -> None:
    """Log-Normal and Log-GMM BICs must include -sum(log(x + eps)) for exact x-space comparison."""
    rng = np.random.default_rng(7)
    # Small-scale Log-Normal data where y = log(x + eps) is strongly negative
    x = rng.lognormal(mean=-8.0, sigma=0.4, size=120)
    eps = 1e-9
    model = OneOfNScoreModel(eps=eps).fit(x)

    n = len(x)
    y = np.log(x + eps)
    jacobian = -float(np.sum(y))

    # Recompute exact x-space log-likelihoods & BICs
    ln_p = model.lognorm_params
    ll_ln = float(np.sum(stats.t.logpdf(y, df=ln_p["df"], loc=ln_p["mu"], scale=ln_p["scale"]))) + jacobian
    bic_ln = -2.0 * ll_ln + 2.0 * np.log(max(n, 2))

    gm_p = model.gamma_params
    xs = np.maximum(x - gm_p["shift"], 1e-9)
    ll_gm = float(np.sum(stats.gamma.logpdf(xs, a=gm_p["shape"], scale=gm_p["scale"])))
    bic_gm = -2.0 * ll_gm + 3.0 * np.log(max(n, 2))

    ll_gmm = float(np.sum(model._gmm_logpdf(y, model.gmm_params))) + jacobian
    bic_gmm = -2.0 * ll_gmm + 5.0 * np.log(max(n, 2))

    bic_vals = np.array([bic_ln, bic_gm, bic_gmm], dtype=np.float64)
    log_w = -0.5 * (bic_vals - np.min(bic_vals))
    expected_w = np.exp(log_w - special.logsumexp(log_w))

    assert np.isclose(model.weights["lognorm"], expected_w[0], rtol=1e-9, atol=1e-12)
    assert np.isclose(model.weights["gamma"], expected_w[1], rtol=1e-9, atol=1e-12)
    assert np.isclose(model.weights["gmm"], expected_w[2], rtol=1e-9, atol=1e-12)
    assert np.isclose(sum(model.weights.values()), 1.0, atol=1e-12)


def test_compute_test_errors_last_step_only_alignment(tmp_path: Path) -> None:
    """last_step_only=True should compute MSE on the final window step for both test and val."""
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "model"
    data_dir.mkdir()
    model_dir.mkdir()

    torch.manual_seed(42)
    seq_len, num_dim = 5, 3
    x_val = torch.randn(6, seq_len, num_dim)
    x_val_cat = torch.zeros((6, seq_len, 0), dtype=torch.int64)
    x_test = torch.randn(4, seq_len, num_dim)
    # Spike only the final timestep of window 0 so last-step MSE differs from full-window MSE
    x_test[0, -1, :] += 10.0
    x_test_cat = torch.zeros((4, seq_len, 0), dtype=torch.int64)
    y_test = torch.tensor([1, 0, 0, 0], dtype=torch.float32)

    meta = {"num_cols": ["f0", "f1", "f2"], "cat_dims": []}
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    torch.save({"X_num": x_val, "X_cat": x_val_cat, "y": torch.zeros(6)}, data_dir / "val.pt")
    torch.save({"X_num": x_test, "X_cat": x_test_cat, "y": y_test}, data_dir / "test.pt")

    model = LSTMAutoencoder(num_dim=num_dim, cat_dims=[], hidden_dim=8, num_layers=1, dropout=0.0)
    torch.save(model.state_dict(), model_dir / "best_model.pt")
    mcfg = {
        "hidden_dim": 8,
        "num_layers": 1,
        "dropout": 0.0,
        "num_dim": num_dim,
        "num_cols": ["f0", "f1", "f2"],
        "cat_dims": [],
    }
    (model_dir / "model_config.json").write_text(json.dumps(mcfg), encoding="utf-8")
    np.save(model_dir / "val_errors.npy", np.full(6, 999.0, dtype=np.float64))

    model.eval()
    with torch.no_grad():
        recon_test = model(x_test, x_test_cat)
        recon_val = model(x_val, x_val_cat)
        expected_test_last = torch.mean((recon_test[:, -1, :] - x_test[:, -1, :]) ** 2, dim=1).numpy()
        expected_val_last = torch.mean((recon_val[:, -1, :] - x_val[:, -1, :]) ** 2, dim=1).numpy()
        expected_test_full = torch.mean((recon_test - x_test) ** 2, dim=[1, 2]).numpy()

    b_last = compute_test_errors(str(data_dir), str(model_dir), scoring_mode="mse", last_step_only=True)
    assert b_last["last_step_only"] is True
    assert np.allclose(b_last["test_errors"], expected_test_last, atol=1e-6)
    assert np.allclose(b_last["val_errors"], expected_val_last, atol=1e-6)
    assert b_last["test_errors"][0] > expected_test_full[0]

    b_full = compute_test_errors(str(data_dir), str(model_dir), scoring_mode="mse", last_step_only=False)
    assert b_full["last_step_only"] is False
    assert np.allclose(b_full["test_errors"], expected_test_full, atol=1e-6)
    assert np.allclose(b_full["val_errors"], np.full(6, 999.0), atol=1e-6)


def test_adapted_short_history_splits_train_and_val_disjointly(tmp_path: Path) -> None:
    """When adapted fallback triggers with >=2 train rows, val_df must not duplicate train_df."""
    n = 6
    start = datetime(2025, 1, 1, 9, 0, 0)
    # Use unique strictly increasing amounts so we can verify disjointness in scaled tensors
    df = pl.DataFrame(
        {
            "ts": [start + timedelta(minutes=10 * i) for i in range(n)],
            "user": ["u1"] * n,
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0, 900.0],
            "is_anom": [0, 0, 0, 0, 0, 1],
        }
    )
    pq_path = tmp_path / "short.parquet"
    df.write_parquet(pq_path)

    profile = DatasetProfile(
        profile_id="test-adapted-disjoint",
        name="Test Adapted Disjoint",
        timestamp_col="ts",
        entity_col="user",
        label_col="is_anom",
        split_policy="pre_anomaly_anchor",
        columns=(
            ColumnSpec(name="ts", dtype="timestamp"),
            ColumnSpec(name="user", dtype="entity"),
            ColumnSpec(name="amount", dtype="numeric", role="amount"),
            ColumnSpec(name="is_anom", dtype="label"),
        ),
    )

    out_dir = tmp_path / "processed"
    meta = run_preprocessing(
        str(pq_path),
        profile,
        str(out_dir),
        seq_len=10,
        test_buffer=10,
    )
    assert meta["splits"]["adapted"] is True
    assert meta["window_counts"]["train"] >= 1
    assert meta["window_counts"]["val"] >= 1

    train_t = torch.load(out_dir / "train.pt", weights_only=True)
    val_t = torch.load(out_dir / "val.pt", weights_only=True)
    # With seq_len=10 and allow_pad=True, each split produces 1 window whose last step is the split's last row
    train_last = train_t["X_num"][-1, -1, :].numpy()
    val_last = val_t["X_num"][-1, -1, :].numpy()
    assert not np.allclose(train_last, val_last), "val_df must be disjoint from train_df in adapted fallback"


def test_run_scenario_eval_includes_isolation_forest_baseline() -> None:
    """run_scenario_eval should report a leakage-free IsolationForest baseline alongside LSTM AE."""
    result = run_scenario_eval(
        scenarios=["impossible_travel"],
        num_events=80,
        seq_len=5,
        test_buffer=10,
        epochs=2,
        hidden_dim=8,
        sigma=3.0,
        seed=42,
    )
    assert len(result["scenarios"]) == 1
    row = result["scenarios"][0]
    assert "isolation_forest" in row
    if_res = row["isolation_forest"]
    assert if_res is not None
    for key in ("detected", "rank", "roc_auc", "pr_auc", "far_pct", "flagged_count"):
        assert key in if_res

    md = format_markdown_report({"profile_id": result["profile_id"], "scenarios": result})
    assert "IF Rank" in md
    assert "IF ROC-AUC" in md


def test_find_optimal_sigma_warns_on_test_far_constrained() -> None:
    """test_far_constrained must emit a UserWarning; validation_quantile must stay quiet."""
    val_errors = np.linspace(0.01, 0.1, 40)
    test_errors = np.concatenate([val_errors[:20], np.array([0.8, 0.9])])
    y_test = np.array([0] * 20 + [1, 1], dtype=np.int8)

    with warnings.catch_warnings(record=True) as caught_val:
        warnings.simplefilter("always")
        find_optimal_sigma(val_errors, test_errors, y_test, method="validation_quantile")
    assert not [w for w in caught_val if issubclass(w.category, UserWarning)]

    with pytest.warns(UserWarning, match="leakage"):
        find_optimal_sigma(val_errors, test_errors, y_test, method="test_far_constrained")
