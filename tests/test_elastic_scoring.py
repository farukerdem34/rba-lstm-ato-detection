"""Unit and regression tests for Elastic-inspired probabilistic scoring."""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from core.evaluate import evaluate_predictions
from core.scoring import (
    FeatureEqualizer,
    OneOfNScoreModel,
    ScoreNormalizer,
    piecewise_raw_score,
)
from core.train import train_model


def test_one_of_n_score_model_distributions_and_small_n() -> None:
    rng = np.random.default_rng(42)

    # Right-skewed Gamma
    val_gamma = rng.gamma(shape=2.0, scale=0.05, size=200)
    m_gamma = OneOfNScoreModel().fit(val_gamma)
    assert m_gamma.fitted
    assert "gmm" in m_gamma.weights
    assert m_gamma.pvalues(float(np.median(val_gamma))) > m_gamma.pvalues(float(np.max(val_gamma) * 5.0))

    # Log-Normal
    val_ln = rng.lognormal(mean=-3.0, sigma=0.5, size=200)
    m_ln = OneOfNScoreModel().fit(val_ln)
    thr = m_ln.threshold_for_alpha(0.01)
    assert abs(m_ln.pvalues(thr) - 0.01) < 1e-3

    # Bimodal GMM
    val_bimodal = np.concatenate([
        rng.lognormal(mean=-4.0, sigma=0.2, size=100),
        rng.lognormal(mean=-1.5, sigma=0.2, size=100),
    ])
    m_bi = OneOfNScoreModel().fit(val_bimodal)
    assert m_bi.weights.get("gmm", 0.0) > 0.0

    # Small n_val=15: GMM must be gated out
    val_small = rng.lognormal(mean=-3.0, sigma=0.3, size=15)
    m_small = OneOfNScoreModel().fit(val_small)
    assert "gmm" not in m_small.weights
    restored = OneOfNScoreModel.from_dict(m_small.to_dict())
    assert np.isclose(restored.pvalues(0.5), m_small.pvalues(0.5))


def test_score_normalizer_non_saturation_and_cold_start() -> None:
    rng = np.random.default_rng(7)
    val = rng.gamma(shape=2.0, scale=0.02, size=150)
    model = OneOfNScoreModel().fit(val)
    norm = ScoreNormalizer().fit(val)

    v_max = float(np.max(val))
    s_2x = v_max * 2.0
    s_50x = v_max * 50.0
    n_2x = norm.normalize_one(s_2x, log_p=float(model.log_pvalues(s_2x)))
    n_50x = norm.normalize_one(s_50x, log_p=float(model.log_pvalues(s_50x)))
    assert 0.0 < n_2x < n_50x <= 100.0
    assert (n_50x - n_2x) > 5.0

    # Cold-start ceiling: n_val=5 capped below n_val=150
    norm_cold = ScoreNormalizer().fit(val[:5])
    n_cold = norm_cold.normalize_one(s_50x)
    n_warm = norm.normalize_one(s_50x)
    assert n_cold < n_warm

    # Online update & serialization
    norm.update(s_2x)
    restored = ScoreNormalizer.from_dict(norm.to_dict())
    assert restored.n_seen == norm.n_seen
    assert np.isclose(restored.hist_max, norm.hist_max)


def test_feature_equalizer() -> None:
    rng = np.random.default_rng(123)
    val_sq = rng.gamma(shape=1.5, scale=0.01, size=(100, 4))
    eq = FeatureEqualizer().fit(val_sq)

    test_sq = np.array([[0.01, 0.01, 0.01, 5.0]])
    z, inf_pct = eq.equalize(test_sq)
    assert z.shape == (1, 4)
    assert inf_pct.shape == (1, 4)
    assert np.argmax(inf_pct[0]) == 3
    assert np.isclose(np.sum(inf_pct[0]), 100.0)

    restored = FeatureEqualizer.from_dict(eq.to_dict())
    z2, _ = restored.equalize(test_sq)
    assert np.allclose(z, z2)


def test_piecewise_raw_score_regions() -> None:
    assert piecewise_raw_score(np.log(0.10)) == 0.0
    s_mid = piecewise_raw_score(np.log(1e-3))
    assert 0.0 < s_mid <= 1.0
    s_high = piecewise_raw_score(np.log(1e-20))
    assert 1.0 < s_high <= 50.0
    s_ext = piecewise_raw_score(np.log(1e-80))
    assert 50.0 < s_ext <= 100.0


def test_train_and_evaluate_regression(tmp_path) -> None:
    data_dir = tmp_path / "processed"
    model_dir = tmp_path / "model"
    data_dir.mkdir()

    rng = np.random.default_rng(42)
    seq_len, n_num, n_cat = 5, 3, 1
    n_train, n_val = 40, 25

    torch.save(
        {
            "X_num": torch.tensor(rng.normal(size=(n_train, seq_len, n_num)), dtype=torch.float32),
            "X_cat": torch.zeros((n_train, seq_len, n_cat), dtype=torch.long),
        },
        data_dir / "train.pt",
    )
    torch.save(
        {
            "X_num": torch.tensor(rng.normal(size=(n_val, seq_len, n_num)), dtype=torch.float32),
            "X_cat": torch.zeros((n_val, seq_len, n_cat), dtype=torch.long),
        },
        data_dir / "val.pt",
    )
    torch.save(
        {
            "X_num": torch.tensor(rng.normal(size=(10, seq_len, n_num)), dtype=torch.float32),
            "X_cat": torch.zeros((10, seq_len, n_cat), dtype=torch.long),
            "y": torch.zeros(10, dtype=torch.float32),
        },
        data_dir / "test.pt",
    )
    meta = {
        "seq_len": seq_len,
        "num_cols": ["f0", "f1", "f2"],
        "cat_dims": [4],
    }
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    cfg = train_model(
        str(data_dir),
        str(model_dir),
        epochs=3,
        batch_size=16,
        hidden_dim=8,
        num_layers=1,
        patience=2,
        seed=42,
        device_arg="cpu",
    )
    assert "one_of_n_model" in cfg
    assert "score_normalizer" in cfg

    vdir = os.path.join(str(model_dir), "versions", cfg["version_id"])
    stats_npz = np.load(os.path.join(vdir, "val_error_stats.npz"))
    assert "val_feat_log_mean" in stats_npz
    assert "val_feat_log_std" in stats_npz

    val_errors = np.load(os.path.join(vdir, "val_errors.npy"))
    test_errors = np.concatenate([val_errors[:10], np.array([float(np.max(val_errors) * 20.0)])])
    y_test = np.array([0] * 10 + [1])

    metrics = evaluate_predictions(test_errors, val_errors, y_test, sigma=3.0, alpha=0.05)
    assert "p_values" in metrics
    assert "normalized_scores" in metrics
    assert len(metrics["p_values"]) == len(test_errors)
    assert np.all((metrics["normalized_scores"] >= 0.0) & (metrics["normalized_scores"] <= 100.0))
    assert metrics["normalized_scores"][-1] > metrics["normalized_scores"][0]

    from core.evaluate import compute_test_errors

    bundle = compute_test_errors(str(data_dir), str(model_dir), scoring_mode="mse")
    assert bundle["val_feat_log_mean"] is not None
    assert bundle["val_feat_log_std"] is not None
    assert bundle["val_feat_log_mean"].shape == (n_num,)


def test_scoring_edge_cases_and_empty_val_guard() -> None:
    import pytest

    from core.decision import decide_batch
    from core.evaluate import evaluate_predictions
    from core.scoring import OneOfNScoreModel, ScoreNormalizer

    m = OneOfNScoreModel().fit(np.array([1.0, 2.0, 3.0, 4.0]))
    assert np.isfinite(m.threshold_for_alpha(1e-12))

    m_const = OneOfNScoreModel().fit(np.array([1e-8] * 30))
    assert np.isfinite(m_const.threshold_for_alpha(0.9))

    norm = ScoreNormalizer().fit(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    out = norm.normalize(np.array([0.2]), log_p=np.array([np.nan]))
    assert np.all(np.isfinite(out))

    with pytest.raises(ValueError, match="val_errors must be non-empty"):
        evaluate_predictions(np.array([0.1, 0.2]), np.array([]), np.array([0, 1]))
    with pytest.raises(ValueError, match="val_errors must be non-empty"):
        decide_batch(np.array([0.1, 0.2]), np.array([]))


def test_one_of_n_bic_weights_scale_invariance() -> None:
    """BIC mixture weights must remain consistent across 0.01x and 100x rescalings."""
    rng = np.random.default_rng(42)
    base = rng.lognormal(mean=0.0, sigma=0.5, size=150)
    m_small = OneOfNScoreModel().fit(base * 0.01)
    m_large = OneOfNScoreModel().fit(base * 100.0)
    assert np.isclose(m_small.weights["lognorm"], m_large.weights["lognorm"], atol=1e-2)
    assert np.isclose(m_small.weights["gmm"], m_large.weights["gmm"], atol=1e-2)
    assert np.isclose(m_small.weights["gamma"], m_large.weights["gamma"], atol=1e-2)


def test_score_normalizer_preserves_p90_p99_p100_knots_and_n_train_cold_start() -> None:
    """p90/p99/p100 knots must not cliff when hist_max == p90, and n_train lifts cold-start ceiling."""
    val = np.linspace(0.1, 1.0, 100)
    norm = ScoreNormalizer().fit(val)
    p90, p99, p100 = norm.knots_x[3], norm.knots_x[4], norm.knots_x[5]
    q_map = norm._quantile_map(np.array([p90, p99, p100, p100 * 1.5]))
    assert np.isclose(q_map[0], 50.0, atol=1e-6)
    assert np.isclose(q_map[1], 75.0, atol=1e-6)
    assert np.isclose(q_map[2], 90.0, atol=1e-6)
    assert 90.0 < q_map[3] < 100.0

    # Tied top 10% (hist_max == p90): must remain smooth with no jump to 100
    tied = np.array([0.1] * 10 + [0.5] * 20 + [1.0] * 70)
    norm_tied = ScoreNormalizer().fit(tied)
    assert norm_tied.hist_max == norm_tied.knots_x[3]
    out_tied = norm_tied._quantile_map(np.array([1.0, 1.01]))
    assert np.isclose(out_tied[0], 90.0, atol=1e-6)
    assert out_tied[1] - out_tied[0] < 2.0

    # Cold-start ceiling uses n_train + n_val
    norm_val_only = ScoreNormalizer().fit(val[:5])
    norm_with_train = ScoreNormalizer().fit(val[:5], n_train=40)
    assert norm_with_train.n_seen == 45
    assert norm_with_train.normalize_one(2.0) > norm_val_only.normalize_one(2.0)
