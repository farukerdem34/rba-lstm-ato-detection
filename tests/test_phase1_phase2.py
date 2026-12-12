"""Unit and integration tests for Phase 1 & Phase 2 improvements (Suggestions 1–9)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from core.autotune import tune_model_hyperparams
from core.decision import (
    AlertTier,
    DecisionConfig,
    build_feature_rows_from_scaled,
    decide_batch,
    decide_window,
    summarize_decisions,
)
from core.evaluate import (
    compute_empirical_percentiles,
    compute_f_beta,
    compute_test_errors,
    compute_threshold_sweep,
    evaluate_predictions,
)
from core.explain import (
    explain_all_windows,
    explain_window,
    format_explanation_summary,
    load_scaler,
)
from core.model import LSTMAutoencoder
from core.preprocess import _compute_causal_hour_zscore, build_features, run_preprocessing
from core.synthetic import generate_synthetic_user
from core.train import train_model


def test_causal_velocity_and_posture_features_zero_future_leakage(tmp_path: Path) -> None:
    df, pq_path = generate_synthetic_user(num_logins=120, output_dir=str(tmp_path), seed=42)
    feat = build_features(df, fail_window=5, fast_switch_sec=7200)

    expected_cols = [
        "is_weekend",
        "causal_hour_zscore",
        "is_legacy_or_auto_ua",
        "login_count_1h",
        "login_count_24h",
        "failed_count_1h",
        "failed_count_24h",
        "distinct_ip_24h",
        "distinct_country_24h",
        "log_login_count_1h",
        "log_login_count_24h",
        "log_failed_count_1h",
        "log_failed_count_24h",
        "log_distinct_ip_24h",
        "log_distinct_country_24h",
    ]
    for col in expected_cols:
        assert col in feat.columns
        assert feat[col].null_count() == 0

    # First row has zero history
    assert feat["login_count_1h"][0] == 0
    assert feat["login_count_24h"][0] == 0
    assert feat["failed_count_1h"][0] == 0
    assert feat["causal_hour_zscore"][0] == 0.0

    # Mutating rows >= 60 must not alter any causal feature for rows < 60
    df_mut = df.with_columns(
        pl.when(pl.int_range(0, pl.len()) >= 60).then(pl.lit("ZZ")).otherwise(pl.col("Country")).alias("Country"),
        pl.when(pl.int_range(0, pl.len()) >= 60).then(pl.lit("203.0.113.99")).otherwise(pl.col("IP Address")).alias("IP Address"),
        pl.when(pl.int_range(0, pl.len()) >= 60).then(pl.lit(False)).otherwise(pl.col("Login Successful")).alias("Login Successful"),
        pl.when(pl.int_range(0, pl.len()) >= 60).then(pl.lit("curl/8.0.1")).otherwise(pl.col("User Agent String")).alias("User Agent String"),
    )
    feat_mut = build_features(df_mut, fail_window=5, fast_switch_sec=7200)

    for col in expected_cols:
        assert (feat[col][:60] == feat_mut[col][:60]).all(), f"Future leakage detected in {col}"

    # Verify automation UA / legacy OS detection on mutated rows
    assert feat_mut["is_legacy_or_auto_ua"][60] == 1

    # Verify target and attack IP are never included in model features
    meta = run_preprocessing(pq_path, output_dir=str(tmp_path / "proc"), seq_len=10, test_buffer=15)
    assert "Is Account Takeover" not in meta["num_cols"]
    assert "Is Attack IP" not in meta["num_cols"]
    assert "Is Account Takeover" not in meta["cat_cols"]
    assert "Is Attack IP" not in meta["cat_cols"]


def test_circular_hour_zscore_midnight_wrap() -> None:
    # User logs in around 23:00 repeatedly, then at 00:00 (only 1h away) vs 11:00 (12h away)
    hours = np.array([23, 23, 23, 23, 23, 0, 11], dtype=np.float64)
    z = _compute_causal_hour_zscore(hours)
    assert z[0] == 0.0
    assert z[5] < 1.5  # 00:00 is 1 hour from 23:00
    assert z[6] > z[5]  # 11:00 is ~12 hours away


def test_lstm_gru_denoising_and_mahalanobis_pipeline(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(
        num_logins=160,
        scenario="impossible_travel",
        output_dir=str(tmp_path),
        seed=42,
    )
    proc_dir = str(tmp_path / "proc")
    run_preprocessing(pq_path, output_dir=proc_dir, seq_len=10, test_buffer=15)

    with pytest.raises(ValueError):
        LSTMAutoencoder(num_dim=10, cat_dims=[5], rnn_type="transformer")

    for rnn_type in ("lstm", "gru"):
        model_dir = str(tmp_path / f"model_{rnn_type}")
        cfg = train_model(
            data_dir=proc_dir,
            output_dir=model_dir,
            hidden_dim=16,
            num_layers=2,
            epochs=4,
            patience=2,
            rnn_type=rnn_type,
            grad_clip=1.0,
            noise_std=0.05,
            use_lr_scheduler=True,
            device_arg="cpu",
        )
        assert cfg["rnn_type"] == rnn_type
        assert cfg["grad_clip"] == 1.0
        assert cfg["noise_std"] == 0.05
        assert all("lr" in row for row in cfg["history"])
        assert os.path.isfile(os.path.join(model_dir, "val_error_stats.npz"))

        for mode in ("mse", "mahalanobis"):
            bundle = compute_test_errors(proc_dir, model_dir, scoring_mode=mode)
            assert bundle["scoring_mode"] == mode
            assert np.all(np.isfinite(bundle["test_errors"]))
            metrics = evaluate_predictions(bundle["test_errors"], bundle["val_errors"], bundle["y_test"], sigma=3.0)
            assert 0.0 <= metrics["ato_percentile"] <= 1.0
            assert 0.0 <= metrics["f2_score"] <= 1.0
            assert 0.0 <= metrics["f05_score"] <= 1.0

            lin_sweep = compute_threshold_sweep(
                bundle["test_errors"], bundle["val_errors"], bundle["y_test"], sampling="linear", steps=8
            )
            log_sweep = compute_threshold_sweep(
                bundle["test_errors"], bundle["val_errors"], bundle["y_test"], sampling="log", steps=8
            )
            assert len(lin_sweep) == 8
            assert len(log_sweep) == 8


def test_backward_compatibility_without_maha_stats_or_rnn_type(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(num_logins=140, output_dir=str(tmp_path), seed=7)
    proc_dir = str(tmp_path / "proc")
    model_dir = str(tmp_path / "model_legacy")
    run_preprocessing(pq_path, output_dir=proc_dir, seq_len=10, test_buffer=15)
    train_model(proc_dir, model_dir, hidden_dim=16, epochs=2, device_arg="cpu")

    # Simulate legacy model_config.json without rnn_type and without val_error_stats.npz
    os.remove(os.path.join(model_dir, "val_error_stats.npz"))
    cfg_path = os.path.join(model_dir, "model_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.pop("rnn_type", None)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    bundle = compute_test_errors(proc_dir, model_dir, scoring_mode="mse")
    assert bundle["has_mahalanobis_stats"] is False
    assert len(bundle["test_errors"]) > 0

    with pytest.raises(FileNotFoundError):
        compute_test_errors(proc_dir, model_dir, scoring_mode="mahalanobis")


def test_explainability_and_decision_engine(tmp_path: Path) -> None:
    cols = ["fast_country_switch", "is_new_asn", "log_time_delta", "hour_sin"]
    sq_errs = np.array([5.0, 3.0, 1.5, 0.5])
    reasons = explain_window(sq_errs, cols, raw_values_row=np.array([1.0, 1.0, 2.0, 0.0]), top_k=3)
    assert len(reasons) == 3
    assert reasons[0]["feature"] == "fast_country_switch"
    assert reasons[0]["share_pct"] == 50.0
    summary = format_explanation_summary(reasons)
    assert "Kısa sürede ülke değişikliği" in summary

    # Decision engine: sigma mode + max-protective rule escalation
    val = np.linspace(0.1, 0.5, 100)
    val_mean, val_std = float(val.mean()), float(val.std())

    # Rule upgrades ALLOW -> ALERT
    dec_esc = decide_window(
        score=0.2,
        percentile=0.25,
        val_mean=val_mean,
        val_std=val_std,
        features={"fast_country_switch": 1.0, "is_new_asn": 1.0},
        config=DecisionConfig(mode="sigma", enable_rule_escalation=True),
    )
    assert dec_esc["ml_tier"] == "ALLOW"
    assert dec_esc["tier"] == "ALERT"
    assert dec_esc["escalated"] is True
    assert len(dec_esc["triggered_rules"]) >= 1

    # Rule never downgrades BLOCK -> ALERT
    dec_block = decide_window(
        score=val_mean + 6.0 * val_std,
        percentile=1.0,
        val_mean=val_mean,
        val_std=val_std,
        features={"recent_fail_rate_5": 0.8},
        config=DecisionConfig(mode="sigma", enable_rule_escalation=True),
    )
    assert dec_block["tier"] == "BLOCK"
    assert dec_block["escalated"] is False

    # Rule escalation toggleable off
    dec_no_rules = decide_window(
        score=0.2,
        percentile=0.25,
        val_mean=val_mean,
        val_std=val_std,
        features={"fast_country_switch": 1.0, "is_new_asn": 1.0},
        config=DecisionConfig(mode="sigma", enable_rule_escalation=False),
    )
    assert dec_no_rules["tier"] == "ALLOW"
    assert dec_no_rules["escalated"] is False

    # Percentile mode
    dec_pct = decide_window(
        score=0.2,
        percentile=0.996,
        val_mean=val_mean,
        val_std=val_std,
        config=DecisionConfig(mode="percentile"),
    )
    assert dec_pct["tier"] == AlertTier.BLOCK.name

    # Batch summary & F-beta sanity
    batch = decide_batch(np.array([0.2, val_mean + 2.5 * val_std, val_mean + 5.0 * val_std]), val)
    counts = summarize_decisions(batch)
    assert counts["ALLOW"] == 1 and counts["MFA"] == 1 and counts["BLOCK"] == 1

    f2, prec, rec = compute_f_beta(np.array([0, 0, 1]), np.array([0, 1, 1]), beta=2.0)
    assert prec == 0.5 and rec == 1.0 and f2 > 0.8

    pcts = compute_empirical_percentiles(np.array([0.0, 0.3, 1.0]), val)
    assert pcts[0] == 0.0 and 0.4 <= pcts[1] <= 0.6 and pcts[2] == 1.0


def test_autotune_with_rnn_type_and_noise_std(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(num_logins=150, output_dir=str(tmp_path), seed=99)
    proc_dir = str(tmp_path / "proc")
    run_preprocessing(pq_path, output_dir=proc_dir, seq_len=10, test_buffer=15)

    best, trials = tune_model_hyperparams(
        proc_dir,
        hidden_dims=[16],
        num_layers_options=[1],
        lr_options=[1e-3],
        batch_sizes=[16],
        rnn_types=["lstm", "gru"],
        noise_std_options=[0.0, 0.05],
        max_trials=2,
        tune_epochs=2,
        device_arg="cpu",
    )
    assert len(trials) == 2
    assert best["rnn_type"] in ("lstm", "gru")
    assert best["noise_std"] in (0.0, 0.05)

    # End-to-end scaler + explain_all_windows + build_feature_rows_from_scaled
    model_dir = str(tmp_path / "model")
    train_model(proc_dir, model_dir, hidden_dim=16, num_layers=1, epochs=2, rnn_type=best["rnn_type"], device_arg="cpu")
    bundle = compute_test_errors(proc_dir, model_dir, scoring_mode="mahalanobis")
    scaler = load_scaler(proc_dir)
    assert scaler is not None
    exps = explain_all_windows(
        bundle["test_last_sq_errors"],
        bundle["meta"]["num_cols"],
        test_last_inputs=bundle["test_last_inputs"],
        scaler=scaler,
        top_k=3,
    )
    assert len(exps) == len(bundle["test_errors"])
    frows = build_feature_rows_from_scaled(bundle["test_last_inputs"], bundle["meta"]["num_cols"], scaler=scaler)
    assert len(frows) == len(bundle["test_errors"])
