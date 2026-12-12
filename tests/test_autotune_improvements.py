"""Tests for upgraded auto preprocess parameter and GP-EI hyperparameter selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from core import autotune
from core.autotune import suggest_preprocess_params, tune_model_hyperparams
from core.preprocess import build_features, compute_split_indices, run_preprocessing
from core.synthetic import generate_synthetic_user


def test_suggest_preprocess_leakage_free_and_budgets(tmp_path: Path) -> None:
    df, pq_a = generate_synthetic_user(
        num_logins=400,
        synthesizer="heuristic",
        output_dir=str(tmp_path / "a"),
        seed=42,
    )
    params_a, _ = suggest_preprocess_params(pq_a)

    # Mutate all rows at/after ATO: suggested params must remain bit-for-bit identical
    ato_rows = df.with_row_index("_row").filter(pl.col("Is Account Takeover") == True)["_row"].to_list()
    ato_idx = int(ato_rows[0])
    mutated = df.with_row_index("_i").with_columns([
        pl.when(pl.col("_i") >= ato_idx).then(pl.lit("ZZ")).otherwise(pl.col("Country")).alias("Country"),
        pl.when(pl.col("_i") >= ato_idx).then(pl.lit(False)).otherwise(pl.col("Login Successful")).alias("Login Successful"),
    ]).drop("_i")
    pq_b = str(tmp_path / "mutated.parquet")
    mutated.write_parquet(pq_b)

    params_b, _ = suggest_preprocess_params(pq_b)
    assert params_a == params_b

    # Healthy validation and normal test window budgets for a 400-login user
    feat_df = build_features(df, fail_window=params_a["fail_window"], fast_switch_sec=params_a["fast_switch_sec"])
    splits = compute_split_indices(
        feat_df,
        seq_len=params_a["seq_len"],
        train_ratio=params_a["train_ratio"],
        test_buffer=params_a["test_buffer"],
    )
    val_windows = (splits["val_end_idx"] - splits["train_end_idx"]) - params_a["seq_len"] + 1
    normal_test_windows = (splits["ato_idx"] - splits["val_end_idx"]) - params_a["seq_len"] + 1
    assert val_windows >= 30
    assert normal_test_windows >= 15


def test_suggest_preprocess_adapts_fail_window_and_fast_switch(tmp_path: Path) -> None:
    base_df, _ = generate_synthetic_user(
        num_logins=240,
        synthesizer="heuristic",
        output_dir=str(tmp_path / "base"),
        seed=11,
    )
    # Clean, single-country user
    clean_df = base_df.with_columns([
        pl.lit(True).alias("Login Successful"),
        pl.lit("US").alias("Country"),
    ])
    clean_pq = str(tmp_path / "clean.parquet")
    clean_df.write_parquet(clean_pq)

    # Noisy-failure user with frequent 3-in-a-row failure streaks + legitimate 2h country switches
    n = len(base_df)
    fail_flags = [False if (i % 12 in (0, 1, 2)) else True for i in range(n)]
    # Alternate countries every 6th login with 7200s spacing via synthetic timestamps
    countries = ["US" if (i // 6) % 2 == 0 else "DE" for i in range(n)]
    timestamps = [
        f"2024-01-{1 + (i * 2) // 24:02d} {(i * 2) % 24:02d}:00:00.000"
        for i in range(n)
    ]
    noisy_travel_df = base_df.with_columns([
        pl.Series("Login Successful", fail_flags),
        pl.Series("Country", countries),
        pl.Series("Login Timestamp", timestamps),
    ])
    noisy_pq = str(tmp_path / "noisy_travel.parquet")
    noisy_travel_df.write_parquet(noisy_pq)

    clean_params, _ = suggest_preprocess_params(clean_pq)
    noisy_params, _ = suggest_preprocess_params(noisy_pq)

    assert noisy_params["fail_window"] > clean_params["fail_window"]
    assert clean_params["fast_switch_sec"] >= 7200
    assert noisy_params["fast_switch_sec"] < 7200


def test_tune_hyperparams_dedup_batch_filter_and_gp_ei(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(
        num_logins=160,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=31,
    )
    proc_dir = str(tmp_path / "proc")
    run_preprocessing(pq_path, output_dir=proc_dir, seq_len=8, test_buffer=16)

    # 1. Inert dropout when num_layers==1 collapses 3 dropout values into 1 candidate
    _, single_trials = tune_model_hyperparams(
        proc_dir,
        hidden_dims=[16],
        num_layers_options=[1],
        dropout_min=0.1,
        dropout_max=0.3,
        lr_options=[1e-3],
        batch_sizes=[16, 9999],  # 9999 > n_train must be filtered out
        max_trials=5,
        tune_epochs=2,
        device_arg="cpu",
    )
    assert len(single_trials) == 1
    assert single_trials[0]["batch_size"] == 16

    # 2. Multi-trial GP-EI search returns sorted tune_score and val_p95
    best, trials = tune_model_hyperparams(
        proc_dir,
        hidden_dims=[16, 32],
        num_layers_options=[1, 2],
        lr_options=[1e-3, 3e-3],
        batch_sizes=[16, 32],
        max_trials=6,
        tune_epochs=2,
        seed=42,
        device_arg="cpu",
    )
    assert len(trials) == 6
    scores = [t["tune_score"] for t in trials]
    assert scores == sorted(scores)
    assert all("val_p95" in t and np.isfinite(t["val_p95"]) for t in trials)
    assert best["hidden_dim"] == trials[0]["hidden_dim"]
    assert best["lr"] == trials[0]["lr"]


def test_tune_hyperparams_nan_resilience_and_device_error_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pq_path = generate_synthetic_user(
        num_logins=140,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=55,
    )
    proc_dir = str(tmp_path / "proc")
    run_preprocessing(pq_path, output_dir=proc_dir, seq_len=8, test_buffer=16)

    real_train = autotune.train_model
    calls = {"n": 0}

    def flaky_train(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Doğrulama kaybı tüm epoch'larda geçersiz (NaN/Inf) oldu; model kaydedilmedi.")
        return real_train(*args, **kwargs)

    monkeypatch.setattr(autotune, "train_model", flaky_train)
    best, trials = tune_model_hyperparams(
        proc_dir,
        hidden_dims=[16, 32],
        num_layers_options=[1],
        lr_options=[1e-3],
        batch_sizes=[16],
        max_trials=2,
        tune_epochs=2,
        device_arg="cpu",
    )
    assert len(trials) == 2
    assert np.isfinite(trials[0]["tune_score"])
    assert np.isinf(trials[1]["tune_score"])
    assert best["hidden_dim"] in (16, 32)

    # Non-NaN RuntimeError (e.g. unavailable device) must still propagate immediately
    def device_err(*args, **kwargs):
        raise RuntimeError("CUDA bu sistemde kullanılamıyor")

    monkeypatch.setattr(autotune, "train_model", device_err)
    with pytest.raises(RuntimeError, match="CUDA"):
        tune_model_hyperparams(
            proc_dir,
            hidden_dims=[16],
            num_layers_options=[1],
            lr_options=[1e-3],
            batch_sizes=[16],
            max_trials=1,
            tune_epochs=1,
            device_arg="cpu",
        )
