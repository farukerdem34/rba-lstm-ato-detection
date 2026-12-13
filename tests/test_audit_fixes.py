"""Regression tests for audit findings and previously untested core/CLI paths."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from app.utils.artifacts import build_test_window_table
from cli.main import main as cli_main
from core.artifacts import clear_model_artifacts
from core.autotune import find_optimal_sigma, suggest_preprocess_params
from core.decision import (
    DecisionConfig,
    build_feature_rows_from_scaled,
    decide_batch,
)
from core.evaluate import (
    ModelCompatibilityError,
    compute_test_errors,
    compute_threshold_sweep,
    evaluate_predictions,
    save_anomaly_plot,
)
from core.explain import load_scaler
from core.extract import (
    extract_user_sessions,
    list_all_user_ids,
    list_candidate_users,
    select_random_user_id,
)
from core.preprocess import (
    build_features,
    compute_split_indices,
    create_windows,
    run_preprocessing,
)
from core.synthetic import generate_synthetic_user
from core.train import train_model


def test_compute_split_indices_handles_zero_ato_and_rejects_short_history() -> None:
    # No ATO at all: splits chronologically using the tail as Test
    no_ato = pl.DataFrame({"Is Account Takeover": [0] * 80})
    no_ato_splits = compute_split_indices(no_ato, seq_len=10, train_ratio=0.8, test_buffer=20)
    assert no_ato_splits["ato_idx"] is None
    assert no_ato_splits["val_end_idx"] == 60
    assert no_ato_splits["train_end_idx"] == 48
    assert no_ato_splits["total_rows"] == 80
    assert no_ato_splits["adapted"] is False

    # Too few total rows without ATO: strict=True raises, default adaptive mode succeeds
    short_no_ato = pl.DataFrame({"Is Account Takeover": [0] * 25})
    with pytest.raises(ValueError, match="yetersiz"):
        compute_split_indices(short_no_ato, seq_len=10, train_ratio=0.8, test_buffer=15, strict=True)
    adapted_no_ato = compute_split_indices(short_no_ato, seq_len=10, train_ratio=0.8, test_buffer=15)
    assert adapted_no_ato["adapted"] is True
    assert 1 <= adapted_no_ato["train_end_idx"] < adapted_no_ato["val_end_idx"] < 25

    # ATO at index 15: strict=True raises, default adaptive mode keeps ATO out of Train/Val
    short_pre = pl.DataFrame({"Is Account Takeover": [0] * 15 + [1] + [0] * 34})
    with pytest.raises(ValueError, match="yetersiz"):
        compute_split_indices(short_pre, seq_len=10, train_ratio=0.8, test_buffer=30, strict=True)
    adapted_pre = compute_split_indices(short_pre, seq_len=10, train_ratio=0.8, test_buffer=30)
    assert adapted_pre["adapted"] is True
    assert adapted_pre["val_end_idx"] < adapted_pre["ato_idx"]

    # Valid split guarantees val_end_idx <= ato_idx - test_buffer
    valid = pl.DataFrame({"Is Account Takeover": [0] * 80 + [1] + [0] * 20})
    splits = compute_split_indices(valid, seq_len=10, train_ratio=0.8, test_buffer=20)
    assert splits["val_end_idx"] == 60
    assert splits["train_end_idx"] == 48
    assert splits["val_end_idx"] <= splits["ato_idx"] - 20
    assert splits["adapted"] is False


def test_log_time_delta_zero_future_timestamp_leakage(tmp_path: Path) -> None:
    df, _ = generate_synthetic_user(
        num_logins=120,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=42,
    )
    f1 = build_features(df, fail_window=5, fast_switch_sec=7200)
    df_mut = df.with_columns(
        pl.when(pl.int_range(0, pl.len()) >= 60)
        .then(pl.lit("2025-06-01 00:00:00.000"))
        .otherwise(pl.col("Login Timestamp"))
        .alias("Login Timestamp")
    )
    f2 = build_features(df_mut, fail_window=5, fast_switch_sec=7200)
    assert f1["log_time_delta"][0] == 0.0
    assert (f1["log_time_delta"][:60] == f2["log_time_delta"][:60]).all()


def test_create_windows_vectorized_matches_exact_slices() -> None:
    X_num = np.arange(30, dtype=np.float32).reshape(10, 3)
    X_cat = np.arange(20, dtype=np.int64).reshape(10, 2)
    y = np.arange(10, dtype=np.float32)

    t_num, t_cat, t_y = create_windows(X_num, X_cat, y, seq_len=4)
    assert tuple(t_num.shape) == (7, 4, 3)
    assert tuple(t_cat.shape) == (7, 4, 2)
    assert tuple(t_y.shape) == (7,)
    for i in range(7):
        assert np.array_equal(t_num[i].numpy(), X_num[i : i + 4])
        assert np.array_equal(t_cat[i].numpy(), X_cat[i : i + 4])
    assert np.array_equal(t_y.numpy(), y[3:])


def test_scaler_persisted_in_json_without_pickle(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(
        num_logins=120,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=11,
    )
    proc_dir = str(tmp_path / "proc")
    meta = run_preprocessing(pq_path, output_dir=proc_dir, seq_len=8, test_buffer=12)

    assert not os.path.exists(os.path.join(proc_dir, "scaler.pkl"))
    assert len(meta["scaler_mean"]) == len(meta["num_cols"])
    assert len(meta["scaler_scale"]) == len(meta["num_cols"])

    scaler = load_scaler(proc_dir)
    assert scaler is not None
    sample = np.zeros((2, len(meta["num_cols"])), dtype=np.float64)
    restored = scaler.inverse_transform(sample)
    assert np.allclose(restored[0], meta["scaler_mean"])

    # Categorical vocab keys (after <UNK>) must be deterministically sorted
    for col, mapping in meta["vocab"].items():
        non_unk = [k for k in mapping if k != "<UNK>"]
        assert non_unk == sorted(non_unk), f"Unsorted vocab for {col}"


def test_train_model_guards_zero_epochs_and_non_finite_loss(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(
        num_logins=120,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=5,
    )
    proc_dir = str(tmp_path / "proc")
    model_dir = str(tmp_path / "model")
    run_preprocessing(pq_path, output_dir=proc_dir, seq_len=8, test_buffer=12)

    with pytest.raises(ValueError, match="epochs"):
        train_model(proc_dir, model_dir, epochs=0, device_arg="cpu")

    # Inject NaN into validation tensor to verify non-finite loss aborts cleanly
    val_path = os.path.join(proc_dir, "val.pt")
    val_data = torch.load(val_path, weights_only=True)
    val_data["X_num"][0, 0, 0] = float("nan")
    torch.save(val_data, val_path)

    with pytest.raises(RuntimeError, match="NaN/Inf"):
        train_model(proc_dir, model_dir, hidden_dim=8, num_layers=1, epochs=2, device_arg="cpu")
    assert not os.path.exists(os.path.join(model_dir, "val_errors.npy"))


def test_decision_config_sigma_ordering_and_from_sigma() -> None:
    with pytest.raises(ValueError, match="artan sırada"):
        DecisionConfig(sigma_mfa=2.0, sigma_alert=1.5, sigma_block=4.5)

    with pytest.raises(ValueError, match="artan sırada"):
        DecisionConfig(sigma_mfa=2.0, sigma_alert=5.0, sigma_block=4.5)

    for s in (0.5, 1.5, 3.0, 5.0, 6.0):
        cfg = DecisionConfig.from_sigma(s)
        assert cfg.sigma_mfa < cfg.sigma_alert < cfg.sigma_block
        assert cfg.sigma_alert == pytest.approx(s)


def test_build_feature_rows_from_scaled_skips_rules_without_scaler_and_raises_on_mismatch() -> None:
    scaled = np.array([[2.0, 2.0]], dtype=np.float64)
    cols = ["fast_country_switch", "is_new_asn"]

    # Missing scaler returns None so decide_batch skips raw-threshold rules instead of reading Z-scores
    assert build_feature_rows_from_scaled(scaled, cols, scaler=None) is None
    decisions = decide_batch(
        np.array([0.1]),
        np.array([0.1, 0.2, 0.3]),
        feature_rows=None,
        config=DecisionConfig(enable_rule_escalation=True),
    )
    assert decisions[0]["tier"] == "ALLOW"
    assert decisions[0]["escalated"] is False

    # Broken/mismatched scaler surfaces error instead of swallowing it
    class _BadScaler:
        def inverse_transform(self, _arr):
            raise ValueError("feature count mismatch")

    with pytest.raises(ValueError, match="feature count mismatch"):
        build_feature_rows_from_scaled(scaled, cols, scaler=_BadScaler())


def test_evaluate_predictions_multi_ato_and_fast_sweep(tmp_path: Path) -> None:
    val_errors = np.array([0.1, 0.2, 0.15, 0.18, 0.12])
    # Two ATO events: index 2 is missed (0.15), index 5 is caught (5.0)
    test_errors = np.array([0.1, 0.2, 0.15, 0.18, 0.12, 5.0])
    y_test = np.array([0, 0, 1, 0, 0, 1])

    metrics = evaluate_predictions(test_errors, val_errors, y_test, sigma=3.0)
    assert metrics["detected"] is True
    assert metrics["ato_detected_count"] == 1
    assert metrics["ato_idx"] == 5
    assert metrics["rank"] == 1
    assert metrics["ato_indices"] == [2, 5]

    sweep = compute_threshold_sweep(test_errors, val_errors, y_test, sampling="linear", steps=5)
    assert len(sweep) == 5
    assert any(r["detected"] for r in sweep)

    plot_file = save_anomaly_plot(
        test_errors,
        metrics,
        plot_path=str(tmp_path / "multi_ato.png"),
        show=False,
    )
    assert os.path.isfile(plot_file)


def test_extract_user_and_cli_empty_candidate_guard(tmp_path: Path) -> None:
    csv_path = tmp_path / "mini_rba.csv"
    pl.DataFrame({
        "Login Timestamp": ["2024-01-01 10:00:00.000", "2024-01-01 11:00:00.000"],
        "User ID": [101, 101],
        "Is Account Takeover": [0, 1],
        "Is Attack IP": [0, 1],
        "Login Successful": [1, 1],
    }).write_csv(csv_path)

    candidates = list_candidate_users(str(csv_path), min_logins=2, top_k=5)
    assert candidates.height == 1
    assert int(candidates[0, "User ID"]) == 101

    user_df, out_pq = extract_user_sessions(str(csv_path), 101, output_dir=str(tmp_path / "out"))
    assert user_df.height == 2
    assert os.path.isfile(out_pq)

    # CLI extract with too-high min_logins exits cleanly instead of IndexError
    with pytest.raises(SystemExit):
        cli_main(["extract", "--csv-path", str(csv_path), "--min-logins", "999"])


def test_autotune_suggest_preprocess_and_find_optimal_sigma(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(
        num_logins=160,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=7,
    )
    params, summary = suggest_preprocess_params(pq_path)
    assert params["test_buffer"] >= params["seq_len"]
    assert 0.65 <= params["train_ratio"] <= 0.85
    assert "seq_len=" in summary

    val = np.linspace(0.1, 0.3, 50)
    test = np.concatenate([np.linspace(0.1, 0.25, 20), [2.5]])
    y = np.array([0] * 20 + [1])

    s_val, msg_val = find_optimal_sigma(val, test, y, method="validation_quantile")
    s_test, msg_test = find_optimal_sigma(val, test, y, method="test_far_constrained")
    assert 1.0 <= s_val <= 5.0 and "sızıntısız" in msg_val
    assert 1.0 <= s_test <= 5.0 and "Test duyarlılık" in msg_test

    # Margin-centered test_far_constrained places threshold in the center of the optimal FAR plateau
    for test_case, y_case, tfar in [
        (np.concatenate([np.linspace(0.1, 0.35, 30), [0.42]]), np.array([0] * 30 + [1]), 0.05),
        (np.concatenate([np.linspace(0.1, 0.40, 30), [0.22]]), np.array([0] * 30 + [1]), 0.05),
        (np.concatenate([np.linspace(0.1, 0.30, 30), [0.05]]), np.array([0] * 30 + [1]), 0.05),
        (np.linspace(0.1, 0.45, 30), np.zeros(30, dtype=int), 0.05),
    ]:
        vec_sigma, _ = find_optimal_sigma(
            val, test_case, y_case, method="test_far_constrained", sigma_min=0.5, sigma_max=8.0, target_far=tfar
        )
        grid = np.round(np.arange(0.5, 8.0 + 1e-9, 0.1), 2)
        evals = [evaluate_predictions(test_case, val, y_case, sigma=float(s)) for s in grid]
        if np.any(y_case == 1):
            dwf = [m for m in evals if m["detected"] and m["far"] <= tfar]
            da = [m for m in evals if m["detected"]]
            if dwf:
                bf = min(m["far"] for m in dwf)
                plat = [m for m in dwf if m["far"] <= bf + 1e-9]
                ref = plat[len(plat) // 2]
            elif da:
                bf = min(m["far"] for m in da)
                plat = [m for m in da if m["far"] <= bf + 1e-9]
                ref = plat[len(plat) // 2]
            else:
                ref = min(evals, key=lambda m: m["sigma"])
        else:
            wf = [m for m in evals if m["far"] <= tfar]
            if wf:
                bf = min(m["far"] for m in wf)
                plat = [m for m in wf if m["far"] <= bf + 1e-9]
                ref = plat[0]
            else:
                ref = min(evals, key=lambda m: (m["far"], -m["sigma"]))
        assert vec_sigma == round(float(ref["sigma"]), 2)

    # Conformal + IQR validation_quantile clears mild normal drift better than raw 95th percentile
    rng = np.random.default_rng(7)
    val_clean = np.clip(rng.normal(0.50, 0.14, size=60), 0.25, 0.90)
    drifted_norm = np.concatenate([rng.normal(0.55, 0.09, 90), rng.uniform(0.90, 1.08, 20)])
    drifted_test = np.concatenate([drifted_norm, [3.4]])
    drifted_y = np.array([0] * len(drifted_norm) + [1])

    s_cal, _ = find_optimal_sigma(
        val_clean, drifted_test, drifted_y, method="validation_quantile", sigma_min=0.5, sigma_max=15.0, target_far=0.05
    )
    raw_q95_sigma = (float(np.quantile(val_clean, 0.95)) - float(val_clean.mean())) / float(val_clean.std())
    cal_eval = evaluate_predictions(drifted_test, val_clean, drifted_y, sigma=s_cal)
    raw_eval = evaluate_predictions(drifted_test, val_clean, drifted_y, sigma=raw_q95_sigma)
    assert cal_eval["detected"] is True
    assert cal_eval["far"] < raw_eval["far"]


def test_cli_end_to_end_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    proc_dir = tmp_path / "processed"
    model_dir = tmp_path / "model"
    plot_path = tmp_path / "scores.png"

    cli_main([
        "synthetic",
        "--user-id", "777",
        "--num-logins", "140",
        "--synthesizer", "heuristic",
        "--seed", "42",
        "--output-dir", str(data_dir),
    ])
    pq_path = data_dir / "synthetic_user_777.parquet"
    assert pq_path.is_file()

    cli_main([
        "preprocess",
        "--input-parquet", str(pq_path),
        "--output-dir", str(proc_dir),
        "--seq-len", "8",
        "--test-buffer", "12",
    ])
    assert (proc_dir / "meta.json").is_file()
    with open(proc_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert "scaler_mean" in meta

    cli_main([
        "train",
        "--data-dir", str(proc_dir),
        "--output-dir", str(model_dir),
        "--hidden-dim", "16",
        "--num-layers", "1",
        "--epochs", "3",
        "--device", "cpu",
    ])
    assert (model_dir / "best_model.pt").is_file()

    cli_main([
        "evaluate",
        "--data-dir", str(proc_dir),
        "--model-dir", str(model_dir),
        "--sigma", "1.5",
        "--scoring-mode", "mahalanobis",
        "--plot-path", str(plot_path),
        "--no-show",
    ])
    assert plot_path.is_file()


def test_model_compatibility_error_and_stale_artifact_cleanup(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(
        num_logins=120,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=19,
    )
    proc_dir = tmp_path / "proc"
    model_dir = tmp_path / "model"
    meta = run_preprocessing(pq_path, output_dir=str(proc_dir), seq_len=8, test_buffer=12)
    cfg = train_model(
        data_dir=str(proc_dir),
        output_dir=str(model_dir),
        hidden_dim=8,
        num_layers=1,
        epochs=2,
        device_arg="cpu",
    )

    assert cfg["num_dim"] == len(meta["num_cols"])
    assert cfg["num_cols"] == list(meta["num_cols"])
    assert cfg["cat_dims"] == list(meta["cat_dims"])
    assert cfg["seq_len"] == 8

    # 1. Schema mismatch recorded in model_config.json raises ModelCompatibilityError
    meta_path = proc_dir / "meta.json"
    tampered_meta = dict(meta)
    tampered_meta["num_cols"] = list(meta["num_cols"]) + ["extra_feature"]
    meta_path.write_text(json.dumps(tampered_meta), encoding="utf-8")

    with pytest.raises(ModelCompatibilityError, match="yeniden eğitin"):
        compute_test_errors(data_dir=str(proc_dir), model_dir=str(model_dir))

    # 2. Legacy model_config.json without schema keys still raises ModelCompatibilityError on state_dict mismatch
    cfg_path = model_dir / "model_config.json"
    legacy_cfg = {k: v for k, v in cfg.items() if k not in ("num_dim", "num_cols", "cat_dims", "seq_len")}
    cfg_path.write_text(json.dumps(legacy_cfg), encoding="utf-8")

    with pytest.raises(ModelCompatibilityError, match="uyumsuz"):
        compute_test_errors(data_dir=str(proc_dir), model_dir=str(model_dir))

    # 3. clear_model_artifacts removes stale model files cleanly
    assert clear_model_artifacts(str(model_dir)) is True
    assert not (model_dir / "best_model.pt").exists()
    assert not (model_dir / "model_config.json").exists()
    assert not (model_dir / "val_errors.npy").exists()
    assert not (model_dir / "val_error_stats.npz").exists()
    assert clear_model_artifacts(str(model_dir)) is False


def test_list_all_user_ids_and_random_selection_includes_non_candidates(tmp_path: Path) -> None:
    csv_path = tmp_path / "all_users_rba.csv"
    pl.DataFrame({
        "Login Timestamp": [
            "2024-01-01 10:00:00.000",
            "2024-01-01 11:00:00.000",
            "2024-01-01 12:00:00.000",
            "2024-01-01 13:00:00.000",
        ],
        "User ID": [101, 101, 202, -303],
        "Is Account Takeover": [0, 1, 0, 0],
        "Is Attack IP": [0, 1, 0, 0],
        "Login Successful": [1, 1, 1, 0],
    }).write_csv(csv_path)

    # Candidate filter only returns user 101 (min_logins=2 and ato_count > 0)
    candidates = list_candidate_users(str(csv_path), min_logins=2, top_k=None)
    assert candidates["User ID"].to_list() == [101]

    # list_all_user_ids includes every unique user regardless of login count or ATO
    all_ids = set(list_all_user_ids(str(csv_path)).to_list())
    assert all_ids == {101, 202, -303}

    # select_random_user_id is reproducible with seed and can sample non-candidate users
    assert select_random_user_id(str(csv_path), seed=42) == select_random_user_id(str(csv_path), seed=42)
    sampled = {select_random_user_id(str(csv_path), seed=s) for s in range(30)}
    assert sampled == all_ids

    # Empty CSV raises a clear ValueError
    empty_csv = tmp_path / "empty.csv"
    pl.DataFrame(schema={"User ID": pl.Int64}).write_csv(empty_csv)
    with pytest.raises(ValueError, match="User ID"):
        select_random_user_id(str(empty_csv))


def test_zero_ato_user_end_to_end_pipeline(tmp_path: Path) -> None:
    df, pq_path = generate_synthetic_user(
        num_logins=160,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=19,
    )
    zero_ato_pq = tmp_path / "user_no_ato.parquet"
    df.with_columns(pl.lit(False).alias("Is Account Takeover")).write_parquet(zero_ato_pq)

    params, summary = suggest_preprocess_params(str(zero_ato_pq))
    assert "ATO içermeyen" in summary
    assert params["test_buffer"] >= params["seq_len"]

    proc_dir = tmp_path / "proc"
    model_dir = tmp_path / "model"
    meta = run_preprocessing(
        str(zero_ato_pq),
        output_dir=str(proc_dir),
        seq_len=params["seq_len"],
        train_ratio=params["train_ratio"],
        test_buffer=params["test_buffer"],
        fail_window=params["fail_window"],
        fast_switch_sec=params["fast_switch_sec"],
    )
    assert meta["splits"]["ato_idx"] is None
    assert meta["window_counts"]["test"] > 0

    train_model(
        data_dir=str(proc_dir),
        output_dir=str(model_dir),
        hidden_dim=8,
        num_layers=1,
        epochs=2,
        device_arg="cpu",
    )
    bundle = compute_test_errors(data_dir=str(proc_dir), model_dir=str(model_dir))
    metrics = evaluate_predictions(bundle["test_errors"], bundle["val_errors"], bundle["y_test"], sigma=3.0)
    assert metrics["ato_idx"] is None
    assert metrics["detected"] is False
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert 0.0 <= metrics["far"] <= 1.0

    sigma_q, _ = find_optimal_sigma(
        bundle["val_errors"],
        bundle["test_errors"],
        bundle["y_test"],
        method="validation_quantile",
    )
    sigma_t, note_t = find_optimal_sigma(
        bundle["val_errors"],
        bundle["test_errors"],
        bundle["y_test"],
        method="test_far_constrained",
    )
    assert 1.0 <= sigma_q <= 5.0
    assert 1.0 <= sigma_t <= 5.0
    assert "ATO etiketi yok" in note_t


@pytest.mark.parametrize("n_rows", [1, 2])
def test_ultra_short_user_one_and_two_logins_end_to_end(tmp_path: Path, n_rows: int) -> None:
    df, _ = generate_synthetic_user(
        num_logins=120,
        synthesizer="heuristic",
        output_dir=str(tmp_path),
        seed=23,
    )
    short_pq = tmp_path / f"user_short_{n_rows}.parquet"
    df.head(n_rows).with_columns(pl.lit(False).alias("Is Account Takeover")).write_parquet(short_pq)

    params, summary = suggest_preprocess_params(str(short_pq))
    assert "uyarlamalı" in summary
    assert params["test_buffer"] >= params["seq_len"]

    proc_dir = tmp_path / f"proc_{n_rows}"
    model_dir = tmp_path / f"model_{n_rows}"
    meta = run_preprocessing(
        str(short_pq),
        output_dir=str(proc_dir),
        seq_len=10,
        train_ratio=0.8,
        test_buffer=30,
    )
    assert meta["splits"]["adapted"] is True
    assert meta["window_counts"]["train"] >= 1
    assert meta["window_counts"]["val"] >= 1
    assert meta["window_counts"]["test"] >= 1

    train_model(
        data_dir=str(proc_dir),
        output_dir=str(model_dir),
        hidden_dim=8,
        num_layers=1,
        epochs=2,
        device_arg="cpu",
    )

    for scoring_mode in ("mse", "mahalanobis"):
        bundle = compute_test_errors(
            data_dir=str(proc_dir),
            model_dir=str(model_dir),
            scoring_mode=scoring_mode,
        )
        window_df, metrics = build_test_window_table(
            bundle,
            sigma=3.0,
            processed_dir=str(proc_dir),
        )
        assert len(window_df) == meta["window_counts"]["test"]
        assert "Country" in window_df.columns
        assert np.all(np.isfinite(bundle["test_errors"]))
        assert metrics["ato_idx"] is None
