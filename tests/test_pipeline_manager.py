"""End-to-end tests for adaptive preprocessing, training, evaluation, rules, and PipelineManager."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import torch

from core.decision import DecisionConfig, decide_window
from core.evaluate import align_test_window_context
from core.pipeline import PipelineManager
from core.schema import CustomRuleSpec, RuleCondition


def _make_transactions_csv(path: Path) -> Path:
    rng = np.random.default_rng(7)
    base = datetime(2025, 2, 1, 9, 0, 0)
    rows = []
    for acct_idx, acct in enumerate(("acct_alpha", "acct_beta")):
        n_rows = 120 if acct_idx == 0 else 40
        for i in range(n_rows):
            is_anom = acct == "acct_alpha" and i == n_rows - 2
            ts = base + timedelta(hours=2 * i)
            rows.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "account_id": acct,
                    "amount": float(9800.0 if is_anom else round(20.0 + rng.normal(0, 3.0), 2)),
                    "currency": "JPY" if is_anom else "USD",
                    "merchant_category": "wire_transfer" if is_anom else ["grocery", "coffee", "fuel"][i % 3],
                    "country": "JP" if is_anom else "US",
                    "is_fraud": 1 if is_anom else 0,
                }
            )
    pl.DataFrame(rows).write_csv(path)
    return path


def _make_numeric_only_jsonl(path: Path) -> Path:
    rng = np.random.default_rng(11)
    base = datetime(2025, 3, 1, 0, 0, 0)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(90):
            spike = i == 85
            rec = {
                "ts": (base + timedelta(minutes=10 * i)).isoformat() + "Z",
                "cpu_pct": float(99.5 if spike else round(25.0 + rng.normal(0, 2.0), 3)),
                "mem_mb": float(4096.0 if spike else round(512.0 + rng.normal(0, 8.0), 3)),
            }
            f.write(json.dumps(rec) + "\n")
    return path


def _make_scattered_anomaly_parquet(path: Path) -> Path:
    rng = np.random.default_rng(19)
    base = datetime(2025, 4, 1, 8, 0, 0)
    anomaly_positions = {3, 25, 55, 110}
    rows = []
    for i in range(120):
        is_anom = i in anomaly_positions
        rows.append(
            {
                "event_time": base + timedelta(minutes=30 * i),
                "user_id": "u_scatter",
                "bytes_out": float(500_000.0 if is_anom else round(1200.0 + rng.normal(0, 80.0), 1)),
                "endpoint": "/admin/export" if is_anom else ["/api/v1/feed", "/api/v1/items"][i % 2],
                "is_anomaly": 1 if is_anom else 0,
            }
        )
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_pipeline_manager_transactions_custom_rules_and_staleness(tmp_path: Path) -> None:
    csv_path = _make_transactions_csv(tmp_path / "transactions.csv")
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))

    profile = mgr.register_dataset(str(csv_path), dataset_id="payments")
    assert profile.entity_col == "account_id"
    assert profile.label_col == "is_fraud"

    # Attach a declarative custom rule post-inference
    custom_rule = CustomRuleSpec(
        rule_id="large_foreign_tx",
        label="Large transaction from unseen country",
        tier="BLOCK",
        conditions=(
            RuleCondition("causal_z_amount", ">=", 2.5),
            RuleCondition("is_new_country", ">=", 0.5),
        ),
        combinator="all",
    )
    profile = replace(profile, rules=(custom_rule,))
    mgr.save_profile(profile)

    entities = mgr.list_entities("payments", min_events=10)
    assert entities.height == 2
    assert "acct_alpha" in entities["entity_id"].to_list()

    res1 = mgr.run_pipeline(
        "payments",
        "acct_alpha",
        autotune_preprocess=True,
        preprocess_kwargs={"seq_len": 6, "test_buffer": 18},
        train_kwargs={"epochs": 3, "hidden_dim": 16, "num_layers": 1, "batch_size": 16, "device_arg": "cpu"},
        eval_kwargs={"sigma": 2.5, "lang": "en"},
    )
    assert res1["executed_stages"] == ["extract", "preprocess", "train", "evaluate"]
    metrics = res1["evaluate"]
    assert metrics["supervised"] is True
    assert metrics["has_labels"] is True
    assert metrics["rank"] is not None
    assert metrics["roc_auc"] is not None
    assert metrics["pr_auc"] is not None
    assert any("large_foreign_tx" in d["triggered_rules"] for d in metrics["decisions"])

    # Verify context alignment works dynamically for custom columns
    ctx = align_test_window_context(res1["preprocess"], metrics["total_windows"])
    assert ctx is not None
    assert len(ctx) == metrics["total_windows"]
    assert "timestamp" in ctx.columns

    # Second run skips fresh stages
    res2 = mgr.run_pipeline(
        "payments",
        "acct_alpha",
        train_kwargs={"epochs": 2, "device_arg": "cpu"},
    )
    assert res2["skipped_stages"] == ["extract", "preprocess", "train"]
    assert res2["executed_stages"] == ["evaluate"]

    # Mutating profile invalidates schema_hash -> triggers automatic re-preprocess and re-train
    updated_prof = replace(profile, feature_packs=("temporal", "numeric", "categorical_novelty"))
    mgr.save_profile(updated_prof)
    st = mgr.stage_status("payments", "acct_alpha")
    assert st["extracted"]["fresh"] is True
    assert st["processed"]["fresh"] is False
    assert st["model"]["fresh"] is False

    res3 = mgr.run_pipeline(
        "payments",
        "acct_alpha",
        preprocess_kwargs={"seq_len": 6, "test_buffer": 18},
        train_kwargs={"epochs": 2, "hidden_dim": 16, "num_layers": 1, "device_arg": "cpu"},
    )
    assert "extract" in res3["skipped_stages"]
    assert "preprocess" in res3["executed_stages"]
    assert "train" in res3["executed_stages"]


def test_pipeline_manager_unlabeled_numeric_only_zero_categoricals(tmp_path: Path) -> None:
    jsonl_path = _make_numeric_only_jsonl(tmp_path / "metrics.jsonl")
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))

    profile = mgr.register_dataset(str(jsonl_path), dataset_id="infra_metrics")
    assert profile.label_col is None
    assert profile.entity_col is None
    assert profile.embedded_columns() == []

    res = mgr.run_pipeline(
        "infra_metrics",
        None,
        preprocess_kwargs={"seq_len": 5, "test_buffer": 15},
        train_kwargs={"epochs": 3, "hidden_dim": 12, "num_layers": 1, "rnn_type": "gru", "device_arg": "cpu"},
    )
    assert res["preprocess"]["cat_dims"] == []
    metrics = res["evaluate"]
    assert metrics["supervised"] is False
    assert metrics["has_labels"] is False
    assert metrics["far"] is None
    assert len(metrics["top_anomalies"]) > 0
    assert len(metrics["explanations"]) == metrics["total_windows"]


def test_pipeline_manager_scattered_anomalies_excludes_train_val_positives(tmp_path: Path) -> None:
    pq_path = _make_scattered_anomaly_parquet(tmp_path / "scattered.parquet")
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    mgr.register_dataset(str(pq_path), dataset_id="api_logs")

    res = mgr.run_pipeline(
        "api_logs",
        "u_scatter",
        preprocess_kwargs={"seq_len": 5, "test_buffer": 20},
        train_kwargs={"epochs": 2, "hidden_dim": 12, "num_layers": 1, "device_arg": "cpu"},
    )
    assert res["preprocess"]["splits"]["strategy"] == "chronological_filter"
    assert res["preprocess"]["splits"]["filter_train_val_anomalies"] is True

    ws = res["workspace"]
    train_pt = torch.load(Path(ws.processed_dir) / "train.pt", weights_only=True)
    val_pt = torch.load(Path(ws.processed_dir) / "val.pt", weights_only=True)
    test_pt = torch.load(Path(ws.processed_dir) / "test.pt", weights_only=True)

    # Zero leakage: Train and Val windows must contain NO positive labels
    assert int((train_pt["y"] == 1).sum().item()) == 0
    assert int((val_pt["y"] == 1).sum().item()) == 0
    # Test window still contains the anomaly at index 110
    assert int((test_pt["y"] == 1).sum().item()) >= 1


def test_capability_gated_rules_skip_absent_features() -> None:
    # Features from a numeric-only dataset should not crash or trigger auth rules
    dec = decide_window(
        score=0.1,
        percentile=0.5,
        val_mean=0.1,
        val_std=0.05,
        features={"cpu_pct": 25.0, "causal_z_cpu_pct": 0.2},
        config=DecisionConfig(),
    )
    assert dec["tier"] == "ALLOW"
    assert dec["triggered_rules"] == []

    # Auth semantic features DO trigger capability-gated built-in rules
    dec_auth = decide_window(
        score=0.1,
        percentile=0.5,
        val_mean=0.1,
        val_std=0.05,
        features={"fast_country_switch": 1.0, "is_new_country": 1.0, "is_new_asn": 1.0},
        config=DecisionConfig(),
    )
    assert dec_auth["tier"] == "ALERT"
    assert dec_auth["escalated"] is True
    assert set(dec_auth["triggered_rules"]) == {"fast_switch_new_asn", "fast_switch_new_country"}


def test_create_windows_rejects_all_anomalous_when_filtering() -> None:
    import pytest

    from core.preprocess import create_windows

    x_num = np.ones((12, 2), dtype=np.float32)
    x_cat = np.zeros((12, 0), dtype=np.int64)
    y = np.array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="No anomaly-free windows"):
        create_windows(x_num, x_cat, y, seq_len=4, exclude_any_positive=True)


def test_mahalanobis_scoring_and_autotune_sigma_and_hyperparams(tmp_path: Path) -> None:
    import pytest

    from core.autotune import find_optimal_sigma, tune_model_hyperparams
    from core.evaluate import compute_test_errors, evaluate_predictions

    csv_path = _make_transactions_csv(tmp_path / "tx_maha.csv")
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    mgr.register_dataset(str(csv_path), dataset_id="tx_maha")
    res = mgr.run_pipeline(
        "tx_maha",
        "acct_alpha",
        preprocess_kwargs={"seq_len": 5, "test_buffer": 18},
        train_kwargs={"epochs": 2, "hidden_dim": 12, "num_layers": 1, "device_arg": "cpu"},
        eval_kwargs={"sigma": 2.5, "scoring_mode": "mahalanobis"},
    )
    ws = res["workspace"]
    maha_bundle = compute_test_errors(ws.processed_dir, ws.model_dir, scoring_mode="mahalanobis")
    assert maha_bundle["scoring_mode"] == "mahalanobis"
    assert maha_bundle["has_mahalanobis_stats"] is True
    assert np.all(np.isfinite(maha_bundle["test_errors"]))
    maha_metrics = evaluate_predictions(
        maha_bundle["test_errors"], maha_bundle["val_errors"], maha_bundle["y_test"], sigma=2.5
    )
    assert maha_metrics["supervised"] is True

    # Auto-sigma works on labeled data and rejects test_far_constrained on unlabeled (-1) data
    sig_val, _ = find_optimal_sigma(
        maha_bundle["val_errors"], maha_bundle["test_errors"], maha_bundle["y_test"], method="validation_quantile"
    )
    sig_test, _ = find_optimal_sigma(
        maha_bundle["val_errors"], maha_bundle["test_errors"], maha_bundle["y_test"], method="test_far_constrained"
    )
    assert 1.0 <= sig_val <= 5.0
    assert 1.0 <= sig_test <= 5.0
    with pytest.raises(ValueError, match="unlabeled"):
        find_optimal_sigma(
            maha_bundle["val_errors"],
            maha_bundle["test_errors"],
            np.full_like(maha_bundle["y_test"], -1),
            method="test_far_constrained",
        )

    # 2-trial Bayesian hyperparameter search completes on CPU
    best_hp, trials = tune_model_hyperparams(
        ws.processed_dir,
        hidden_dims=[8, 12],
        num_layers_options=[1],
        lr_options=[1e-3],
        batch_sizes=[16],
        max_trials=2,
        tune_epochs=2,
        patience=2,
        device_arg="cpu",
    )
    assert len(trials) == 2
    assert best_hp["hidden_dim"] in (8, 12)


def test_pipeline_corrupt_json_recovery_and_eval_version_freshness(tmp_path: Path) -> None:
    from core.registry import rollback_model

    csv_path = _make_transactions_csv(tmp_path / "tx_recover.csv")
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    mgr.register_dataset(str(csv_path), dataset_id="good_ds")

    # Corrupt profile.json for a second dataset must not crash list_datasets
    bad_prof_dir = tmp_path / "artifacts" / "datasets" / "corrupt_ds"
    bad_prof_dir.mkdir(parents=True)
    (bad_prof_dir / "profile.json").write_text("{broken json", encoding="utf-8")
    listed_ids = [d["dataset_id"] for d in mgr.list_datasets()]
    assert listed_ids == ["good_ds"]

    res1 = mgr.run_pipeline(
        "good_ds",
        "acct_alpha",
        preprocess_kwargs={"seq_len": 5, "test_buffer": 18},
        train_kwargs={"epochs": 1, "hidden_dim": 8, "num_layers": 1, "seed": 1, "device_arg": "cpu"},
    )
    ws = res1["workspace"]
    metrics_json = json.loads((Path(ws.eval_dir) / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["model_version_id"] == res1["train"]["version_id"]
    assert metrics_json["data_meta_hash"] == res1["train"]["data_meta_hash"]
    assert mgr.stage_status("good_ds", "acct_alpha")["eval"]["fresh"] is True

    # Retraining a new model version marks eval stale until re-evaluated
    res_retrain = mgr.run_pipeline(
        "good_ds",
        "acct_alpha",
        stages=("train",),
        force=True,
        train_kwargs={"epochs": 1, "hidden_dim": 8, "num_layers": 1, "seed": 2, "device_arg": "cpu"},
    )
    assert res_retrain["train"]["version_id"] != res1["train"]["version_id"]
    st_after_train = mgr.stage_status("good_ds", "acct_alpha")
    assert st_after_train["model"]["fresh"] is True
    assert st_after_train["eval"]["fresh"] is False

    # Re-evaluate against v2 -> fresh again
    mgr.run_pipeline("good_ds", "acct_alpha", stages=("evaluate",))
    assert mgr.stage_status("good_ds", "acct_alpha")["eval"]["fresh"] is True

    # Rolling back to v1 marks eval stale again
    rollback_model(ws.model_dir, version_id=res1["train"]["version_id"], data_dir=ws.processed_dir)
    assert mgr.stage_status("good_ds", "acct_alpha")["eval"]["fresh"] is False

    # Corrupt meta.json and model_config.json mark stages not ready/fresh and allow force recovery
    (Path(ws.processed_dir) / "meta.json").write_text("{bad", encoding="utf-8")
    (Path(ws.model_dir) / "model_config.json").write_text("{bad", encoding="utf-8")
    st_corrupt = mgr.stage_status("good_ds", "acct_alpha")
    assert st_corrupt["processed"] == {"ready": False, "fresh": False}
    assert st_corrupt["model"] == {"ready": False, "fresh": False}
    assert st_corrupt["eval"]["fresh"] is False

    recovered = mgr.run_pipeline(
        "good_ds",
        "acct_alpha",
        stages=("preprocess", "train", "evaluate"),
        force=True,
        preprocess_kwargs={"seq_len": 5, "test_buffer": 18},
        train_kwargs={"epochs": 1, "hidden_dim": 8, "num_layers": 1, "device_arg": "cpu"},
    )
    assert recovered["executed_stages"] == ["preprocess", "train", "evaluate"]
    assert mgr.stage_status("good_ds", "acct_alpha")["eval"]["fresh"] is True


def test_import_entity_dataframe_atomic_no_temp_leftover(tmp_path: Path) -> None:
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    df = pl.DataFrame({"timestamp": [1, 2, 3], "val": [1.0, 2.0, 3.0]})
    ws = mgr.import_entity_dataframe("demo", "entity_1", df)
    assert Path(ws.events_path).is_file()
    leftovers = list(Path(ws.entity_dir).glob(".tmp_*"))
    assert leftovers == []
    assert pl.read_parquet(ws.events_path).height == 3
