"""Tests for SIEM latency benchmark, per-scenario eval breakdown, and drift study."""

from __future__ import annotations

import json
from pathlib import Path

from cli.main import main as cli_main
from core.benchmark import (
    format_benchmarks_markdown,
    run_drift_study,
    run_latency_benchmark,
    run_scenario_eval,
)


def test_latency_benchmark_measures_all_three_regimes() -> None:
    res = run_latency_benchmark(
        num_events=120,
        warmup_events=20,
        seq_len=5,
        hidden_dim=8,
        num_layers=1,
        seed=42,
    )
    assert set(res["regimes"].keys()) == {"scoring_only", "online_learning", "e2e_ecs_jsonl"}
    for stats in res["regimes"].values():
        assert stats["events_measured"] >= 90
        assert stats["throughput_eps"] > 0
        assert 0 < stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"] <= stats["max_ms"]

    # Scoring-only should be faster (higher EPS) than online-learning with backprop
    assert (
        res["regimes"]["scoring_only"]["throughput_eps"]
        >= res["regimes"]["online_learning"]["throughput_eps"]
    )


def test_scenario_eval_covers_batch_and_siem_metrics() -> None:
    res = run_scenario_eval(
        scenarios=("impossible_travel", "bot_takeover"),
        seeds=(42,),
        num_logins=140,
        seq_len=5,
        test_buffer=10,
        epochs=3,
        hidden_dim=8,
        num_layers=1,
        warmup_events=20,
    )
    assert len(res["summary"]) == 2
    assert len(res["runs"]) == 2
    for row in res["summary"]:
        assert 0.0 <= row["batch_detect_rate"] <= 1.0
        assert 0.0 <= row["siem_detect_rate"] <= 1.0
        assert 0.0 <= row["batch_mean_far"] <= 1.0
        assert 0.0 <= row["siem_mean_far"] <= 1.0


def test_drift_study_compares_static_and_adaptive() -> None:
    res = run_drift_study(
        drift_types=("sudden", "gradual"),
        seeds=(42,),
        n_pre=60,
        n_post=60,
        warmup_events=20,
        seq_len=5,
        hidden_dim=8,
        num_layers=1,
        adaptive_window=30,
    )
    assert len(res["summary"]) == 4
    keys = {(r["drift_type"], r["mode"]) for r in res["summary"]}
    assert keys == {
        ("sudden", "static"),
        ("sudden", "adaptive"),
        ("gradual", "static"),
        ("gradual", "adaptive"),
    }
    md = format_benchmarks_markdown({"drift": res})
    assert "Behavioral Drift Study" in md
    assert "`sudden`" in md and "`gradual`" in md


def test_cli_benchmark_latency_writes_json_and_markdown(tmp_path: Path) -> None:
    json_out = tmp_path / "lat.json"
    md_out = tmp_path / "lat.md"
    cli_main([
        "benchmark",
        "latency",
        "--num-events",
        "120",
        "--warmup-events",
        "20",
        "--seq-len",
        "5",
        "--hidden-dim",
        "8",
        "--num-layers",
        "1",
        "--json-out",
        str(json_out),
        "--markdown-out",
        str(md_out),
    ])
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert "latency" in data
    assert "SIEM Streaming Latency" in md_out.read_text(encoding="utf-8")
