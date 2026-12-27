"""Fast, deterministic CI tests for the multi-user ECS soak benchmark engine and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cli.main import main as cli_main
from core.siem.soak import run_soak_benchmark

ROOT = Path(__file__).resolve().parents[1]


def test_soak_benchmark_lru_eviction_reload_and_restart_parity() -> None:
    res = run_soak_benchmark(
        num_users=120,
        total_events=600,
        max_active_users=30,
        distribution="zipf",
        hidden_dim=8,
        num_layers=1,
        seq_len=4,
        warmup_events=8,
        duplicate_rate=0.05,
        out_of_order_rate=0.05,
        feedback_interval=100,
        checkpoint_interval=300,
        parity_sample_size=24,
        seed=42,
    )

    assert res["profile_id"] == "ecs_auth"
    assert res["throughput_and_latency"]["overall"]["events_measured"] == 600
    assert res["sqlite_io"]["evictions_lru"] > 0
    assert res["sqlite_io"]["save_count"] > 0
    assert res["sqlite_io"]["load_count"] > 0
    assert res["sqlite_io"]["load_hits"] > 0
    assert res["sqlite_io"]["persisted_users"] == res["workload_counters"]["unique_users_seen"]
    assert len(res["sqlite_io"]["flush_all_runs"]) >= 2

    wc = res["workload_counters"]
    assert wc["duplicates_injected"] > 0
    assert wc["duplicates_detected"] == wc["duplicates_injected"]
    assert wc["out_of_order_injected"] > 0
    assert 0 < wc["out_of_order_detected"] <= wc["out_of_order_injected"]
    assert wc["feedback_succeeded"] > 0

    rp = res["restart_parity"]
    assert rp["passed"] is True, rp["failures"]
    assert rp["sampled_resident"] > 0
    assert rp["sampled_evicted"] > 0

    assert res["memory"]["peak_rss_mb"] > 0
    # Short 600-event CI run is still graduating active users from WARMUP -> MONITORING;
    # ensure growth stays well within expected LSTM+Adam allocation (< 10 MiB / 1k events).
    assert res["memory"]["post_saturation_slope_mb_per_1k_events"] < 10.0


def test_soak_benchmark_uniform_full_residency() -> None:
    res = run_soak_benchmark(
        num_users=40,
        events_per_user=4,
        max_active_users=40,
        distribution="uniform",
        hidden_dim=8,
        num_layers=1,
        seq_len=4,
        warmup_events=6,
        duplicate_rate=0.0,
        out_of_order_rate=0.0,
        feedback_interval=0,
        parity_sample_size=16,
        track_tracemalloc=False,
        seed=7,
    )

    assert res["throughput_and_latency"]["overall"]["events_measured"] == 160
    assert res["sqlite_io"]["evictions_lru"] == 0
    assert res["workload_counters"]["unique_users_seen"] == 40
    assert res["restart_parity"]["passed"] is True


def test_cli_benchmark_soak_smoke(tmp_path: Path, capsys) -> None:
    json_out = tmp_path / "soak.json"
    md_out = tmp_path / "soak.md"

    cli_main(
        [
            "benchmark",
            "soak",
            "--num-users",
            "60",
            "--total-events",
            "240",
            "--max-active-users",
            "20",
            "--hidden-dim",
            "8",
            "--num-layers",
            "1",
            "--seq-len",
            "4",
            "--warmup-events",
            "6",
            "--feedback-interval",
            "80",
            "--parity-sample-size",
            "12",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
            "--json",
        ]
    )
    stdout = capsys.readouterr().out
    payload = json.loads(stdout)
    assert payload["profile_id"] == "ecs_auth"
    assert payload["soak"]["restart_parity"]["passed"] is True

    assert json_out.is_file()
    assert json.loads(json_out.read_text("utf-8"))["soak"]["restart_parity"]["passed"] is True

    md_text = md_out.read_text("utf-8")
    assert "## Multi-User Soak Benchmark" in md_text
    assert "### Restart Parity: `PASS`" in md_text


def test_soak_import_hygiene_no_research_extras() -> None:
    code = (
        "import sys; "
        "import core.siem, core.siem.soak; "
        "bad = [m for m in ('polars', 'streamlit', 'kagglehub', 'matplotlib') if m in sys.modules]; "
        "assert not bad, f'Leaked optional imports: {bad}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_sqlite_state_store_save_many_and_flush_all_chunking(tmp_path: Path) -> None:
    from core.siem import DetectorManager, SQLiteStateStore

    store = SQLiteStateStore(tmp_path / "batch.db")
    written = store.save_many([("u1", b"abc"), ("u2", b"def"), ("u1", b"xyz")])
    assert written == 3
    assert store.load("u1") == b"xyz"
    assert store.load("u2") == b"def"
    assert store.save_many([]) == 0
    assert store.list_users() == ["u1", "u2"]

    mgr = DetectorManager(
        max_active_users=10,
        detector_kwargs={"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
        state_store=store,
    )
    from datetime import datetime, timedelta
    from core.siem.schema import EventRecord

    base = datetime(2025, 1, 1)
    for i in range(5):
        ev = EventRecord.from_ecs_dict(
            {
                "@timestamp": (base + timedelta(minutes=i)).isoformat() + "Z",
                "user": {"name": f"batch_u_{i}"},
                "source": {"ip": "10.0.0.1", "geo": {"country_iso_code": "US", "region_name": "CA", "city_name": "SJ"}, "as": {"number": "7922"}},
                "user_agent": {"original": "Chrome", "name": "Chrome", "os": {"full": "Win10"}, "device": {"name": "desktop"}},
                "event": {"id": f"b-{i}", "outcome": "success"},
            }
        )
        mgr.score_event(ev)
    assert mgr.flush_all(batch_size=2) == 5
    store.close()
