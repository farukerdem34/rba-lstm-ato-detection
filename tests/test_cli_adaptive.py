"""End-to-end CLI tests for profile, pipeline, synthetic, simulate, and benchmark subcommands."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from cli.main import main as cli_main


def _write_sample_csv(path: Path) -> Path:
    rng = np.random.default_rng(123)
    base = datetime(2025, 1, 1, 9, 0, 0)
    rows = []
    for i in range(95):
        is_anom = i == 93
        rows.append(
            {
                "timestamp": (base + timedelta(minutes=30 * i)).strftime("%Y-%m-%d %H:%M:%S"),
                "account_id": "acct_cli",
                "amount": float(8500.0 if is_anom else round(30.0 + rng.normal(0, 4.0), 2)),
                "country": "JP" if is_anom else "US",
                "channel": "web" if is_anom else "pos",
                "is_fraud": 1 if is_anom else 0,
            }
        )
    pl.DataFrame(rows).write_csv(path)
    return path


def test_cli_profile_and_pipeline_end_to_end(tmp_path: Path, capsys) -> None:
    csv_path = _write_sample_csv(tmp_path / "tx.csv")
    root = tmp_path / "artifacts"
    profile_out = tmp_path / "tx_profile.json"

    cli_main(["profile", "presets"])
    out = capsys.readouterr().out
    assert "rba_dataset" in out
    assert "transactions" in out

    cli_main(
        [
            "profile",
            "inspect",
            "--source",
            str(csv_path),
            "--dataset-id",
            "tx_cli",
            "--save",
            str(profile_out),
            "--register",
            "--artifacts-root",
            str(root),
        ]
    )
    assert profile_out.is_file()
    capsys.readouterr()

    cli_main(["pipeline", "datasets", "--artifacts-root", str(root)])
    ds_list = json.loads(capsys.readouterr().out)
    assert ds_list[0]["dataset_id"] == "tx_cli"

    cli_main(
        [
            "pipeline",
            "run",
            "--dataset-id",
            "tx_cli",
            "--entity-id",
            "acct_cli",
            "--seq-len",
            "5",
            "--test-buffer",
            "15",
            "--epochs",
            "2",
            "--hidden-dim",
            "12",
            "--artifacts-root",
            str(root),
        ]
    )
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["executed_stages"] == ["extract", "preprocess", "train", "evaluate"]
    assert run_out["evaluation"]["supervised"] is True

    cli_main(
        [
            "pipeline",
            "status",
            "--dataset-id",
            "tx_cli",
            "--entity-id",
            "acct_cli",
            "--artifacts-root",
            str(root),
        ]
    )
    st = json.loads(capsys.readouterr().out)
    assert st["processed"]["fresh"] is True
    assert st["model"]["fresh"] is True


def test_cli_synthetic_and_simulate_on_transactions_preset(tmp_path: Path, capsys) -> None:
    synth_dir = tmp_path / "synth"
    cli_main(
        [
            "synthetic",
            "--profile",
            "transactions",
            "--entity-id",
            "acct_s1",
            "--num-events",
            "70",
            "--scenario",
            "numeric_spike",
            "--synthesizer",
            "heuristic",
            "--output-dir",
            str(synth_dir),
        ]
    )
    capsys.readouterr()
    pq_files = list(synth_dir.glob("*.parquet"))
    assert len(pq_files) == 1

    jsonl_out = tmp_path / "alerts.jsonl"
    cli_main(
        [
            "simulate",
            "--parquet",
            str(pq_files[0]),
            "--profile",
            "transactions",
            "--seq-len",
            "5",
            "--warmup-events",
            "20",
            "--hidden-dim",
            "12",
            "--num-layers",
            "1",
            "--inject",
            "numeric_spike",
            "--format",
            "ecs",
            "--output",
            str(jsonl_out),
        ]
    )
    capsys.readouterr()
    lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 70
    parsed = json.loads(lines[-1])
    assert parsed["anomaly_engine"]["dataset_id"] == "transactions"


def test_cli_pipeline_autotune_applies_tuned_params_and_evaluate_no_plot(
    tmp_path: Path, capsys
) -> None:
    csv_path = _write_sample_csv(tmp_path / "tx_auto.csv")
    root = tmp_path / "artifacts"
    cli_main(
        [
            "pipeline",
            "register",
            "--source",
            str(csv_path),
            "--dataset-id",
            "tx_auto",
            "--artifacts-root",
            str(root),
        ]
    )
    capsys.readouterr()

    cli_main(
        [
            "pipeline",
            "run",
            "--dataset-id",
            "tx_auto",
            "--entity-id",
            "acct_cli",
            "--autotune-preprocess",
            "--epochs",
            "1",
            "--hidden-dim",
            "8",
            "--artifacts-root",
            str(root),
        ]
    )
    capsys.readouterr()
    meta_path = root / "datasets" / "tx_auto" / "entities" / "acct_cli" / "processed" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # Auto-tuned values for 95 rows differ from the old hardcoded 10 / 30 defaults
    assert (meta["seq_len"], meta["test_buffer"]) != (10, 30)

    cli_main(
        [
            "evaluate",
            "--data-dir",
            str(meta_path.parent),
            "--model-dir",
            str(meta_path.parent.parent / "model"),
            "--no-plot",
        ]
    )
    eval_out = capsys.readouterr().out
    assert "Plot saved" not in eval_out
    assert "Scoring Mode" in eval_out


def test_cli_worker_help_without_polars() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['polars'] = None; "
        "from cli.main import main; "
        "main(['worker', '--help'])"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0
    assert "worker" in res.stdout.lower()


def test_simulate_main_accepts_argv(monkeypatch) -> None:
    from cli import simulate

    received = []
    monkeypatch.setattr(simulate, "run", received.append)
    simulate.main(["--parquet", "events.parquet", "--speed", "2"])
    assert received[0].parquet == "events.parquet"
    assert received[0].speed == 2.0


def test_cli_root_help_and_no_command_without_polars() -> None:
    import subprocess
    import sys

    help_code = (
        "import sys; "
        "sys.modules['polars'] = None; "
        "from cli.main import main; "
        "main(['--help'])"
    )
    res_help = subprocess.run([sys.executable, "-c", help_code], capture_output=True, text=True)
    assert res_help.returncode == 0
    assert "worker" in res_help.stdout.lower()
    assert "benchmark" in res_help.stdout.lower()

    no_cmd_code = (
        "import sys; "
        "sys.modules['polars'] = None; "
        "from cli.main import main; "
        "main([])"
    )
    res_empty = subprocess.run([sys.executable, "-c", no_cmd_code], capture_output=True, text=True)
    assert res_empty.returncode == 2
    assert "polars" not in res_empty.stderr.lower()


def test_cli_benchmark_all_forwards_flags(monkeypatch, capsys) -> None:
    import argparse

    import cli.benchmark as bench_mod

    captured: dict[str, dict] = {}

    monkeypatch.setattr(bench_mod, "resolve_cli_profile", lambda *a, **kw: type("P", (), {"profile_id": "p"})())
    monkeypatch.setattr(bench_mod, "format_markdown_report", lambda r: "ok")
    monkeypatch.setattr(
        bench_mod,
        "run_latency_benchmark",
        lambda profile, **kw: captured.setdefault("latency", kw) or {},
    )
    monkeypatch.setattr(
        bench_mod,
        "run_scenario_eval",
        lambda profile, **kw: captured.setdefault("scenarios", kw) or {},
    )
    monkeypatch.setattr(
        bench_mod,
        "run_drift_study",
        lambda profile, **kw: captured.setdefault("drift", kw) or {},
    )

    parser = argparse.ArgumentParser()
    bench_mod.add_arguments(parser)
    args = parser.parse_args(
        [
            "all",
            "--num-events",
            "120",
            "--warmup-events",
            "15",
            "--seq-len",
            "6",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--rnn-type",
            "gru",
            "--parquet",
            "sample.parquet",
            "--scenarios",
            "numeric_spike",
            "--phase-a",
            "40",
            "--phase-b",
            "45",
            "--epochs",
            "5",
            "--sigma",
            "2.5",
            "--seed",
            "7",
        ]
    )
    bench_mod.run(args)
    capsys.readouterr()

    assert captured["latency"] == {
        "num_events": 120,
        "warmup_events": 15,
        "seq_len": 6,
        "hidden_dim": 16,
        "num_layers": 1,
        "rnn_type": "gru",
        "parquet_path": "sample.parquet",
        "seed": 7,
    }
    assert captured["scenarios"] == {
        "scenarios": ["numeric_spike"],
        "num_events": 120,
        "seq_len": 6,
        "epochs": 5,
        "hidden_dim": 16,
        "sigma": 2.5,
        "seed": 7,
    }
    assert captured["drift"] == {
        "phase_a_events": 40,
        "phase_b_events": 45,
        "warmup_events": 15,
        "seq_len": 6,
        "seed": 7,
    }


def test_cli_worker_propagates_uvicorn_failure(monkeypatch) -> None:
    import argparse

    import pytest

    import cli.worker as worker_cli
    import core.siem.api as siem_api
    import uvicorn

    class _FakeWorker:
        def __init__(self, cfg) -> None:
            self.cfg = cfg

        def run_forever(self, stop_event=None, shutdown_on_exit: bool = True) -> None:
            assert stop_event is not None
            stop_event.wait(timeout=2.0)

        def shutdown(self) -> None:
            pass

    class _FakeCfg:
        class api:
            enabled = True
            host = "127.0.0.1"
            port = 8080
            token = ""

            @staticmethod
            def uvicorn_ssl_kwargs() -> dict:
                return {}

        class logging:
            level = "INFO"

        def validate(self) -> _FakeCfg:
            return self

    monkeypatch.setattr(worker_cli.WorkerConfig, "from_env", classmethod(lambda cls: _FakeCfg()))
    monkeypatch.setattr(worker_cli, "configure_logging", lambda _cfg: None)
    monkeypatch.setattr(worker_cli, "SIEMWorker", _FakeWorker)
    monkeypatch.setattr(siem_api, "create_app", lambda _w: object())

    def _boom(*_args, **_kwargs) -> None:
        raise SystemExit(1)

    monkeypatch.setattr(uvicorn.Server, "run", _boom)

    args = argparse.Namespace(config=None, once=False, no_api=False, ensure_template=False)
    with pytest.raises(RuntimeError, match="API server failed"):
        worker_cli.run(args)
