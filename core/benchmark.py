"""Production-readiness benchmarks: SIEM latency/throughput, per-scenario eval, and drift study."""

from __future__ import annotations

import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import polars as pl
import torch

from core.evaluate import compute_test_errors, evaluate_predictions
from core.preprocess import run_preprocessing
from core.siem.adapters import InMemorySink, JsonlFileSink, ParquetReplaySource
from core.siem.engine import (
    SIEMSimulationEngine,
    StreamingDetector,
    preprocess_siem_stream,
)
from core.synthetic import SCENARIO_CHOICES, generate_synthetic_user
from core.train import train_model


def _env_metadata() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
    }


def _latency_stats(latencies_ms: list[float], total_wall_sec: float) -> dict[str, Any]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        return {
            "events_measured": 0,
            "total_wall_sec": round(total_wall_sec, 4),
            "throughput_eps": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "events_measured": n,
        "total_wall_sec": round(float(total_wall_sec), 4),
        "throughput_eps": round(float(n / max(total_wall_sec, 1e-9)), 2),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_latency_benchmark(
    *,
    num_events: int = 400,
    warmup_events: int = 30,
    seq_len: int = 10,
    hidden_dim: int = 32,
    num_layers: int = 2,
    rnn_type: str = "lstm",
    seed: int = 42,
    parquet_path: str | None = None,
) -> dict[str, Any]:
    """Measure StreamingDetector per-event latency (p50/p95/p99/max ms) and EPS throughput."""
    with tempfile.TemporaryDirectory(prefix="rba_bench_lat_") as tmp_dir:
        if parquet_path is None:
            _, pq_path = generate_synthetic_user(
                num_logins=max(120, num_events),
                scenario="impossible_travel",
                seed=seed,
                output_dir=tmp_dir,
                synthesizer="heuristic",
            )
        else:
            pq_path = parquet_path

        siem_dir = os.path.join(tmp_dir, "siem_meta")
        siem_meta = preprocess_siem_stream(
            pq_path,
            output_dir=siem_dir,
            seq_len=seq_len,
            warmup_events=warmup_events,
        )

        regimes: dict[str, dict[str, Any]] = {}
        regime_specs = [
            ("scoring_only", 0, False, None),
            ("online_learning", 1, True, None),
            ("e2e_ecs_jsonl", 1, True, os.path.join(tmp_dir, "ecs_alerts.jsonl")),
        ]

        for name, grad_steps, adaptive, jsonl_path in regime_specs:
            source = ParquetReplaySource(pq_path)
            detector = StreamingDetector(
                siem_meta,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                rnn_type=rnn_type,
                seed=seed,
                adaptive_threshold=adaptive,
                online_grad_steps=grad_steps,
            )
            sink = (
                JsonlFileSink(jsonl_path, siem_format="ecs")
                if jsonl_path is not None
                else InMemorySink()
            )
            engine = SIEMSimulationEngine(source, detector, sinks=[sink])

            # Warmup phase (not counted in steady-state latency)
            for _ in range(warmup_events):
                if engine.is_exhausted:
                    break
                engine.step()

            latencies_ms: list[float] = []
            t_start = time.perf_counter()
            while not engine.is_exhausted:
                t0 = time.perf_counter()
                alert = engine.step()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if alert is None:
                    break
                latencies_ms.append(elapsed_ms)
            total_wall = time.perf_counter() - t_start
            if hasattr(sink, "close"):
                sink.close()

            regimes[name] = _latency_stats(latencies_ms, total_wall)

    return {
        "env": _env_metadata(),
        "config": {
            "num_events": int(num_events),
            "warmup_events": int(warmup_events),
            "seq_len": int(seq_len),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "rnn_type": str(rnn_type),
            "seed": int(seed),
        },
        "regimes": regimes,
    }


def _tier_rank(tier: str) -> int:
    return {"ALLOW": 0, "MFA": 1, "ALERT": 2, "BLOCK": 3}.get(tier, 0)


def run_scenario_eval(
    *,
    scenarios: tuple[str, ...] = SCENARIO_CHOICES,
    seeds: tuple[int, ...] = (42, 100, 202),
    num_logins: int = 300,
    seq_len: int = 10,
    test_buffer: int = 20,
    epochs: int = 20,
    hidden_dim: int = 32,
    num_layers: int = 2,
    rnn_type: str = "lstm",
    sigma: float = 3.0,
    warmup_events: int = 30,
    synthesizer: str = "heuristic",
) -> dict[str, Any]:
    """Evaluate all synthetic ATO scenarios across seeds in both batch and SIEM streaming modes."""
    per_run: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="rba_bench_scen_") as tmp_dir:
        for scenario in scenarios:
            for seed in seeds:
                run_dir = os.path.join(tmp_dir, f"{scenario}_s{seed}")
                os.makedirs(run_dir, exist_ok=True)
                _, pq_path = generate_synthetic_user(
                    num_logins=num_logins,
                    ato_position=0.75,
                    scenario=scenario,
                    seed=seed,
                    output_dir=run_dir,
                    synthesizer=synthesizer,
                    evaluate=False,
                )

                # 1. Batch evaluation (preprocess -> train -> evaluate)
                proc_dir = os.path.join(run_dir, "processed")
                model_dir = os.path.join(run_dir, "model")
                run_preprocessing(
                    input_parquet=pq_path,
                    output_dir=proc_dir,
                    seq_len=seq_len,
                    test_buffer=max(test_buffer, seq_len),
                )
                train_model(
                    data_dir=proc_dir,
                    output_dir=model_dir,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    epochs=epochs,
                    patience=5,
                    seed=seed,
                    device_arg="cpu",
                    rnn_type=rnn_type,
                )
                err_bundle = compute_test_errors(
                    data_dir=proc_dir,
                    model_dir=model_dir,
                )
                batch_metrics = evaluate_predictions(
                    err_bundle["test_errors"],
                    err_bundle["val_errors"],
                    err_bundle["y_test"],
                    sigma=sigma,
                )

                # 2. SIEM streaming evaluation
                siem_dir = os.path.join(run_dir, "siem")
                siem_meta = preprocess_siem_stream(
                    pq_path,
                    output_dir=siem_dir,
                    seq_len=seq_len,
                    warmup_events=warmup_events,
                )
                source = ParquetReplaySource(pq_path)
                detector = StreamingDetector(
                    siem_meta,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    rnn_type=rnn_type,
                    seed=seed,
                    sigma=sigma,
                    adaptive_threshold=True,
                )
                sink = InMemorySink()
                engine = SIEMSimulationEngine(source, detector, sinks=[sink])
                engine.run_all()

                mon_alerts = [a for a in sink.alerts if a.phase == "MONITORING"]
                normal_mon = [a for a in mon_alerts if not a.event.ground_truth_ato]
                ato_mon = [a for a in mon_alerts if a.event.ground_truth_ato]
                siem_false_alarms = sum(1 for a in normal_mon if a.tier in ("ALERT", "BLOCK"))
                siem_far = siem_false_alarms / max(1, len(normal_mon))
                siem_ato_detected = any(a.tier in ("ALERT", "BLOCK") for a in ato_mon)
                siem_ato_max_tier = (
                    max((a.tier for a in ato_mon), key=_tier_rank) if ato_mon else "NONE"
                )

                per_run.append({
                    "scenario": scenario,
                    "seed": int(seed),
                    "batch_detected": bool(batch_metrics["detected"]),
                    "batch_rank": batch_metrics["rank"],
                    "batch_pr_auc": batch_metrics["pr_auc"],
                    "batch_roc_auc": batch_metrics["roc_auc"],
                    "batch_far": round(float(batch_metrics["far"]), 4),
                    "siem_detected": bool(siem_ato_detected),
                    "siem_max_tier": siem_ato_max_tier,
                    "siem_far": round(float(siem_far), 4),
                })

    summary: list[dict[str, Any]] = []
    for scenario in scenarios:
        rows = [r for r in per_run if r["scenario"] == scenario]
        ranks = [r["batch_rank"] for r in rows if r["batch_rank"] is not None]
        pr_aucs = [r["batch_pr_auc"] for r in rows if r["batch_pr_auc"] is not None]
        roc_aucs = [r["batch_roc_auc"] for r in rows if r["batch_roc_auc"] is not None]
        summary.append({
            "scenario": scenario,
            "runs": len(rows),
            "batch_detect_rate": round(sum(r["batch_detected"] for r in rows) / len(rows), 4),
            "batch_mean_rank": round(float(np.mean(ranks)), 2) if ranks else None,
            "batch_mean_pr_auc": round(float(np.mean(pr_aucs)), 4) if pr_aucs else None,
            "batch_mean_roc_auc": round(float(np.mean(roc_aucs)), 4) if roc_aucs else None,
            "batch_mean_far": round(float(np.mean([r["batch_far"] for r in rows])), 4),
            "siem_detect_rate": round(sum(r["siem_detected"] for r in rows) / len(rows), 4),
            "siem_mean_far": round(float(np.mean([r["siem_far"] for r in rows])), 4),
        })

    return {
        "env": _env_metadata(),
        "config": {
            "scenarios": list(scenarios),
            "seeds": [int(s) for s in seeds],
            "num_logins": int(num_logins),
            "seq_len": int(seq_len),
            "epochs": int(epochs),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "rnn_type": str(rnn_type),
            "sigma": float(sigma),
            "synthesizer": synthesizer,
        },
        "summary": summary,
        "runs": per_run,
    }


def _make_drift_parquet(
    output_path: str,
    *,
    drift_type: str,
    seed: int,
    n_pre: int = 120,
    n_post: int = 150,
) -> tuple[str, int]:
    """Build a chronological single-user Parquet with legitimate behavioral drift + final ATO."""
    rng = np.random.default_rng(seed)
    uid = 9_500_000 + int(seed)
    home_a = {
        "country": "TR",
        "region": "Istanbul",
        "city": "Istanbul",
        "asn": 9121,
        "ip_prefix": "88.242.10",
        "rtt_mean": 24.0,
        "rtt_std": 4.0,
        "ua": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
        "browser": "Chrome 120.0",
        "os": "Mac OS X 10.15",
        "device": "desktop",
    }
    home_b = {
        "country": "DE",
        "region": "Berlin",
        "city": "Berlin",
        "asn": 3320,
        "ip_prefix": "87.152.44",
        "rtt_mean": 21.0,
        "rtt_std": 4.0,
        "ua": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
        "browser": "Chrome 122.0",
        "os": "Windows 10",
        "device": "desktop",
    }
    attacker = {
        "country": "RU",
        "region": "Moscow",
        "city": "Moscow",
        "asn": 49505,
        "ip_prefix": "185.220.101",
        "rtt_mean": 290.0,
        "rtt_std": 25.0,
        "ua": "python-requests/2.31.0",
        "browser": "Python Requests 2.31",
        "os": "Linux",
        "device": "bot",
    }

    ts = datetime(2024, 2, 1, 9, 0, 0)
    rows: list[dict[str, Any]] = []

    def _row_from_profile(
        profile: dict[str, Any],
        cur_ts: datetime,
        *,
        rtt_shift: float = 0.0,
        is_ato: bool = False,
        is_attack_ip: bool = False,
        login_ok: bool = True,
    ) -> dict[str, Any]:
        rtt = float(max(5.0, rng.normal(profile["rtt_mean"] + rtt_shift, profile["rtt_std"])))
        return {
            "Login Timestamp": cur_ts,
            "User ID": uid,
            "Round-Trip Time [ms]": round(rtt, 2),
            "IP Address": f"{profile['ip_prefix']}.{int(rng.integers(1, 250))}",
            "Country": profile["country"],
            "Region": profile["region"],
            "City": profile["city"],
            "ASN": int(profile["asn"]),
            "User Agent String": profile["ua"],
            "Browser Name and Version": profile["browser"],
            "OS Name and Version": profile["os"],
            "Device Type": profile["device"],
            "Login Successful": bool(login_ok),
            "Is Attack IP": bool(is_attack_ip),
            "Is Account Takeover": bool(is_ato),
        }

    # Pre-drift normal behavior (Home A, morning work hours)
    for _ in range(n_pre):
        gap_hours = float(rng.uniform(4.0, 18.0))
        ts = ts + timedelta(hours=gap_hours)
        hour = int(np.clip(round(rng.normal(10.0, 1.5)), 7, 15))
        ts = ts.replace(hour=hour, minute=int(rng.integers(0, 60)), second=int(rng.integers(0, 60)))
        if rows and ts <= rows[-1]["Login Timestamp"]:
            ts = rows[-1]["Login Timestamp"] + timedelta(minutes=int(rng.integers(15, 90)))
        rows.append(_row_from_profile(home_a, ts))

    drift_start_idx = len(rows)

    # Post-drift legitimate behavior
    for i in range(n_post):
        frac = (i + 1) / float(n_post)
        gap_hours = float(rng.uniform(4.0, 18.0))
        ts = ts + timedelta(hours=gap_hours)
        if drift_type == "sudden":
            # User relocated + switched to a new legitimate device/ISP
            hour = int(np.clip(round(rng.normal(14.0, 1.5)), 9, 20))
            ts = ts.replace(hour=hour, minute=int(rng.integers(0, 60)), second=int(rng.integers(0, 60)))
            if ts <= rows[-1]["Login Timestamp"]:
                ts = rows[-1]["Login Timestamp"] + timedelta(minutes=int(rng.integers(15, 90)))
            rows.append(_row_from_profile(home_b, ts))
        else:
            # Gradual drift: schedule shifts +6h and RTT rises +140ms over n_post logins
            target_hour = 10.0 + 6.0 * frac
            hour = int(np.clip(round(rng.normal(target_hour, 1.2)), 6, 22))
            ts = ts.replace(hour=hour, minute=int(rng.integers(0, 60)), second=int(rng.integers(0, 60)))
            if ts <= rows[-1]["Login Timestamp"]:
                ts = rows[-1]["Login Timestamp"] + timedelta(minutes=int(rng.integers(15, 90)))
            rows.append(_row_from_profile(home_a, ts, rtt_shift=140.0 * frac))

    # Post-drift ATO attack: 2 failed probes + impossible-travel takeover 8 minutes later
    for _ in range(2):
        ts = rows[-1]["Login Timestamp"] + timedelta(minutes=2)
        rows.append(
            _row_from_profile(attacker, ts, is_ato=False, is_attack_ip=True, login_ok=False)
        )
    ts = rows[-1]["Login Timestamp"] + timedelta(minutes=4)
    rows.append(_row_from_profile(attacker, ts, is_ato=True, is_attack_ip=True, login_ok=True))

    df = pl.DataFrame(rows).sort("Login Timestamp")
    df.write_parquet(output_path)
    return output_path, drift_start_idx


def run_drift_study(
    *,
    drift_types: tuple[str, ...] = ("sudden", "gradual"),
    seeds: tuple[int, ...] = (42, 100, 202),
    n_pre: int = 120,
    n_post: int = 150,
    warmup_events: int = 30,
    seq_len: int = 10,
    hidden_dim: int = 32,
    num_layers: int = 2,
    rnn_type: str = "lstm",
    sigma: float = 3.0,
    adaptive_window: int = 60,
) -> dict[str, Any]:
    """Compare static vs adaptive online-learning SIEM detectors under sudden & gradual drift."""
    per_run: list[dict[str, Any]] = []
    recovery_window = min(50, max(10, n_post // 3))

    with tempfile.TemporaryDirectory(prefix="rba_bench_drift_") as tmp_dir:
        for drift_type in drift_types:
            for seed in seeds:
                pq_path = os.path.join(tmp_dir, f"drift_{drift_type}_s{seed}.parquet")
                _, drift_start = _make_drift_parquet(
                    pq_path, drift_type=drift_type, seed=seed, n_pre=n_pre, n_post=n_post
                )
                siem_dir = os.path.join(tmp_dir, f"siem_{drift_type}_s{seed}")
                siem_meta = preprocess_siem_stream(
                    pq_path, output_dir=siem_dir, seq_len=seq_len, warmup_events=warmup_events
                )

                for mode_name, grad_steps, adaptive in (
                    ("static", 0, False),
                    ("adaptive", 1, True),
                ):
                    source = ParquetReplaySource(pq_path)
                    detector = StreamingDetector(
                        siem_meta,
                        hidden_dim=hidden_dim,
                        num_layers=num_layers,
                        rnn_type=rnn_type,
                        seed=seed,
                        sigma=sigma,
                        adaptive_threshold=adaptive,
                        adaptive_window=adaptive_window,
                        online_grad_steps=grad_steps,
                    )
                    sink = InMemorySink()
                    SIEMSimulationEngine(source, detector, sinks=[sink]).run_all()

                    alerts = sink.alerts
                    pre_normal = [
                        a
                        for a in alerts
                        if a.phase == "MONITORING"
                        and a.event_index < drift_start
                        and not a.event.ground_truth_ato
                    ]
                    early_post = [
                        a
                        for a in alerts
                        if drift_start <= a.event_index < drift_start + recovery_window
                        and not a.event.ground_truth_ato
                        and not a.event.is_attack_ip
                    ]
                    late_post = [
                        a
                        for a in alerts
                        if drift_start + n_post - recovery_window
                        <= a.event_index
                        < drift_start + n_post
                        and not a.event.ground_truth_ato
                        and not a.event.is_attack_ip
                    ]
                    ato_alerts = [a for a in alerts if a.event.ground_truth_ato]

                    def _far(items: list[Any]) -> float:
                        if not items:
                            return 0.0
                        flagged = sum(1 for a in items if a.tier in ("ALERT", "BLOCK"))
                        return round(flagged / len(items), 4)

                    per_run.append({
                        "drift_type": drift_type,
                        "mode": mode_name,
                        "seed": int(seed),
                        "pre_drift_far": _far(pre_normal),
                        "early_drift_far": _far(early_post),
                        "late_drift_far": _far(late_post),
                        "post_drift_ato_detected": any(
                            a.tier in ("ALERT", "BLOCK") for a in ato_alerts
                        ),
                        "post_drift_ato_tier": (
                            max((a.tier for a in ato_alerts), key=_tier_rank)
                            if ato_alerts
                            else "NONE"
                        ),
                    })

    summary: list[dict[str, Any]] = []
    for drift_type in drift_types:
        for mode_name in ("static", "adaptive"):
            rows = [
                r
                for r in per_run
                if r["drift_type"] == drift_type and r["mode"] == mode_name
            ]
            summary.append({
                "drift_type": drift_type,
                "mode": mode_name,
                "runs": len(rows),
                "pre_drift_far": round(float(np.mean([r["pre_drift_far"] for r in rows])), 4),
                "early_drift_far": round(float(np.mean([r["early_drift_far"] for r in rows])), 4),
                "late_drift_far": round(float(np.mean([r["late_drift_far"] for r in rows])), 4),
                "post_drift_ato_detect_rate": round(
                    sum(r["post_drift_ato_detected"] for r in rows) / len(rows), 4
                ),
            })

    return {
        "env": _env_metadata(),
        "config": {
            "drift_types": list(drift_types),
            "seeds": [int(s) for s in seeds],
            "n_pre": int(n_pre),
            "n_post": int(n_post),
            "recovery_window": int(recovery_window),
            "warmup_events": int(warmup_events),
            "adaptive_window": int(adaptive_window),
            "sigma": float(sigma),
        },
        "summary": summary,
        "runs": per_run,
    }


def format_benchmarks_markdown(results: dict[str, Any]) -> str:
    """Render latency, scenario, and/or drift benchmark results as a Markdown report."""
    lines: list[str] = ["# RBA-LSTM Production Benchmarks & Evaluation Report", ""]
    env = None
    for key in ("latency", "scenarios", "drift"):
        if key in results and isinstance(results[key], dict) and "env" in results[key]:
            env = results[key]["env"]
            break
    if env:
        lines.append(
            f"_Generated: `{env['timestamp_utc']}` · Python `{env['python']}` · "
            f"PyTorch `{env['torch']}` · `{env['platform']}` ({env['cpu_count']} CPUs)_"
        )
        lines.append("")
        lines.append("Reproduce with: `uv run python -m cli benchmark all --markdown-out docs/benchmarks.md`")
        lines.append("")

    if "latency" in results:
        lat = results["latency"]
        cfg = lat["config"]
        lines.extend([
            "## 1. SIEM Streaming Latency & Throughput",
            "",
            f"Config: `rnn={cfg['rnn_type']}`, `hidden_dim={cfg['hidden_dim']}`, "
            f"`num_layers={cfg['num_layers']}`, `seq_len={cfg['seq_len']}`, "
            f"`warmup={cfg['warmup_events']}`, `stream_events={cfg['num_events']}` (CPU).",
            "",
            "| Regime | Events | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Throughput (EPS) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, stats in lat["regimes"].items():
            lines.append(
                f"| `{name}` | {stats['events_measured']} | {stats['mean_ms']:.3f} | "
                f"{stats['p50_ms']:.3f} | {stats['p95_ms']:.3f} | {stats['p99_ms']:.3f} | "
                f"{stats['max_ms']:.3f} | **{stats['throughput_eps']:.1f}** |"
            )
        lines.append("")

    if "scenarios" in results:
        scen = results["scenarios"]
        cfg = scen["config"]
        lines.extend([
            "## 2. Per-Scenario Evaluation Breakdown (Batch + SIEM)",
            "",
            f"Config: `seeds={cfg['seeds']}`, `num_logins={cfg['num_logins']}`, "
            f"`seq_len={cfg['seq_len']}`, `epochs={cfg['epochs']}`, `sigma={cfg['sigma']}`, "
            f"`synthesizer={cfg['synthesizer']}`.",
            "",
            "| Scenario | Runs | Batch Detect | Batch Mean Rank | Batch PR-AUC | Batch ROC-AUC | Batch FAR | SIEM Detect | SIEM FAR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in scen["summary"]:
            rank_s = f"{row['batch_mean_rank']:.2f}" if row["batch_mean_rank"] is not None else "-"
            pr_s = f"{row['batch_mean_pr_auc']:.4f}" if row["batch_mean_pr_auc"] is not None else "-"
            roc_s = f"{row['batch_mean_roc_auc']:.4f}" if row["batch_mean_roc_auc"] is not None else "-"
            lines.append(
                f"| `{row['scenario']}` | {row['runs']} | {row['batch_detect_rate']*100:.0f}% | "
                f"{rank_s} | {pr_s} | {roc_s} | {row['batch_mean_far']*100:.2f}% | "
                f"{row['siem_detect_rate']*100:.0f}% | {row['siem_mean_far']*100:.2f}% |"
            )
        lines.append("")

    if "drift" in results:
        dr = results["drift"]
        cfg = dr["config"]
        lines.extend([
            "## 3. Behavioral Drift Study (Static vs. Adaptive Online Learning)",
            "",
            f"Config: `seeds={cfg['seeds']}`, `n_pre={cfg['n_pre']}`, `n_post={cfg['n_post']}`, "
            f"`recovery_window={cfg['recovery_window']}`, `adaptive_window={cfg['adaptive_window']}`, `sigma={cfg['sigma']}`.",
            "",
            "| Drift Type | Mode | Pre-Drift FAR | Early-Drift FAR | Late-Drift FAR (Recovery) | Post-Drift ATO Detect |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in dr["summary"]:
            lines.append(
                f"| `{row['drift_type']}` | `{row['mode']}` | {row['pre_drift_far']*100:.2f}% | "
                f"{row['early_drift_far']*100:.2f}% | {row['late_drift_far']*100:.2f}% | "
                f"{row['post_drift_ato_detect_rate']*100:.0f}% |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
