"""Dataset-agnostic production benchmarks: SIEM latency, per-scenario eval, and behavioral drift."""

from __future__ import annotations

import os
import platform
import tempfile
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.ensemble import IsolationForest

from core.evaluate import compute_test_errors, evaluate_predictions
from core.preprocess import run_preprocessing
from core.presets import rba_dataset_profile
from core.schema import DatasetProfile
from core.siem.adapters import (
    AnomalyInjectorFactory,
    InMemorySink,
    JsonlFileSink,
    ParquetReplaySource,
)
from core.siem.engine import (
    SIEMSimulationEngine,
    StreamingDetector,
    preprocess_siem_stream,
)
from core.siem.soak import run_soak_benchmark
from core.synthetic import available_synthetic_scenarios, generate_synthetic_entity
from core.train import train_model


def _env_metadata() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
    }


def _latency_stats(latencies_ms: list[float], total_wall_sec: float) -> dict[str, Any]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    n = len(arr)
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
    profile: DatasetProfile | None = None,
    *,
    num_events: int = 300,
    warmup_events: int = 30,
    seq_len: int = 10,
    hidden_dim: int = 32,
    num_layers: int = 2,
    rnn_type: str = "lstm",
    seed: int = 42,
    parquet_path: str | None = None,
) -> dict[str, Any]:
    """Measure StreamingDetector per-event latency (p50/p95/p99/max ms) and EPS for any DatasetProfile."""
    prof = profile or rba_dataset_profile()
    with tempfile.TemporaryDirectory(prefix="adaptive_bench_lat_") as tmp_dir:
        if parquet_path is None:
            _, pq_path, _ = generate_synthetic_entity(
                prof,
                num_events=max(100, num_events),
                seed=seed,
                output_dir=tmp_dir,
                synthesizer="heuristic",
            )
        else:
            pq_path = parquet_path

        siem_dir = os.path.join(tmp_dir, "siem_meta")
        siem_meta = preprocess_siem_stream(
            pq_path,
            prof,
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
            source = ParquetReplaySource(pq_path, prof, replay_all=True)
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
                JsonlFileSink(jsonl_path, profile=prof, siem_format="ecs")
                if jsonl_path is not None
                else InMemorySink()
            )
            engine = SIEMSimulationEngine(source, detector, sinks=[sink])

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
            sink.close()
            regimes[name] = _latency_stats(latencies_ms, total_wall)

    return {
        "env": _env_metadata(),
        "profile_id": prof.profile_id,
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


def run_scenario_eval(
    profile: DatasetProfile | None = None,
    *,
    scenarios: list[str] | None = None,
    num_events: int = 240,
    seq_len: int = 8,
    test_buffer: int = 25,
    epochs: int = 12,
    hidden_dim: int = 24,
    sigma: float = 3.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate batch anomaly detection across all scenarios applicable to a DatasetProfile."""
    prof = profile or rba_dataset_profile()
    chosen = scenarios or available_synthetic_scenarios(prof)
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="adaptive_bench_scen_") as tmp_dir:
        for idx, scen in enumerate(chosen):
            scen_dir = os.path.join(tmp_dir, f"s_{idx}_{scen}")
            _, pq_path, _ = generate_synthetic_entity(
                prof,
                num_events=num_events,
                scenario=scen,
                seed=seed + idx,
                output_dir=scen_dir,
                synthesizer="heuristic",
            )
            proc_dir = os.path.join(scen_dir, "processed")
            model_dir = os.path.join(scen_dir, "model")
            run_preprocessing(pq_path, prof, proc_dir, seq_len=seq_len, test_buffer=test_buffer)
            train_model(
                data_dir=proc_dir,
                output_dir=model_dir,
                hidden_dim=hidden_dim,
                num_layers=1,
                epochs=epochs,
                seed=seed + idx,
                device_arg="cpu",
            )
            bundle = compute_test_errors(proc_dir, model_dir)
            metrics = evaluate_predictions(
                bundle["test_errors"], bundle["val_errors"], bundle["y_test"], sigma=sigma
            )

            # Fit tabular IsolationForest baseline strictly on causal train features only
            if_summary: dict[str, Any] | None = None
            train_data = torch.load(os.path.join(proc_dir, "train.pt"), weights_only=True)
            val_data = torch.load(os.path.join(proc_dir, "val.pt"), weights_only=True)
            test_data = torch.load(os.path.join(proc_dir, "test.pt"), weights_only=True)
            x_train_tab = train_data["X_num"][:, -1, :].numpy()
            x_val_tab = val_data["X_num"][:, -1, :].numpy()
            x_test_tab = test_data["X_num"][:, -1, :].numpy()
            if len(x_train_tab) > 0 and len(x_val_tab) > 0 and len(x_test_tab) > 0:
                iso = IsolationForest(random_state=seed + idx, contamination="auto")
                iso.fit(x_train_tab)
                val_if_scores = -iso.decision_function(x_val_tab)
                test_if_scores = -iso.decision_function(x_test_tab)
                if_metrics = evaluate_predictions(
                    test_if_scores, val_if_scores, bundle["y_test"], sigma=sigma
                )
                if_summary = {
                    "detected": bool(if_metrics["detected"]),
                    "rank": if_metrics["rank"],
                    "roc_auc": round(if_metrics["roc_auc"], 4) if if_metrics["roc_auc"] is not None else None,
                    "pr_auc": round(if_metrics["pr_auc"], 4) if if_metrics["pr_auc"] is not None else None,
                    "far_pct": round(if_metrics["far"] * 100.0, 2) if if_metrics["far"] is not None else None,
                    "flagged_count": int(if_metrics["flagged_count"]),
                }

            rows.append(
                {
                    "scenario": scen,
                    "supervised": bool(metrics["supervised"]),
                    "detected": bool(metrics["detected"]),
                    "rank": metrics["rank"],
                    "roc_auc": round(metrics["roc_auc"], 4) if metrics["roc_auc"] is not None else None,
                    "pr_auc": round(metrics["pr_auc"], 4) if metrics["pr_auc"] is not None else None,
                    "far_pct": round(metrics["far"] * 100.0, 2) if metrics["far"] is not None else None,
                    "flagged_count": int(metrics["flagged_count"]),
                    "isolation_forest": if_summary,
                }
            )

    return {
        "env": _env_metadata(),
        "profile_id": prof.profile_id,
        "scenarios": rows,
    }


def run_drift_study(
    profile: DatasetProfile | None = None,
    *,
    phase_a_events: int = 80,
    phase_b_events: int = 80,
    warmup_events: int = 30,
    seq_len: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare static vs adaptive online learning under legitimate behavioral drift for any DatasetProfile."""
    prof = profile or rba_dataset_profile()
    with tempfile.TemporaryDirectory(prefix="adaptive_bench_drift_") as tmp_dir:
        df_a, _, _ = generate_synthetic_entity(
            prof,
            num_events=phase_a_events,
            seed=seed,
            output_dir=tmp_dir,
            synthesizer="heuristic",
        )
        # Keep only normal prefix for phase A
        if prof.label_col and prof.label_col in df_a.columns:
            df_a = df_a.filter(pl.col(prof.label_col) == 0)

        # Build phase B with legitimate regime shift (shifted numeric baseline + new regular category)
        last_ts = df_a[prof.timestamp_col][-1]
        base_rows = df_a.tail(phase_b_events).to_dicts()
        drift_rows: list[dict[str, Any]] = []
        ts = last_ts
        for row in base_rows:
            ts = ts + timedelta(minutes=45)
            shifted = dict(row)
            shifted[prof.timestamp_col] = ts
            for col in prof.feature_columns():
                if col.dtype == "numeric":
                    shifted[col.name] = round(float(shifted.get(col.name, 10.0) or 10.0) * 1.6, 4)
                elif col.role == "country":
                    shifted[col.name] = "DE"
                elif col.role == "city":
                    shifted[col.name] = "Berlin"
                elif col.role == "asn":
                    shifted[col.name] = "3320"
                elif col.role == "ip":
                    shifted[col.name] = "80.156.86.10"
                elif col.dtype == "categorical" and col.role == "none" and col.embed:
                    shifted[col.name] = f"{col.slug}_phase_b"
            if prof.label_col:
                shifted[prof.label_col] = 0
            drift_rows.append(shifted)

        # Append one true anomaly after drift adaptation
        scen = available_synthetic_scenarios(prof)[0]
        injected = AnomalyInjectorFactory.generate(
            scen,
            profile=prof,
            entity_id="drift_entity",
            last_timestamp=ts,
            baseline_fields=drift_rows[-1],
        )
        for ev in injected:
            r = dict(ev.fields)
            r[prof.timestamp_col] = ev.timestamp
            if prof.label_col:
                r[prof.label_col] = 1 if ev.ground_truth_anomaly else 0
            if (atk_col := prof.column_by_role("attack_ip")) is not None:
                r[atk_col.name] = bool(ev.metadata.get("is_attack_ip", False))
            drift_rows.append(r)

        full_df = pl.concat([df_a, pl.DataFrame(drift_rows)], how="diagonal_relaxed").sort(prof.timestamp_col)
        pq_path = os.path.join(tmp_dir, "drift_stream.parquet")
        full_df.write_parquet(pq_path)

        siem_meta = preprocess_siem_stream(
            pq_path, prof, seq_len=seq_len, warmup_events=warmup_events
        )
        drift_start_idx = df_a.height
        regimes: dict[str, dict[str, Any]] = {}
        for name, grad_steps, adaptive, auto_soc in (
            ("static_frozen", 0, False, False),
            ("online_adaptive", 1, True, False),
            ("online_adaptive_soc", 1, True, True),
        ):
            src = ParquetReplaySource(pq_path, prof, replay_all=True)
            det = StreamingDetector(
                siem_meta,
                hidden_dim=24,
                num_layers=1,
                seed=seed,
                adaptive_threshold=adaptive,
                online_grad_steps=grad_steps,
            )
            sink = InMemorySink()
            eng = SIEMSimulationEngine(src, det, sinks=[sink], auto_soc_analyst=auto_soc)
            eng.run_all()
            alerts = sink.alerts
            post_drift_normals = [
                a for a in alerts[drift_start_idx:] if not a.event.ground_truth_anomaly
            ]
            post_drift_anoms = [a for a in alerts[drift_start_idx:] if a.event.ground_truth_anomaly]
            fp_count = sum(1 for a in post_drift_normals if a.tier in ("ALERT", "BLOCK"))
            detected = any(a.tier in ("ALERT", "BLOCK", "MFA") for a in post_drift_anoms)
            regimes[name] = {
                "post_drift_normal_events": len(post_drift_normals),
                "post_drift_false_alerts": fp_count,
                "post_drift_far_pct": round(fp_count / max(1, len(post_drift_normals)) * 100.0, 2),
                "post_drift_anomaly_detected": detected,
            }

    return {
        "env": _env_metadata(),
        "profile_id": prof.profile_id,
        "regimes": regimes,
    }


def format_markdown_report(results: dict[str, Any]) -> str:
    """Render benchmark results dictionary into a readable Markdown summary."""
    lines = [f"# Adaptive LSTM Benchmark Report (`{results.get('profile_id', 'unknown')}`)", ""]
    if "latency" in results:
        lines.append("## Latency & Throughput")
        lines.append("| Regime | Events | Mean (ms) | p95 (ms) | p99 (ms) | Throughput (EPS) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for reg, st in results["latency"]["regimes"].items():
            lines.append(
                f"| `{reg}` | {st['events_measured']} | {st['mean_ms']} | {st['p95_ms']} | {st['p99_ms']} | {st['throughput_eps']} |"
            )
        lines.append("")
    if "scenarios" in results:
        lines.append("## Per-Scenario Evaluation")
        lines.append("| Scenario | Detected | Rank | ROC-AUC | PR-AUC | FAR (%) | IF Rank | IF ROC-AUC |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for row in results["scenarios"]["scenarios"]:
            if_res = row.get("isolation_forest") or {}
            lines.append(
                f"| `{row['scenario']}` | {row['detected']} | {row['rank']} | {row['roc_auc']} | {row['pr_auc']} | {row['far_pct']} | {if_res.get('rank')} | {if_res.get('roc_auc')} |"
            )
        lines.append("")
    if "drift" in results:
        lines.append("## Behavioral Drift Study")
        lines.append("| Regime | Post-Drift Normals | False Alerts | FAR (%) | Post-Drift Anomaly Detected |")
        lines.append("|---|---:|---:|---:|---|")
        for reg, st in results["drift"]["regimes"].items():
            lines.append(
                f"| `{reg}` | {st['post_drift_normal_events']} | {st['post_drift_false_alerts']} | {st['post_drift_far_pct']} | {st['post_drift_anomaly_detected']} |"
            )
        lines.append("")
    if "soak" in results:
        s = results["soak"]
        cfg = s["config"]
        tl = s["throughput_and_latency"]
        mem = s["memory"]
        io = s["sqlite_io"]
        wc = s["workload_counters"]
        rp = s["restart_parity"]
        lines.append("## Multi-User Soak Benchmark")
        lines.append(
            f"Config: `num_users={cfg['num_users']}`, `total_events={cfg['total_events']}`, "
            f"`max_active_users={cfg['max_active_users']}`, `distribution={cfg['distribution']}`, "
            f"`rnn={cfg['rnn_type']}`, `hidden_dim={cfg['hidden_dim']}`, `num_layers={cfg['num_layers']}`, "
            f"`seq_len={cfg['seq_len']}`, `warmup={cfg['warmup_events']}`."
        )
        lines.append("")
        lines.append("### Throughput & Latency")
        lines.append("| Slice | Events | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | EPS |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        ov = tl["overall"]
        lines.append(
            f"| `overall` | {ov['events_measured']} | {ov['mean_ms']} | {ov['p50_ms']} | "
            f"{ov['p95_ms']} | {ov['p99_ms']} | {ov['max_ms']} | {ov['throughput_eps']} |"
        )
        for reg, st in tl["by_regime"].items():
            lines.append(
                f"| `{reg}` | {st['events_measured']} | {st['mean_ms']} | {st['p50_ms']} | "
                f"{st['p95_ms']} | {st['p99_ms']} | {st['max_ms']} | {st['throughput_eps']} |"
            )
        lines.append("")
        lines.append("### Memory & Working Set")
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Peak RSS (MiB) | {mem['peak_rss_mb']} |")
        lines.append(f"| tracemalloc Peak / Final (MiB) | {mem['tracemalloc_peak_mb']} / {mem['tracemalloc_final_mb']} |")
        lines.append(f"| Est. RAM per Active User (KiB) | {mem['ram_per_active_user_kb']} |")
        lines.append(
            f"| Post-Saturation Slope (MiB / 1k events) | {mem['post_saturation_slope_mb_per_1k_events']} |"
        )
        lines.append(f"| Bounded After Saturation | {mem['bounded_after_saturation']} |")
        lines.append("")
        lines.append("### SQLite StateStore I/O")
        sv = io["save_latency_ms"]
        ld = io["load_latency_ms"]
        pl_b = io["payload_bytes"]
        lines.append("| Metric | Count / Size | p50 | p95 | p99 | Max |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(
            f"| Save latency (ms) | {sv['count']} | {sv['p50']} | {sv['p95']} | {sv['p99']} | {sv['max']} |"
        )
        lines.append(
            f"| Load latency (ms) | {ld['count']} | {ld['p50']} | {ld['p95']} | {ld['p99']} | {ld['max']} |"
        )
        lines.append(
            f"| Payload size (bytes) | {pl_b['count']} | {pl_b['p50']} | {pl_b['p95']} | {pl_b['p99']} | {pl_b['max']} |"
        )
        lines.append("")
        lines.append(
            f"- Disk: `.db` = {io['final_db_bytes']} B, `-wal` = {io['final_wal_bytes']} B, "
            f"total = {io['total_disk_bytes']} B ({io['bytes_per_persisted_user']} B/user across {io['persisted_users']} users)"
        )
        lines.append(
            f"- Evictions: LRU = {io['evictions_lru']}, TTL = {io['evictions_ttl']}"
        )
        lines.append(
            f"- Workload: unique_users={wc['unique_users_seen']}, duplicates={wc['duplicates_detected']}/{wc['duplicates_injected']}, "
            f"out_of_order={wc['out_of_order_detected']}/{wc['out_of_order_injected']}, "
            f"feedback={wc['feedback_succeeded']}/{wc['feedback_calls']}"
        )
        if io["flush_all_runs"]:
            last_f = io["flush_all_runs"][-1]
            lines.append(
                f"- Final `flush_all()`: {last_f['users_flushed']} users in {last_f['duration_ms']} ms"
            )
        lines.append("")
        lines.append(
            f"### Restart Parity: `{'PASS' if rp['passed'] else 'FAIL'}` "
            f"({rp['sampled_users']} sampled: {rp['sampled_resident']} resident, {rp['sampled_evicted']} evicted, "
            f"{len(rp['failures'])} failures)"
        )
        lines.append("")
    return "\n".join(lines)
