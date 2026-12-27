"""CLI command for dataset-agnostic latency, scenario, and behavioral drift benchmarks."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli._profile import resolve_cli_profile
from core.benchmark import (
    format_markdown_report,
    run_drift_study,
    run_latency_benchmark,
    run_scenario_eval,
    run_soak_benchmark,
)


def _add_common_args(parser: argparse.ArgumentParser, *, default_profile: str = "rba_dataset") -> None:
    parser.add_argument("--profile", type=str, default=default_profile, help="profile.json path, preset name, or dataset ID")
    parser.add_argument("--artifacts-root", type=str, default="artifacts")
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--markdown-out", type=str, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="bench_action", required=True)

    p_lat = sub.add_parser("latency", help="Measure StreamingDetector latency and EPS throughput")
    p_lat.add_argument("--num-events", type=int, default=300)
    p_lat.add_argument("--warmup-events", type=int, default=30)
    p_lat.add_argument("--seq-len", type=int, default=10)
    p_lat.add_argument("--hidden-dim", type=int, default=32)
    p_lat.add_argument("--num-layers", type=int, default=2)
    p_lat.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm")
    p_lat.add_argument("--seed", type=int, default=42)
    p_lat.add_argument("--parquet", type=str, default=None)
    _add_common_args(p_lat)

    p_scen = sub.add_parser("scenarios", help="Run per-scenario anomaly detection evaluation")
    p_scen.add_argument("--scenarios", nargs="+", default=None)
    p_scen.add_argument("--num-events", type=int, default=240)
    p_scen.add_argument("--seq-len", type=int, default=8)
    p_scen.add_argument("--epochs", type=int, default=12)
    p_scen.add_argument("--hidden-dim", type=int, default=24)
    p_scen.add_argument("--sigma", type=float, default=3.0)
    p_scen.add_argument("--seed", type=int, default=42)
    _add_common_args(p_scen)

    p_drift = sub.add_parser("drift", help="Run behavioral drift study (static vs adaptive online learning)")
    p_drift.add_argument("--phase-a", type=int, default=80)
    p_drift.add_argument("--phase-b", type=int, default=80)
    p_drift.add_argument("--warmup-events", type=int, default=30)
    p_drift.add_argument("--seq-len", type=int, default=8)
    p_drift.add_argument("--seed", type=int, default=42)
    _add_common_args(p_drift)

    p_all = sub.add_parser("all", help="Run latency, per-scenario eval, and drift study together")
    p_all.add_argument("--num-events", type=int, default=None)
    p_all.add_argument("--warmup-events", type=int, default=None)
    p_all.add_argument("--seq-len", type=int, default=None)
    p_all.add_argument("--hidden-dim", type=int, default=None)
    p_all.add_argument("--num-layers", type=int, default=None)
    p_all.add_argument("--rnn-type", choices=["lstm", "gru"], default=None)
    p_all.add_argument("--parquet", type=str, default=None)
    p_all.add_argument("--scenarios", nargs="+", default=None)
    p_all.add_argument("--phase-a", type=int, default=None)
    p_all.add_argument("--phase-b", type=int, default=None)
    p_all.add_argument("--epochs", type=int, default=12)
    p_all.add_argument("--sigma", type=float, default=3.0)
    p_all.add_argument("--seed", type=int, default=42)
    _add_common_args(p_all)

    p_soak = sub.add_parser("soak", help="Run multi-user ECS soak benchmark with LRU eviction & SQLite parity")
    p_soak.add_argument("--num-users", type=int, default=1_000)
    p_soak.add_argument("--events-per-user", type=int, default=5)
    p_soak.add_argument("--total-events", type=int, default=None)
    p_soak.add_argument("--max-active-users", type=int, default=500)
    p_soak.add_argument("--distribution", choices=["zipf", "uniform"], default="zipf")
    p_soak.add_argument("--zipf-alpha", type=float, default=1.2)
    p_soak.add_argument("--hidden-dim", type=int, default=16)
    p_soak.add_argument("--num-layers", type=int, default=1)
    p_soak.add_argument("--seq-len", type=int, default=8)
    p_soak.add_argument("--warmup-events", type=int, default=15)
    p_soak.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm")
    p_soak.add_argument("--seed", type=int, default=42)
    p_soak.add_argument("--duplicate-rate", type=float, default=0.01)
    p_soak.add_argument("--out-of-order-rate", type=float, default=0.01)
    p_soak.add_argument("--feedback-interval", type=int, default=500)
    p_soak.add_argument("--checkpoint-interval", type=int, default=0)
    p_soak.add_argument("--parity-sample-size", type=int, default=50)
    p_soak.add_argument("--no-tracemalloc", action="store_true")
    p_soak.add_argument("--db-path", type=str, default=None)
    _add_common_args(p_soak, default_profile="ecs_auth")


def _emit_outputs(results: dict, args: argparse.Namespace) -> None:
    md = format_markdown_report(results)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    if args.markdown_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown_out)), exist_ok=True)
        with open(args.markdown_out, "w", encoding="utf-8") as f:
            f.write(md)
    if args.as_json:
        print(json.dumps(results, indent=2))
    else:
        print(md)


def run(args: argparse.Namespace) -> None:
    profile = resolve_cli_profile(args.profile, root_dir=args.artifacts_root)
    results: dict = {"profile_id": profile.profile_id}
    action = args.bench_action

    if action == "latency":
        results["latency"] = run_latency_benchmark(
            profile,
            num_events=args.num_events,
            warmup_events=args.warmup_events,
            seq_len=args.seq_len,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            rnn_type=args.rnn_type,
            seed=args.seed,
            parquet_path=args.parquet,
        )
    elif action == "scenarios":
        results["scenarios"] = run_scenario_eval(
            profile,
            scenarios=args.scenarios,
            num_events=args.num_events,
            seq_len=args.seq_len,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            sigma=args.sigma,
            seed=args.seed,
        )
    elif action == "drift":
        results["drift"] = run_drift_study(
            profile,
            phase_a_events=args.phase_a,
            phase_b_events=args.phase_b,
            warmup_events=args.warmup_events,
            seq_len=args.seq_len,
            seed=args.seed,
        )
    elif action == "all":
        lat_kw = {
            k: v
            for k, v in {
                "num_events": args.num_events,
                "warmup_events": args.warmup_events,
                "seq_len": args.seq_len,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "rnn_type": args.rnn_type,
                "parquet_path": args.parquet,
                "seed": args.seed,
            }.items()
            if v is not None
        }
        scen_kw = {
            k: v
            for k, v in {
                "scenarios": args.scenarios,
                "num_events": args.num_events,
                "seq_len": args.seq_len,
                "epochs": args.epochs,
                "hidden_dim": args.hidden_dim,
                "sigma": args.sigma,
                "seed": args.seed,
            }.items()
            if v is not None
        }
        drift_kw = {
            k: v
            for k, v in {
                "phase_a_events": args.phase_a,
                "phase_b_events": args.phase_b,
                "warmup_events": args.warmup_events,
                "seq_len": args.seq_len,
                "seed": args.seed,
            }.items()
            if v is not None
        }
        results["latency"] = run_latency_benchmark(profile, **lat_kw)
        results["scenarios"] = run_scenario_eval(profile, **scen_kw)
        results["drift"] = run_drift_study(profile, **drift_kw)
    elif action == "soak":
        results["soak"] = run_soak_benchmark(
            profile,
            num_users=args.num_users,
            events_per_user=args.events_per_user,
            total_events=args.total_events,
            max_active_users=args.max_active_users,
            distribution=args.distribution,
            zipf_alpha=args.zipf_alpha,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            seq_len=args.seq_len,
            warmup_events=args.warmup_events,
            rnn_type=args.rnn_type,
            seed=args.seed,
            duplicate_rate=args.duplicate_rate,
            out_of_order_rate=args.out_of_order_rate,
            feedback_interval=args.feedback_interval,
            checkpoint_interval=args.checkpoint_interval,
            parity_sample_size=args.parity_sample_size,
            track_tracemalloc=not args.no_tracemalloc,
            db_path=args.db_path,
        )

    _emit_outputs(results, args)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Dataset-agnostic Adaptive LSTM benchmarks")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
