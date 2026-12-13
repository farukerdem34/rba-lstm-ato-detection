"""CLI command for SIEM latency/throughput, per-scenario eval, and drift benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.benchmark import (
    format_benchmarks_markdown,
    run_drift_study,
    run_latency_benchmark,
    run_scenario_eval,
)
from core.synthetic import SCENARIO_CHOICES


def _parse_seeds(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("At least one seed is required.")
    return tuple(int(p) for p in parts)


def _add_common_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save raw JSON results")
    parser.add_argument("--markdown-out", type=str, default=None, help="Optional path to write Markdown report")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON instead of Markdown to stdout")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="bench_action", required=True)

    p_lat = sub.add_parser("latency", help="Measure SIEM StreamingDetector latency and EPS throughput")
    p_lat.add_argument("--num-events", type=int, default=400, help="Total events in benchmark stream")
    p_lat.add_argument("--warmup-events", type=int, default=30, help="Warmup events excluded from steady-state timing")
    p_lat.add_argument("--seq-len", type=int, default=10, help="Sliding window sequence length")
    p_lat.add_argument("--hidden-dim", type=int, default=32, help="RNN hidden dimension")
    p_lat.add_argument("--num-layers", type=int, default=2, help="Number of RNN layers")
    p_lat.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm", help="RNN backbone")
    p_lat.add_argument("--seed", type=int, default=42, help="Random seed")
    p_lat.add_argument("--parquet", type=str, default=None, help="Optional real user Parquet instead of synthetic stream")
    _add_common_output_args(p_lat)

    p_scen = sub.add_parser("scenarios", help="Run per-scenario batch + SIEM evaluation breakdown")
    p_scen.add_argument("--scenarios", nargs="+", choices=SCENARIO_CHOICES, default=list(SCENARIO_CHOICES))
    p_scen.add_argument("--seeds", type=_parse_seeds, default=(42, 100, 202), help="Comma-separated seeds")
    p_scen.add_argument("--num-logins", type=int, default=300, help="Synthetic logins per run")
    p_scen.add_argument("--seq-len", type=int, default=10, help="Sliding window length")
    p_scen.add_argument("--epochs", type=int, default=20, help="Batch training epochs per run")
    p_scen.add_argument("--hidden-dim", type=int, default=32, help="RNN hidden dimension")
    p_scen.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm", help="RNN backbone")
    p_scen.add_argument("--sigma", type=float, default=3.0, help="Anomaly threshold sigma")
    _add_common_output_args(p_scen)

    p_drift = sub.add_parser("drift", help="Run sudden and gradual behavioral drift study (static vs adaptive)")
    p_drift.add_argument("--seeds", type=_parse_seeds, default=(42, 100, 202), help="Comma-separated seeds")
    p_drift.add_argument("--n-pre", type=int, default=120, help="Normal logins before drift onset")
    p_drift.add_argument("--n-post", type=int, default=150, help="Drifted normal logins before final ATO")
    p_drift.add_argument("--adaptive-window", type=int, default=60, help="Adaptive rolling baseline window")
    p_drift.add_argument("--sigma", type=float, default=3.0, help="Anomaly threshold sigma")
    _add_common_output_args(p_drift)

    p_all = sub.add_parser("all", help="Run latency, per-scenario eval, and drift study together")
    p_all.add_argument("--seeds", type=_parse_seeds, default=(42, 100, 202), help="Comma-separated seeds")
    p_all.add_argument("--num-events", type=int, default=400, help="Events for latency benchmark")
    p_all.add_argument("--epochs", type=int, default=20, help="Batch training epochs for scenario eval")
    p_all.add_argument("--sigma", type=float, default=3.0, help="Anomaly threshold sigma")
    _add_common_output_args(p_all)


def _emit_outputs(results: dict, args: argparse.Namespace) -> None:
    md = format_benchmarks_markdown(results)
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
    action = args.bench_action
    results: dict = {}
    if action == "latency":
        results["latency"] = run_latency_benchmark(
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
            scenarios=tuple(args.scenarios),
            seeds=args.seeds,
            num_logins=args.num_logins,
            seq_len=args.seq_len,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            rnn_type=args.rnn_type,
            sigma=args.sigma,
        )
    elif action == "drift":
        results["drift"] = run_drift_study(
            seeds=args.seeds,
            n_pre=args.n_pre,
            n_post=args.n_post,
            adaptive_window=args.adaptive_window,
            sigma=args.sigma,
        )
    elif action == "all":
        results["latency"] = run_latency_benchmark(num_events=args.num_events)
        results["scenarios"] = run_scenario_eval(
            seeds=args.seeds, epochs=args.epochs, sigma=args.sigma
        )
        results["drift"] = run_drift_study(seeds=args.seeds, sigma=args.sigma)

    _emit_outputs(results, args)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run RBA-LSTM production benchmarks")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
