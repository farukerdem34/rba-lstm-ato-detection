"""CLI subcommand for streaming single-user SIEM simulation (ECS / Splunk HEC JSONL)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

if __name__ == "__main__" and __package__ is None:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.siem import (
    InMemorySink,
    JsonlFileSink,
    ParquetReplaySource,
    SIEMSimulationEngine,
    StreamingDetector,
    SyntheticAttackFactory,
)


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--parquet",
        type=str,
        default=None,
        help="Path to single-user Parquet file (defaults to input_parquet recorded in meta.json)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="artifacts/processed",
        help="Directory containing meta.json and preprocessed artifacts",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="artifacts/model",
        help="Directory containing best_model.pt, model_config.json, and val_errors.npy",
    )
    parser.add_argument(
        "--format",
        dest="siem_format",
        choices=["ecs", "splunk"],
        default="ecs",
        help="Output SIEM JSONL schema (Elasticsearch ECS or Splunk HEC)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="-",
        help="Output JSONL file path, or '-' to write to stdout",
    )
    parser.add_argument("--sigma", type=float, default=3.0, help="Alert threshold sigma multiplier")
    parser.add_argument(
        "--scoring-mode",
        choices=["mse", "mahalanobis"],
        default="mse",
        help="Anomaly scoring mode",
    )
    parser.add_argument(
        "--decision-mode",
        choices=["sigma", "percentile"],
        default="sigma",
        help="4-tier RBA decision thresholding mode",
    )
    parser.add_argument(
        "--no-rule-escalation",
        action="store_true",
        help="Disable post-inference deterministic rule escalation",
    )
    parser.add_argument(
        "--adaptive-threshold",
        action="store_true",
        help="Enable ALLOW-only rolling adaptive thresholding",
    )
    parser.add_argument(
        "--adaptive-window",
        type=int,
        default=100,
        help="Rolling baseline window size when --adaptive-threshold is enabled (default: 100)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help="Simulated stream rate in events/sec (0 = run as fast as possible)",
    )
    parser.add_argument(
        "--inject",
        choices=["impossible_travel", "brute_force_burst", "bot_legacy_ua"],
        default=None,
        help="Optional live attack scenario to inject after warm-up",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Maximum number of events to emit",
    )
    parser.add_argument(
        "--splunk-index",
        type=str,
        default="rba_alerts",
        help="Splunk HEC index name when --format splunk is selected",
    )
    return parser


def run(args: argparse.Namespace) -> dict:
    if args.adaptive_window < 10:
        raise SystemExit("--adaptive-window must be >= 10.")

    meta_path = os.path.join(args.data_dir, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    parquet_path = args.parquet or meta.get("input_parquet")
    if not parquet_path or not os.path.isfile(parquet_path):
        raise FileNotFoundError(
            f"Parquet file not found: {parquet_path!r}. Pass --parquet explicitly."
        )

    splits = meta.get("splits") or {}
    val_end_idx = int(splits.get("val_end_idx", 0))

    detector = StreamingDetector(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        sigma=args.sigma,
        scoring_mode=args.scoring_mode,
        decision_mode=args.decision_mode,
        enable_rule_escalation=not args.no_rule_escalation,
        adaptive_threshold=args.adaptive_threshold,
        adaptive_window=args.adaptive_window,
    )
    source = ParquetReplaySource(parquet_path, val_end_idx=val_end_idx)
    mem_sink = InMemorySink()
    out_target = sys.stdout if args.output == "-" else args.output
    jsonl_sink = JsonlFileSink(
        out_target,
        siem_format=args.siem_format,
        splunk_index=args.splunk_index,
    )

    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[mem_sink, jsonl_sink])
    try:
        engine.warmup()
        if args.inject:
            factory_fn = getattr(SyntheticAttackFactory, args.inject)
            injected = factory_fn(
                user_id=source.user_id,
                last_timestamp=detector.last_timestamp,
                home_country=detector.home_country,
            )
            engine.inject(injected)

        delay_sec = (1.0 / args.speed) if args.speed and args.speed > 0 else 0.0
        emitted = engine.run_all(delay_sec=delay_sec, max_events=args.max_events)
    finally:
        jsonl_sink.close()

    tier_counts = Counter(a.tier for a in mem_sink.alerts)
    avg_ms = (
        sum(a.inference_ms for a in mem_sink.alerts) / len(mem_sink.alerts)
        if mem_sink.alerts
        else 0.0
    )
    summary = {
        "user_id": source.user_id,
        "warmup_events": engine.warmup_count,
        "emitted_events": emitted,
        "tier_counts": dict(tier_counts),
        "avg_inference_ms": round(avg_ms, 3),
        "format": args.siem_format,
        "output": args.output,
    }
    print(
        f"[SIEM Simulate] user={source.user_id} warmup={engine.warmup_count} "
        f"emitted={emitted} tiers={dict(tier_counts)} avg_latency={avg_ms:.2f}ms",
        file=sys.stderr,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream single-user login events and emit SIEM alerts (ECS / Splunk HEC)."
    )
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
