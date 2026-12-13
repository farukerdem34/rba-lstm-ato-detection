"""CLI subcommand for from-scratch online-learning SIEM simulation (ECS / Splunk HEC JSONL)."""

from __future__ import annotations

import argparse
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
    preprocess_siem_stream,
)


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--parquet",
        type=str,
        required=True,
        help="Path to single-user Parquet file to preprocess and stream from scratch",
    )
    parser.add_argument(
        "--siem-dir",
        type=str,
        default=None,
        help="Optional directory to persist SIEM-only siem_meta.json (isolated from Model Studio)",
    )
    parser.add_argument("--seq-len", type=int, default=10, help="Sliding window sequence length")
    parser.add_argument(
        "--warmup-events",
        type=int,
        default=30,
        help="Initial events used to fit SIEM scaler/vocab and warm up online model weights",
    )
    parser.add_argument("--hidden-dim", type=int, default=32, help="LSTM/GRU hidden dimension")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of recurrent layers")
    parser.add_argument(
        "--rnn-type",
        choices=["lstm", "gru"],
        default="lstm",
        help="Recurrent backbone type",
    )
    parser.add_argument("--lr", type=float, default=0.005, help="Online Adam learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for fresh model init")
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
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable ALLOW-only rolling adaptive thresholding (default: enabled)",
    )
    parser.add_argument(
        "--adaptive-window",
        type=int,
        default=100,
        help="Rolling baseline window size when adaptive thresholding is enabled (default: 100)",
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
        help="Optional live attack scenario to inject into the stream",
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
    if not os.path.isfile(args.parquet):
        raise FileNotFoundError(f"Parquet file not found: {args.parquet!r}.")

    siem_meta = preprocess_siem_stream(
        args.parquet,
        output_dir=args.siem_dir,
        seq_len=args.seq_len,
        warmup_events=args.warmup_events,
    )

    detector = StreamingDetector(
        siem_meta,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        rnn_type=args.rnn_type,
        lr=args.lr,
        seed=args.seed,
        sigma=args.sigma,
        scoring_mode=args.scoring_mode,
        decision_mode=args.decision_mode,
        enable_rule_escalation=not args.no_rule_escalation,
        adaptive_threshold=args.adaptive_threshold,
        adaptive_window=args.adaptive_window,
    )
    source = ParquetReplaySource(args.parquet, replay_all=True)
    mem_sink = InMemorySink()
    out_target = sys.stdout if args.output == "-" else args.output
    jsonl_sink = JsonlFileSink(
        out_target,
        siem_format=args.siem_format,
        splunk_index=args.splunk_index,
    )

    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[mem_sink, jsonl_sink])
    try:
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
        "warmup_events": detector.warmup_events,
        "train_steps": detector.train_steps,
        "emitted_events": emitted,
        "tier_counts": dict(tier_counts),
        "avg_inference_ms": round(avg_ms, 3),
        "format": args.siem_format,
        "output": args.output,
    }
    print(
        f"[SIEM Simulate] user={source.user_id} emitted={emitted} "
        f"train_steps={detector.train_steps} tiers={dict(tier_counts)} avg_latency={avg_ms:.2f}ms",
        file=sys.stderr,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream single-user login events, train RBA-LSTM online from scratch, and emit SIEM alerts."
    )
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
