"""CLI subcommand for from-scratch online-learning SIEM simulation (ECS / Splunk HEC JSONL)."""

from __future__ import annotations

import argparse
import sys

if __name__ == "__main__" and __package__ is None:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.siem import run_siem_simulation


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
        "--threshold-clamp-min",
        type=float,
        default=0.5,
        help="Lower adaptive threshold multiplier relative to static post-warmup anchor (default: 0.5)",
    )
    parser.add_argument(
        "--threshold-clamp-max",
        type=float,
        default=3.0,
        help="Upper adaptive threshold multiplier relative to static post-warmup anchor (default: 3.0)",
    )
    parser.add_argument(
        "--fn-ttl",
        type=int,
        default=20,
        help="Normal online steps before an analyst-tagged FN margin window expires (default: 20)",
    )
    parser.add_argument(
        "--feedback-lr-scale",
        type=float,
        default=0.5,
        help="Learning rate multiplier applied during SOC analyst feedback updates (default: 0.5)",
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
    if args.threshold_clamp_min <= 0.0 or args.threshold_clamp_max < args.threshold_clamp_min:
        raise SystemExit("--threshold-clamp-min must be > 0 and <= --threshold-clamp-max.")
    if args.fn_ttl < 0:
        raise SystemExit("--fn-ttl must be >= 0.")
    if args.feedback_lr_scale <= 0.0:
        raise SystemExit("--feedback-lr-scale must be > 0.")

    summary = run_siem_simulation(
        args.parquet,
        siem_dir=args.siem_dir,
        seq_len=args.seq_len,
        warmup_events=args.warmup_events,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        rnn_type=args.rnn_type,
        lr=args.lr,
        seed=args.seed,
        siem_format=args.siem_format,
        output=sys.stdout if args.output == "-" else args.output,
        sigma=args.sigma,
        scoring_mode=args.scoring_mode,
        decision_mode=args.decision_mode,
        enable_rule_escalation=not args.no_rule_escalation,
        adaptive_threshold=args.adaptive_threshold,
        adaptive_window=args.adaptive_window,
        threshold_clamp_min=args.threshold_clamp_min,
        threshold_clamp_max=args.threshold_clamp_max,
        fn_ttl=args.fn_ttl,
        feedback_lr_scale=args.feedback_lr_scale,
        speed=args.speed,
        inject=args.inject,
        max_events=args.max_events,
        splunk_index=args.splunk_index,
    )
    summary["output"] = args.output
    print(
        f"[SIEM Simulate] user={summary['user_id']} emitted={summary['emitted_events']} "
        f"train_steps={summary['train_steps']} tiers={summary['tier_counts']} "
        f"avg_latency={summary['avg_inference_ms']:.2f}ms",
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
