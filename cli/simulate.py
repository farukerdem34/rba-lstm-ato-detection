"""CLI command for profile-driven online-learning SIEM simulation (ECS / Splunk HEC JSONL)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli._profile import resolve_cli_profile
from core.siem import run_siem_simulation
from core.synthetic import SCENARIO_CHOICES


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--parquet", type=str, required=True, help="Single-entity Parquet file to stream")
    parser.add_argument("--profile", type=str, default=None, help="profile.json path, preset name, or dataset ID")
    parser.add_argument("--siem-dir", type=str, default=None, help="Optional directory for siem_meta.json")
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--warmup-events", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--format", dest="siem_format", choices=["ecs", "splunk"], default="ecs")
    parser.add_argument("--output", type=str, default="-", help="Output JSONL path or '-' for stdout")
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument("--scoring-mode", choices=["mse", "mahalanobis"], default="mse")
    parser.add_argument("--decision-mode", choices=["sigma", "percentile"], default="sigma")
    parser.add_argument("--no-rule-escalation", action="store_true")
    parser.add_argument("--adaptive-threshold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--adaptive-window", type=int, default=100)
    parser.add_argument("--threshold-clamp-min", type=float, default=0.5)
    parser.add_argument("--threshold-clamp-max", type=float, default=3.0)
    parser.add_argument("--fn-ttl", type=int, default=20)
    parser.add_argument("--feedback-lr-scale", type=float, default=0.5)
    parser.add_argument("--speed", type=float, default=0.0)
    parser.add_argument("--inject", choices=SCENARIO_CHOICES, default=None)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--splunk-index", type=str, default="anomaly_alerts")
    parser.add_argument("--artifacts-root", type=str, default="artifacts")
    return parser


def run(args: argparse.Namespace) -> dict:
    profile = resolve_cli_profile(args.profile, source=args.parquet, root_dir=args.artifacts_root)
    summary = run_siem_simulation(
        args.parquet,
        profile,
        siem_dir=args.siem_dir,
        seq_len=args.seq_len,
        warmup_events=args.warmup_events,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        rnn_type=args.rnn_type,
        lr=args.lr,
        seed=args.seed,
        siem_format=args.siem_format,
        output=args.output,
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
        f"[SIEM Simulate] dataset={summary['dataset_id']} entity={summary['entity_id']} "
        f"emitted={summary['emitted_events']} train_steps={summary['train_steps']} "
        f"tiers={summary['tier_counts']} avg_latency={summary['avg_inference_ms']:.2f}ms",
        file=sys.stderr,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Profile-driven online-learning SIEM stream replay")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
