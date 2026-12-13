"""Unified command-line dispatcher for the RBA-LSTM pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli import benchmark, evaluate, extract, model, preprocess, simulate, synthetic, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rba-lstm",
        description="RBA-LSTM behavioral Account Takeover detection CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    commands = [
        ("extract", "Extract single-user sessions from the RBA CSV", extract),
        ("synthetic", "Generate a realistic synthetic single-user dataset", synthetic),
        ("preprocess", "Run causal feature engineering and 3D windowing", preprocess),
        ("train", "Train the LSTM-Autoencoder on normal login windows", train),
        ("evaluate", "Evaluate test-set anomalies and save score plots", evaluate),
        ("model", "List, roll back, or prune versioned model artifacts", model),
        ("benchmark", "Run SIEM latency, per-scenario eval, and behavioral drift benchmarks", benchmark),
        ("simulate", "Stream single-user events and emit SIEM alerts (ECS / Splunk HEC)", simulate),
    ]
    for name, help_text, module in commands:
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        module.add_arguments(sub)
        sub.set_defaults(handler=module.run)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
