"""Unified command-line dispatcher for the Adaptive Sequential Anomaly Detection pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli import (
    benchmark,
    evaluate,
    extract,
    model,
    pipeline,
    preprocess,
    profile,
    simulate,
    synthetic,
    train,
    worker,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rba-lstm",
        description="Adaptive sequential anomaly detection pipeline manager & LSTM/GRU Autoencoder CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    commands = [
        ("profile", "Auto-profile datasets, inspect schemas, and list built-in presets", profile),
        ("pipeline", "Manage registered datasets, inspect freshness, and run end-to-end pipelines", pipeline),
        ("extract", "Extract a single entity's chronological events from any lazy source", extract),
        ("synthetic", "Generate a realistic synthetic single-entity dataset for any profile", synthetic),
        ("preprocess", "Run profile-driven causal feature engineering and 3D windowing", preprocess),
        ("train", "Train the LSTM/GRU Autoencoder on normal event windows", train),
        ("evaluate", "Evaluate supervised or unsupervised anomalies and save score plots", evaluate),
        ("model", "List, roll back, or prune versioned model artifacts", model),
        ("benchmark", "Run dataset-agnostic latency, per-scenario, and behavioral drift benchmarks", benchmark),
        ("simulate", "Stream single-entity events and emit SIEM alerts (ECS / Splunk HEC)", simulate),
        ("worker", "Run the Elasticsearch sidecar worker and FastAPI feedback service", worker),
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
