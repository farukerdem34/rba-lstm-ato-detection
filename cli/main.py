"""Unified command-line dispatcher for the Adaptive Sequential Anomaly Detection pipeline."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_COMMANDS: tuple[tuple[str, str, str], ...] = (
    ("profile", "Auto-profile datasets, inspect schemas, and list built-in presets", "cli.profile"),
    ("pipeline", "Manage registered datasets, inspect freshness, and run end-to-end pipelines", "cli.pipeline"),
    ("extract", "Extract a single entity's chronological events from any lazy source", "cli.extract"),
    ("synthetic", "Generate a realistic synthetic single-entity dataset for any profile", "cli.synthetic"),
    ("preprocess", "Run profile-driven causal feature engineering and 3D windowing", "cli.preprocess"),
    ("train", "Train the LSTM/GRU Autoencoder on normal event windows", "cli.train"),
    ("evaluate", "Evaluate supervised or unsupervised anomalies and save score plots", "cli.evaluate"),
    ("model", "List, roll back, or prune versioned model artifacts", "cli.model"),
    ("benchmark", "Run dataset-agnostic latency, per-scenario, and behavioral drift benchmarks", "cli.benchmark"),
    ("simulate", "Stream single-entity events and emit SIEM alerts (ECS / Splunk HEC)", "cli.simulate"),
    ("worker", "Run the Elasticsearch sidecar worker and FastAPI feedback service", "cli.worker"),
)


def _find_subcommand(raw_argv: Sequence[str], cmd_names: set[str]) -> str | None:
    """Return the first non-flag positional token only if it is a known subcommand."""
    for tok in raw_argv:
        if tok == "--":
            break
        if tok.startswith("-"):
            continue
        return tok if tok in cmd_names else None
    return None


def build_parser(*, load_commands: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rba-lstm",
        description="Adaptive sequential anomaly detection pipeline manager & LSTM/GRU Autoencoder CLI",
    )
    parser.add_argument("--debug", action="store_true", help="Show full traceback on unexpected errors")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, help_text, mod_path in _COMMANDS:
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        if load_commands:
            module = importlib.import_module(mod_path)
            module.add_arguments(sub)
            sub.set_defaults(handler=module.run)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    import sys

    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    debug = "--debug" in raw_argv

    cmd_names = {name for name, _, _ in _COMMANDS}
    target = _find_subcommand(raw_argv, cmd_names)
    if target is None:
        parser = build_parser(load_commands=False)
        parser.parse_args(raw_argv)
        return

    # Lazy-import only the requested subcommand so `rba-lstm worker` avoids research extras (polars/pandas).
    mod_path = next(mp for name, _, mp in _COMMANDS if name == target)
    help_text = next(ht for name, ht, _ in _COMMANDS if name == target)
    parser = argparse.ArgumentParser(
        prog="rba-lstm",
        description="Adaptive sequential anomaly detection pipeline manager & LSTM/GRU Autoencoder CLI",
    )
    parser.add_argument("--debug", action="store_true", help="Show full traceback on unexpected errors")
    subparsers = parser.add_subparsers(dest="command", required=True)
    sub = subparsers.add_parser(target, help=help_text, description=help_text)
    module = importlib.import_module(mod_path)
    module.add_arguments(sub)
    sub.set_defaults(handler=module.run)
    args = parser.parse_args(raw_argv)
    try:
        args.handler(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130) from None
    except SystemExit:
        raise
    except Exception as exc:
        if debug or getattr(args, "debug", False):
            raise
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
