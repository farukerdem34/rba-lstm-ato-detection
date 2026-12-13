"""CLI command for managing versioned model artifacts (list, rollback, prune)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.registry import (
    VersionCompatibilityError,
    list_versions,
    prune_versions,
    rollback_model,
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="model_action", required=True)

    p_list = sub.add_parser("list", help="List registered model versions")
    p_list.add_argument("--model-dir", type=str, default="artifacts/model", help="Model artifacts directory")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_rb = sub.add_parser("rollback", help="Roll back active model to a previous or specified version")
    p_rb.add_argument("--model-dir", type=str, default="artifacts/model", help="Model artifacts directory")
    p_rb.add_argument("--version", type=str, default=None, help="Target version ID (defaults to previous version)")
    p_rb.add_argument("--data-dir", type=str, default=None, help="Optional processed data dir for schema compatibility check")
    p_rb.add_argument("--force", action="store_true", help="Proceed even if dataset schema hash differs")

    p_prune = sub.add_parser("prune", help="Delete older model versions while preserving the active version")
    p_prune.add_argument("--model-dir", type=str, default="artifacts/model", help="Model artifacts directory")
    p_prune.add_argument("--keep-last", type=int, default=5, help="Number of most recent versions to retain")


def run(args: argparse.Namespace) -> None:
    action = args.model_action
    if action == "list":
        versions = list_versions(args.model_dir)
        if args.as_json:
            print(json.dumps(versions, indent=2))
            return
        if not versions:
            print(f"No registered model versions in {args.model_dir}.")
            return
        print(f"{'ACTIVE':<7} {'VERSION':<24} {'VAL_MSE':<10} {'RNN':<6} {'H':<4} {'SCHEMA':<13} {'CREATED_AT'}")
        for v in versions:
            mark = "*" if v.get("is_active") else ""
            val = v.get("best_val_loss")
            val_s = f"{val:.5f}" if isinstance(val, (int, float)) else "-"
            print(
                f"{mark:<7} {v.get('version_id', '-'):<24} {val_s:<10} "
                f"{str(v.get('rnn_type', '-')):<6} {str(v.get('hidden_dim', '-')):<4} "
                f"{str(v.get('data_meta_hash') or '-'):<13} {v.get('created_at', '-')}"
            )
    elif action == "rollback":
        try:
            activated = rollback_model(
                args.model_dir,
                version_id=args.version,
                data_dir=args.data_dir,
                force=args.force,
            )
        except (ValueError, FileNotFoundError, VersionCompatibilityError) as exc:
            print(f"Rollback failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(
            f"Active model rolled back to {activated['version_id']} "
            f"(val MSE={activated.get('best_val_loss')}) in {args.model_dir}"
        )
    elif action == "prune":
        pruned = prune_versions(args.model_dir, keep_last=args.keep_last)
        if not pruned:
            print(f"Nothing to prune in {args.model_dir}.")
        else:
            print(f"Pruned {len(pruned)} version(s): {', '.join(pruned)}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Manage versioned RBA-LSTM model artifacts")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
