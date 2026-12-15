"""CLI command for auto-profiling datasets, listing presets, and saving DatasetProfiles."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pipeline import PipelineManager
from core.presets import get_preset, list_presets
from core.profiler import AutoProfiler
from core.schema import slugify_name


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="profile_action", required=True)

    p_presets = sub.add_parser("presets", help="List built-in DatasetProfile presets")
    p_presets.add_argument("--show", type=str, default=None, help="Print full JSON of a named preset")

    p_inspect = sub.add_parser("inspect", help="Auto-profile a CSV, Parquet, JSONL, or glob source")
    p_inspect.add_argument("--source", type=str, required=True, help="Local path or glob pattern")
    p_inspect.add_argument("--dataset-id", type=str, default=None, help="Override profile_id")
    p_inspect.add_argument("--name", type=str, default=None, help="Human-readable dataset name")
    p_inspect.add_argument("--timestamp-col", type=str, default=None, help="Explicit timestamp column")
    p_inspect.add_argument("--entity-col", type=str, default=None, help="Explicit entity ID column")
    p_inspect.add_argument("--label-col", type=str, default=None, help="Explicit binary label column")
    p_inspect.add_argument("--sample-rows", type=int, default=5000, help="Rows to sample for profiling")
    p_inspect.add_argument("--save", type=str, default=None, help="Optional path to save profile.json")
    p_inspect.add_argument("--register", action="store_true", help="Also register in PipelineManager workspace")
    p_inspect.add_argument("--artifacts-root", type=str, default="artifacts", help="Workspace root directory")


def run(args: argparse.Namespace) -> None:
    if args.profile_action == "presets":
        if args.show:
            print(json.dumps(get_preset(args.show).to_dict(), indent=2, ensure_ascii=False))
        else:
            for name in list_presets():
                prof = get_preset(name)
                print(
                    f"- {name:14s} | ts={prof.timestamp_col} | entity={prof.entity_col} "
                    f"| label={prof.label_col} | packs={','.join(prof.active_semantic_packs()) or 'generic'}"
                )
        return

    prof = AutoProfiler().profile_source(
        args.source,
        sample_rows=args.sample_rows,
        profile_id=slugify_name(args.dataset_id) if args.dataset_id else None,
        name=args.name,
        timestamp_col=args.timestamp_col,
        entity_col=args.entity_col,
        label_col=args.label_col,
    )
    if args.save:
        prof.save(args.save)
        print(f"Saved DatasetProfile -> {args.save}")
    if args.register:
        mgr = PipelineManager(root_dir=args.artifacts_root)
        mgr.save_profile(prof)
        print(f"Registered dataset '{prof.profile_id}' in {args.artifacts_root}")

    print(json.dumps(prof.to_dict(), indent=2, ensure_ascii=False))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect and manage DatasetProfiles")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
