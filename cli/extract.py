"""CLI command for profile-driven single-entity extraction from any lazy data source."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli._profile import resolve_cli_profile
from core.extract import extract_entity_events, list_candidate_entities


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", type=str, required=True, help="Local CSV/Parquet/JSONL path or glob")
    parser.add_argument("--profile", type=str, default=None, help="profile.json path, preset name, or dataset ID")
    parser.add_argument("--entity-id", type=str, default=None, help="Target entity ID (defaults to top candidate)")
    parser.add_argument("--min-events", type=int, default=100, help="Minimum events per candidate entity")
    parser.add_argument("--top-k", type=int, default=10, help="Number of candidate entities to list")
    parser.add_argument("--require-positive-label", action="store_true", help="Filter candidates to those with label==1")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for extracted Parquet")
    parser.add_argument("--artifacts-root", type=str, default="artifacts")


def run(args: argparse.Namespace) -> None:
    profile = resolve_cli_profile(args.profile, source=args.source, root_dir=args.artifacts_root)
    target_entity = args.entity_id
    if target_entity is None and profile.entity_col is not None:
        top = list_candidate_entities(
            args.source,
            profile,
            min_events=args.min_events,
            top_k=args.top_k,
            require_positive_label=args.require_positive_label,
        )
        if top.is_empty():
            raise SystemExit(f"No candidate entities found with >= {args.min_events} events.")
        print("Candidate Entities:")
        print(top)
        target_entity = str(top["entity_id"][0])

    df, output_path = extract_entity_events(
        args.source,
        profile,
        entity_id=target_entity,
        output_dir=args.output_dir,
    )
    print(f"\nSaved entity {target_entity!r} ({df.height} rows) -> {output_path}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract a single entity's chronological events")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
