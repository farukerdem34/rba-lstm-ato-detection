"""CLI command for profile-driven synthetic single-entity dataset generation (heuristic or SDV)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli._profile import resolve_cli_profile
from core.sdv_engine import SYNTHESIZER_CHOICES
from core.synthetic import SCENARIO_CHOICES, generate_synthetic_entity


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", type=str, default="rba_dataset", help="profile.json path, preset name, or dataset ID")
    parser.add_argument("--entity-id", type=str, default="synth_entity_01", help="Synthetic entity ID")
    parser.add_argument("--num-events", type=int, default=300, help="Total events to generate")
    parser.add_argument("--scenario", type=str, default=None, choices=SCENARIO_CHOICES, help="Injected anomaly scenario")
    parser.add_argument("--synthesizer", type=str, default="heuristic", choices=SYNTHESIZER_CHOICES)
    parser.add_argument("--reference-parquet", type=str, default=None, help="Optional reference Parquet for SDV")
    parser.add_argument("--epochs", type=int, default=40, help="SDV training epochs for CTGAN/TVAE/PAR")
    parser.add_argument("--no-evaluate", action="store_true", help="Skip SDV quality/diagnostic evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--artifacts-root", type=str, default="artifacts")


def run(args: argparse.Namespace) -> None:
    profile = resolve_cli_profile(args.profile, source=args.reference_parquet, root_dir=args.artifacts_root)
    df, output_path, report = generate_synthetic_entity(
        profile,
        num_events=args.num_events,
        scenario=args.scenario,
        entity_id=args.entity_id,
        seed=args.seed,
        output_dir=args.output_dir,
        synthesizer=args.synthesizer,
        reference_parquet=args.reference_parquet,
        sdv_epochs=args.epochs,
        evaluate_sdv=not args.no_evaluate,
    )
    print(
        f"Generated synthetic entity dataset (profile={profile.profile_id}, rows={df.height}, "
        f"synthesizer={args.synthesizer}) -> {output_path}"
    )
    if report and "overall_quality_pct" in report:
        print(
            f"SDV Quality Report : Overall={report['overall_quality_pct']:.1f}% | "
            f"Shapes={report['column_shapes_pct']:.1f}% | "
            f"Pair Trends={report['column_pair_trends_pct']:.1f}% | "
            f"Diagnostic={report['diagnostic_pct']:.1f}%"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic single-entity dataset for any DatasetProfile")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
