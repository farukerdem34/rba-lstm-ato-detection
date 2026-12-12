"""CLI command for generating a realistic synthetic single-user RBA Parquet dataset."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.synthetic import (
    SCENARIO_CHOICES,
    SYNTHESIZER_CHOICES,
    generate_synthetic_user,
    load_sdv_report,
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--user-id", type=int, default=None, help="Synthetic User ID (derived from seed if omitted)")
    parser.add_argument("--num-logins", type=int, default=400, help="Total number of sessions to generate (minimum 100)")
    parser.add_argument("--ato-position", type=float, default=0.75, help="ATO event position along the timeline (0.4 - 0.9)")
    parser.add_argument(
        "--scenario",
        type=str,
        default="impossible_travel",
        choices=SCENARIO_CHOICES,
        help="ATO attack scenario",
    )
    parser.add_argument(
        "--synthesizer",
        type=str,
        default="gaussian_copula",
        choices=SYNTHESIZER_CHOICES,
        help="SDV synthesizer model (default: gaussian_copula)",
    )
    parser.add_argument(
        "--reference-parquet",
        type=str,
        default=None,
        help="Optional real user Parquet file to learn normal behavior distribution from",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Training epochs for CTGAN / TVAE / PAR synthesizers",
    )
    parser.add_argument(
        "--no-evaluate",
        action="store_true",
        help="Skip SDV QualityReport and DiagnosticReport evaluation",
    )
    parser.add_argument("--noise-level", type=float, default=0.05, help="Natural variability ratio in normal behavior (0.0 - 0.25)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for the generated Parquet file")


def run(args: argparse.Namespace) -> None:
    df, output_path = generate_synthetic_user(
        user_id=args.user_id,
        num_logins=args.num_logins,
        ato_position=args.ato_position,
        scenario=args.scenario,
        noise_level=args.noise_level,
        seed=args.seed,
        output_dir=args.output_dir,
        synthesizer=args.synthesizer,
        reference_parquet=args.reference_parquet,
        epochs=args.epochs,
        evaluate=not args.no_evaluate,
    )
    print(
        f"Generated synthetic user dataset ({df.height} rows, model={args.synthesizer}, "
        f"scenario={args.scenario}) -> {output_path}"
    )
    report = load_sdv_report(output_path)
    if report and "overall_quality_pct" in report:
        print(
            f"SDV Quality Report       : Overall={report['overall_quality_pct']:.1f}% | "
            f"Column Shapes={report['column_shapes_pct']:.1f}% | "
            f"Pair Trends={report['column_pair_trends_pct']:.1f}% | "
            f"Diagnostic Validity={report['diagnostic_pct']:.1f}%"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a realistic synthetic single-user dataset for RBA-LSTM")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
