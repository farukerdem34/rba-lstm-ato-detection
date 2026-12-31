"""CLI command for profile-driven causal feature engineering and 3D windowing."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli._common import add_artifacts_root_arg
from cli._profile import resolve_cli_profile
from core.preprocess import run_preprocessing


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input-parquet",
        "--parquet",
        dest="input_parquet",
        type=str,
        required=True,
        help="Path to single-entity Parquet file",
    )
    parser.add_argument("--profile", type=str, default=None, help="profile.json path, preset name, or dataset ID")
    parser.add_argument("--output-dir", type=str, default="artifacts/processed", help="Output directory for tensors")
    parser.add_argument("--seq-len", type=int, default=10, help="Sliding window sequence length")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--test-buffer", type=int, default=30, help="Normal buffer size for Test windows")
    parser.add_argument("--fail-window", type=int, default=5, help="Rolling failure-rate window (when outcome role exists)")
    parser.add_argument("--fast-switch-sec", type=int, default=7200, help="Fast country-switch threshold in seconds")
    add_artifacts_root_arg(parser)


def run(args: argparse.Namespace) -> None:
    profile = resolve_cli_profile(args.profile, source=args.input_parquet, root_dir=args.artifacts_root)
    meta = run_preprocessing(
        input_parquet=args.input_parquet,
        profile=profile,
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        train_ratio=args.train_ratio,
        test_buffer=args.test_buffer,
        fail_window=args.fail_window,
        fast_switch_sec=args.fast_switch_sec,
    )
    wc = meta["window_counts"]
    print(f"Preprocessing complete (profile={profile.profile_id}) -> {args.output_dir}")
    print(f"Strategy: {meta['splits']['strategy']} | Train: {wc['train']} | Val: {wc['val']} | Test: {wc['test']}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Profile-driven causal preprocessing and 3D windowing")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
