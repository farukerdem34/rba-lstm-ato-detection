"""CLI command for causal feature engineering, chronological splitting, and 3D windowing."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.preprocess import run_preprocessing


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-parquet", type=str, required=True, help="Path to the input user Parquet file")
    parser.add_argument("--output-dir", type=str, default="artifacts/processed", help="Output directory for processed tensors")
    parser.add_argument("--seq-len", type=int, default=10, help="Sliding window sequence length")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio on pre-ATO normal sessions")
    parser.add_argument("--test-buffer", type=int, default=30, help="Number of normal sessions reserved before the first ATO for Test")
    parser.add_argument("--fail-window", type=int, default=5, help="Rolling window size for recent failed login rate")
    parser.add_argument("--fast-switch-sec", type=int, default=7200, help="Fast country switch threshold in seconds")


def run(args: argparse.Namespace) -> None:
    meta = run_preprocessing(
        input_parquet=args.input_parquet,
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        train_ratio=args.train_ratio,
        test_buffer=args.test_buffer,
        fail_window=args.fail_window,
        fast_switch_sec=args.fast_switch_sec,
    )
    wc = meta["window_counts"]
    print(f"Preprocessing complete -> {args.output_dir}")
    print(f"Train: {wc['train']} | Val: {wc['val']} | Test: {wc['test']} windows")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Single-user preprocessing and 3D window generation")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
