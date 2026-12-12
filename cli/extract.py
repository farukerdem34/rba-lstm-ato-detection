"""CLI command for extracting a single user's sessions from the raw RBA CSV."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.extract import extract_user_sessions, list_candidate_users, resolve_csv_path


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=str, default="dasgroup/rba-dataset", help="Kaggle dataset identifier")
    parser.add_argument("--csv-name", type=str, default="rba-dataset.csv", help="CSV file name inside the dataset")
    parser.add_argument("--csv-path", type=str, default=None, help="Local RBA CSV path (skips Kaggle download if provided)")
    parser.add_argument("--min-logins", type=int, default=100, help="Minimum number of sessions per candidate user")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top active candidate users to list")
    parser.add_argument("--user-id", type=int, default=None, help="Target User ID (defaults to top active candidate if omitted)")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for the extracted Parquet file")


def run(args: argparse.Namespace) -> None:
    csv_path = resolve_csv_path(args.csv_path, args.dataset, args.csv_name)

    if args.user_id is None:
        top_users = list_candidate_users(csv_path, min_logins=args.min_logins, top_k=args.top_k)
        if top_users.is_empty():
            raise SystemExit(
                f"No candidate users found with at least {args.min_logins} sessions and an ATO event."
            )
        print("Candidate Users:")
        print(top_users)
        target_user_id = int(top_users[0, 0])
    else:
        target_user_id = args.user_id

    user_df, output_path = extract_user_sessions(csv_path, target_user_id, output_dir=args.output_dir)
    print(f"\nSaved user {target_user_id} ({user_df.height} rows) -> {output_path}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract a single user's sessions from the RBA dataset")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
