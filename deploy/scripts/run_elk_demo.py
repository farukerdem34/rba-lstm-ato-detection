"""One-shot orchestrator running all 4 ELK demo steps in sequence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _elk_common import REPO_ROOT, add_kibana_auth_args, resolve_connection  # noqa: E402
from analyze_results import analyze_results  # noqa: E402
from run_demo_detection import run_demo_detection  # noqa: E402
from seed_sample_events import seed_sample_events  # noqa: E402
from setup_elasticsearch import setup_elasticsearch  # noqa: E402
from setup_kibana import setup_kibana  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full 4-step rba_lstm ELK demo (setup -> seed -> detect -> analyze)"
    )
    add_kibana_auth_args(parser)
    parser.add_argument("--source-index", default="rba-lstm-demo-auth")
    parser.add_argument("--alert-index", default="rba-lstm-alerts")
    parser.add_argument("--state-db", default="artifacts/rba_lstm_demo_state.db")
    parser.add_argument("--users", type=int, default=3)
    parser.add_argument("--events-per-user", type=int, default=35)
    parser.add_argument("--scenario", default="impossible_travel")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rnn-type", choices=("lstm", "gru"), default="lstm")
    parser.add_argument("--scoring-mode", choices=("mse", "mahalanobis"), default="mse")
    parser.add_argument("--no-rule-escalation", action="store_true")
    parser.add_argument("--no-adaptive-threshold", action="store_true")
    parser.add_argument("--skip-kibana", action="store_true", help="Skip Kibana saved objects and rule setup")
    parser.add_argument("--skip-seed", action="store_true", help="Skip seeding demo events")
    parser.add_argument("--keep-state", action="store_true", help="Do not reset demo SQLite state DB before scoring")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--json", action="store_true", help="Emit analysis summary as JSON")
    parser.add_argument("--dry-run", action="store_true", help="Validate artifacts and print each step without connecting")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    default_env = REPO_ROOT / "elastic" / "elastic-start-local" / ".env"
    if not getattr(args, "env_file", None) and default_env.exists():
        args.env_file = str(default_env)
    conn = resolve_connection(args)

    print("=== [1/4] Prepare Elasticsearch ===")
    setup_elasticsearch(conn=conn, dry_run=args.dry_run)

    if not args.skip_kibana:
        print("\n=== [1/4] Prepare Kibana (Data View, Discover, Dashboard, Detection Rule) ===")
        setup_kibana(conn=conn, dry_run=args.dry_run)

    if not args.skip_seed:
        print("\n=== [2/4] Ingest Demo Events ===")
        seed_sample_events(
            conn=conn,
            index=args.source_index,
            users=args.users,
            events_per_user=args.events_per_user,
            scenario=args.scenario,
            seed=args.seed,
            dry_run=args.dry_run,
        )

    print("\n=== [3/4] Run Anomaly Detection ===")
    run_demo_detection(
        conn=conn,
        source_index=args.source_index,
        alert_index=args.alert_index,
        state_db=args.state_db,
        reset_state=not args.keep_state,
        ensure_template=False,  # already handled in Step 1
        rnn_type=args.rnn_type,
        scoring_mode=args.scoring_mode,
        enable_rule_escalation=not args.no_rule_escalation,
        adaptive_threshold=not args.no_adaptive_threshold,
        dry_run=args.dry_run,
    )

    print("\n=== [4/4] Analyze Final Results ===")
    analyze_results(
        conn=conn,
        alert_index=args.alert_index,
        top_n=args.top,
        as_json=args.json,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
