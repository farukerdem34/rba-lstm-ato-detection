"""Step 3: Run SIEMWorker detection against an Elasticsearch demo source index."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _elk_common import add_es_auth_args, ensure_repo_on_path, resolve_connection  # noqa: E402


def _remove_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-shm", "-wal"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()


def run_demo_detection(
    *,
    conn: Any,
    source_index: str = "rba-lstm-demo-auth",
    alert_index: str = "rba-lstm-alerts",
    state_db: str = "artifacts/rba_lstm_demo_state.db",
    reset_state: bool = False,
    ensure_template: bool = True,
    min_tier: str = "ALLOW",
    warmup_events: int = 30,
    seq_len: int = 10,
    rnn_type: str = "lstm",
    scoring_mode: str = "mse",
    enable_rule_escalation: bool = True,
    adaptive_threshold: bool = True,
    batch_size: int = 500,
    continuous: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    ensure_repo_on_path()
    from core.siem.config import WorkerConfig

    cfg = WorkerConfig.from_dict(
        {
            "elastic": {
                "url": conn.es_url,
                "api_key": conn.api_key,
                "username": conn.username,
                "password": conn.password,
                "verify_certs": conn.verify_certs,
                "source_index": source_index,
                "alert_index": alert_index,
                "batch_size": batch_size,
                "min_alert_tier": min_tier,
            },
            "state": {
                "db_path": state_db,
            },
            "detector": {
                "seq_len": seq_len,
                "warmup_events": warmup_events,
                "rnn_type": rnn_type,
                "scoring_mode": scoring_mode,
                "enable_rule_escalation": enable_rule_escalation,
                "adaptive_threshold": adaptive_threshold,
            },
            "api": {
                "enabled": False,
            },
        }
    )

    if dry_run:
        print(
            f"[dry-run] Would run SIEMWorker ({'continuous' if continuous else 'once'}) "
            f"from {source_index} -> {alert_index} (state_db={state_db}, reset_state={reset_state}, "
            f"rnn={rnn_type}, scoring={scoring_mode}, warmup={warmup_events}, seq_len={seq_len}, min_tier={min_tier})."
        )
        return {
            "dry_run": True,
            "source_index": source_index,
            "alert_index": alert_index,
            "state_db": state_db,
        }

    if reset_state:
        _remove_sqlite_files(Path(state_db))
        print(f"Reset state DB: {state_db}")

    from core.siem.worker import SIEMWorker

    worker = SIEMWorker(cfg)
    try:
        if ensure_template and hasattr(worker.sink, "ensure_index_template"):
            worker.sink.ensure_ilm_policy()
            worker.sink.ensure_index_template()

        if continuous:
            stop_event = threading.Event()
            prev_handlers: dict[int, Any] = {}
            is_main = threading.current_thread() is threading.main_thread()

            def _handle_sig(_signum: int, _frame: object) -> None:
                stop_event.set()

            if is_main:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _handle_sig)

            try:
                print(f"Starting continuous SIEMWorker: {source_index} -> {alert_index} (Ctrl+C to stop)")
                worker.run_forever(stop_event=stop_event)
            finally:
                for sig, prev in prev_handlers.items():
                    signal.signal(sig, prev)
            return {"mode": "continuous"}

        res = worker.run_once()
        print(
            f"Detection complete: Processed={res['processed']} "
            f"Emitted={res['emitted']} Duplicates={res['duplicates_skipped']} "
            f"-> {alert_index}"
        )
        return res
    finally:
        worker.shutdown()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run rba_lstm SIEMWorker detection against Elasticsearch")
    add_es_auth_args(parser)
    parser.add_argument("--source-index", default="rba-lstm-demo-auth")
    parser.add_argument("--alert-index", default="rba-lstm-alerts")
    parser.add_argument("--state-db", default="artifacts/rba_lstm_demo_state.db")
    parser.add_argument("--reset-state", action="store_true", help="Delete state/cursor DB before scoring")
    parser.add_argument("--no-ensure-template", action="store_true", help="Skip ILM/template provisioning check")
    parser.add_argument("--min-tier", choices=("ALLOW", "MFA", "ALERT", "BLOCK"), default="ALLOW")
    parser.add_argument("--warmup-events", type=int, default=30)
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--rnn-type", choices=("lstm", "gru"), default="lstm")
    parser.add_argument("--scoring-mode", choices=("mse", "mahalanobis"), default="mse")
    parser.add_argument("--no-rule-escalation", action="store_true", help="Disable post-inference semantic rules")
    parser.add_argument("--no-adaptive-threshold", action="store_true", help="Disable adaptive threshold updates")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--continuous", action="store_true", help="Run continuously instead of a single poll cycle")
    parser.add_argument("--dry-run", action="store_true", help="Validate WorkerConfig and print planned execution")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    conn = resolve_connection(args)
    run_demo_detection(
        conn=conn,
        source_index=args.source_index,
        alert_index=args.alert_index,
        state_db=args.state_db,
        reset_state=args.reset_state,
        ensure_template=not args.no_ensure_template,
        min_tier=args.min_tier,
        warmup_events=args.warmup_events,
        seq_len=args.seq_len,
        rnn_type=args.rnn_type,
        scoring_mode=args.scoring_mode,
        enable_rule_escalation=not args.no_rule_escalation,
        adaptive_threshold=not args.no_adaptive_threshold,
        batch_size=args.batch_size,
        continuous=args.continuous,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
