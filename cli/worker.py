"""CLI subcommand for running the rba_lstm Elasticsearch sidecar worker."""

from __future__ import annotations

import argparse
import signal
import threading

from core.siem.config import WorkerConfig
from core.siem.worker import SIEMWorker


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Path to worker YAML/JSON config file")
    parser.add_argument("--once", action="store_true", help="Run a single poll cycle and exit")
    parser.add_argument("--no-api", action="store_true", help="Disable the FastAPI /health /metrics /feedback server")
    parser.add_argument(
        "--ensure-template",
        action="store_true",
        help="Ensure ILM policy and ECS index template exist in Elasticsearch before polling",
    )


def run(args: argparse.Namespace) -> None:
    cfg = WorkerConfig.from_file(args.config) if args.config else WorkerConfig.from_env()
    if cfg.api.enabled and not args.no_api:
        if cfg.api.host not in ("127.0.0.1", "localhost", "::1") and not cfg.api.token:
            raise SystemExit(
                "Refusing to bind API to non-loopback host without RBA_LSTM_API_TOKEN / api.token."
            )

    worker = SIEMWorker(cfg)

    if args.ensure_template and hasattr(worker.sink, "ensure_index_template"):
        worker.sink.ensure_ilm_policy()
        worker.sink.ensure_index_template()

    if args.once:
        try:
            res = worker.run_once()
            print(f"Processed={res['processed']} Emitted={res['emitted']} Duplicates={res['duplicates_skipped']}")
        finally:
            worker.shutdown()
        return

    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    if cfg.api.enabled and not args.no_api:
        import uvicorn

        from core.siem.api import create_app

        app = create_app(worker)
        t = threading.Thread(
            target=uvicorn.run,
            args=(app,),
            kwargs={"host": cfg.api.host, "port": cfg.api.port, "log_level": "info"},
            daemon=True,
        )
        t.start()

    worker.run_forever(stop_event=stop_event)
