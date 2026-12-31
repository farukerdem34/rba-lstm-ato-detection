"""CLI subcommand for running the rba_lstm Elasticsearch sidecar worker."""

from __future__ import annotations

import argparse
import signal
import threading
from typing import Any

from core.siem.config import ApiConfig, WorkerConfig
from core.siem.logging_utils import configure_logging
from core.siem.worker import SIEMWorker


def build_uvicorn_kwargs(api_cfg: ApiConfig, *, log_level: str = "info") -> dict[str, Any]:
    return {
        "host": api_cfg.host,
        "port": api_cfg.port,
        "log_level": log_level,
        "log_config": None,
        **api_cfg.uvicorn_ssl_kwargs(),
    }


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
    cfg.validate()
    configure_logging(cfg.logging)
    uvicorn_kwargs: dict[str, Any] | None = None
    if cfg.api.enabled and not args.no_api:
        if cfg.api.host not in ("127.0.0.1", "localhost", "::1") and not cfg.api.token:
            raise SystemExit(
                "Refusing to bind API to non-loopback host without RBA_LSTM_API_TOKEN / api.token."
            )
        uvicorn_kwargs = build_uvicorn_kwargs(cfg.api, log_level=cfg.logging.level.lower())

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
    api_server: Any | None = None
    api_thread: threading.Thread | None = None
    api_error: list[BaseException] = []

    if uvicorn_kwargs is not None:
        import uvicorn

        from core.siem.api import create_app

        app = create_app(worker)
        uv_config = uvicorn.Config(app, **uvicorn_kwargs)
        api_server = uvicorn.Server(uv_config)
        # Disable uvicorn's own signal handlers so our handler coordinates shutdown.
        api_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

        def _serve_api() -> None:
            try:
                api_server.run()
            except BaseException as exc:
                api_error.append(exc)
                stop_event.set()

        api_thread = threading.Thread(target=_serve_api, daemon=False)
        api_thread.start()

    def _handle_sig(_signum: int, _frame: object) -> None:
        stop_event.set()
        if api_server is not None:
            api_server.should_exit = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        worker.run_forever(stop_event=stop_event, shutdown_on_exit=False)
    finally:
        if api_server is not None:
            api_server.should_exit = True
        if api_thread is not None:
            api_thread.join(timeout=10.0)
        worker.shutdown()

    if api_error:
        raise RuntimeError(f"API server failed: {api_error[0]}") from api_error[0]
