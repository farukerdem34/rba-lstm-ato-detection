"""Thin FastAPI service exposing /health, /ready, /metrics, and /feedback for SIEMWorker (P1.3)."""

import hmac
import logging
from typing import Any, Literal

from core.siem.worker import SIEMWorker

logger = logging.getLogger(__name__)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def create_app(worker: SIEMWorker) -> Any:
    """Build the FastAPI application (lazy-imports fastapi/pydantic)."""
    if worker.config.api.host not in _LOOPBACK_HOSTS and not worker.config.api.token:
        raise ValueError(
            "Refusing to create API app on non-loopback host without RBA_LSTM_API_TOKEN / api.token."
        )

    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import JSONResponse, PlainTextResponse
    from pydantic import BaseModel, Field

    class HealthResponse(BaseModel):
        status: Literal["ok", "degraded"]
        running: bool
        active_users: int
        total_events: int
        events_processed: int
        duplicates_skipped: int
        alerts_emitted: int
        feedback_total: int
        poll_errors: int
        consecutive_poll_errors: int
        dlq_written_total: int
        dlq_errors_total: int
        last_poll_at: str | None = None
        last_poll_duration_seconds: float | None = None
        last_flush_duration_seconds: float | None = None

    class FeedbackRequest(BaseModel):
        user_id: str = Field(..., min_length=1, max_length=256)
        event_index: int = Field(..., ge=0)
        tag: Literal["default", "false_positive", "false_negative"]
        analyst_id: str | None = Field(default=None, max_length=256)
        reason: str | None = Field(default=None, max_length=1024)

    class FeedbackResponse(BaseModel):
        event_index: int
        tag: Literal["default", "false_positive", "false_negative"]
        action: str
        mse_before: float
        mse_after: float
        score_before: float
        score_after: float
        threshold_before: float
        threshold_after: float
        train_loss: float | None = None

    def _require_bearer_token(authorization: str | None) -> None:
        expected_token = worker.config.api.token
        if expected_token:
            provided = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
            if not hmac.compare_digest(provided, expected_token):
                raise HTTPException(
                    status_code=401,
                    detail="Unauthorized",
                    headers={"WWW-Authenticate": "Bearer"},
                )

    app = FastAPI(title="rba_lstm SIEM Worker API", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> dict[str, Any]:
        return worker.health_snapshot()

    @app.get("/ready", response_model=HealthResponse)
    def ready() -> JSONResponse:
        snap = worker.health_snapshot()
        is_ready = bool(snap["running"]) and snap["consecutive_poll_errors"] == 0
        return JSONResponse(content=snap, status_code=200 if is_ready else 503)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(authorization: str | None = Header(default=None)) -> PlainTextResponse:
        _require_bearer_token(authorization)
        return PlainTextResponse(
            worker.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/feedback", response_model=FeedbackResponse)
    def feedback(
        body: FeedbackRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_bearer_token(authorization)
        try:
            result = worker.submit_feedback(body.user_id, body.event_index, body.tag)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail="Event not found for the specified user and index.",
            ) from exc
        logger.info(
            "analyst_feedback_recorded",
            extra={
                "event": "analyst_feedback",
                "user_id": body.user_id,
                "event_index": body.event_index,
                "tag": body.tag,
                "analyst_id": body.analyst_id,
                "reason": body.reason,
            },
        )
        return result

    return app
