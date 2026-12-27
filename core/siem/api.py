"""Thin FastAPI service exposing /health, /metrics, and /feedback for SIEMWorker (P1.3)."""

import hmac
from typing import Any

from core.siem.schema import ANALYST_TAGS
from core.siem.worker import SIEMWorker


def create_app(worker: SIEMWorker) -> Any:
    """Build the FastAPI application (lazy-imports fastapi/pydantic)."""
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import PlainTextResponse
    from pydantic import BaseModel

    class FeedbackRequest(BaseModel):
        user_id: str
        event_index: int
        tag: str

    app = FastAPI(title="rba_lstm SIEM Worker API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return worker.health_snapshot()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            worker.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/feedback")
    def feedback(
        body: FeedbackRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        expected_token = worker.config.api.token
        if expected_token:
            provided = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
            if not hmac.compare_digest(provided, expected_token):
                raise HTTPException(status_code=401, detail="Unauthorized")
        if body.tag not in ANALYST_TAGS:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid tag {body.tag!r}; expected one of {ANALYST_TAGS}",
            )
        try:
            return worker.submit_feedback(body.user_id, body.event_index, body.tag)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app
