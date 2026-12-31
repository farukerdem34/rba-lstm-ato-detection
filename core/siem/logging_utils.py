"""Structured JSON logging and automatic secret redaction (stdlib-only)."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.siem.config import LoggingConfig

_SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "password",
    "passwd",
    "token",
    "authorization",
    "secret",
)
_CREDENTIAL_RE = re.compile(r"(?i)\b(Bearer|ApiKey|Basic)\s+[A-Za-z0-9._~+/=:-]+")
_URL_CREDENTIAL_RE = re.compile(r"(://[^:/\s@]+):[^/\s@]+@")
_STANDARD_LOG_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


def redact_string(text: str) -> str:
    """Redact inline auth credentials (Bearer, ApiKey, Basic, URL user:pass) from a string."""
    redacted = _CREDENTIAL_RE.sub(r"\1 [REDACTED]", text)
    return _URL_CREDENTIAL_RE.sub(r"\1:[REDACTED]@", redacted)


def _extract_extra(record: logging.LogRecord) -> dict[str, Any]:
    return {
        k: redact_value(v, key=k)
        for k, v in record.__dict__.items()
        if k not in _STANDARD_LOG_ATTRS and not k.startswith("_")
    }


def redact_value(value: Any, *, key: str | None = None) -> Any:
    """Recursively redact sensitive dict keys and inline auth headers."""
    if key is not None:
        key_lower = key.lower()
        if any(part in key_lower for part in _SENSITIVE_KEY_PARTS):
            return "[REDACTED]"
    if isinstance(value, dict):
        return {k: redact_value(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, str):
        return redact_string(value)
    return value


class JSONLogFormatter(logging.Formatter):
    """Emit UTC ISO-8601 JSON log records with automatic secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_string(record.getMessage()),
        }
        extra = _extract_extra(record)
        if extra:
            payload["extra"] = extra
        if record.exc_info:
            payload["exception"] = redact_string(self.formatException(record.exc_info))
        if record.stack_info:
            payload["stack_info"] = redact_string(self.formatStack(record.stack_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


class RedactingTextFormatter(logging.Formatter):
    """Plain text formatter that redacts inline auth credentials and renders extra fields."""

    def __init__(self, fmt: str = "%(asctime)s %(levelname)s %(name)s %(message)s") -> None:
        super().__init__(fmt)

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extra = _extract_extra(record)
        if extra:
            suffix = " " + " ".join(
                f"{k}={json.dumps(v, default=str, ensure_ascii=False)}"
                for k, v in extra.items()
            )
            base = f"{base}{suffix}"
        return redact_string(base)


def configure_logging(cfg: LoggingConfig) -> None:
    """Configure the root logger according to ``LoggingConfig``."""
    fmt = cfg.format.strip().lower()
    if fmt not in ("text", "json"):
        raise ValueError(f"Unsupported log format {cfg.format!r}; expected 'text' or 'json'.")

    level_name = cfg.level.strip().upper()
    level = logging.getLevelName(level_name)
    if not isinstance(level, int):
        raise ValueError(f"Unsupported log level {cfg.level!r}.")

    handler = logging.StreamHandler()
    handler.setFormatter(JSONLogFormatter() if fmt == "json" else RedactingTextFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
