"""Profile-driven real-time SIEM streaming package (ECS & Splunk HEC compatible).

Public names are resolved lazily (PEP 562) so lightweight submodules such as
``core.siem.config``, ``core.siem.schema``, ``core.siem.dlq``, and
``core.siem.logging_utils`` can be imported without pulling in ``torch``.
"""

from __future__ import annotations

import importlib
import threading
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
    "ANALYST_TAGS": "core.siem.schema",
    "AlertSink": "core.siem.adapters",
    "AnomalyInjectorFactory": "core.siem.adapters",
    "CompositeAlertSink": "core.siem.live_session",
    "DetectorManager": "core.siem.manager",
    "EventRecord": "core.siem.schema",
    "EventSource": "core.siem.adapters",
    "InMemorySink": "core.siem.adapters",
    "JsonlFileSink": "core.siem.adapters",
    "LiveElasticSession": "core.siem.live_session",
    "ParquetReplaySource": "core.siem.adapters",
    "SIEMAlert": "core.siem.schema",
    "SIEMSimulationEngine": "core.siem.engine",
    "SQLiteStateStore": "core.siem.state_store",
    "StateStore": "core.siem.state_store",
    "StreamingDetector": "core.siem.detector",
    "alerts_to_jsonl": "core.siem.schema",
    "create_siem_session": "core.siem.engine",
    "dataframe_to_event_records": "core.siem.live_session",
    "index_dataframe_to_elasticsearch": "core.siem.live_session",
    "load_elastic_env_file": "core.siem.live_session",
    "load_siem_meta": "core.siem.detector",
    "parse_timestamp": "core.siem.schema",
    "preprocess_siem_stream": "core.siem.detector",
    "provision_elasticsearch_assets": "core.siem.live_session",
    "run_siem_simulation": "core.siem.engine",
    "summarize_siem_alerts": "core.siem.engine",
    "test_elasticsearch_connection": "core.siem.live_session",
}

_LAZY_LOCK = threading.Lock()


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'core.siem' has no attribute {name!r}")
    with _LAZY_LOCK:
        if name in globals():
            return globals()[name]
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = list(_LAZY_EXPORTS)  # type: ignore[assignment]
