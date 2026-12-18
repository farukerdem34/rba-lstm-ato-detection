"""Profile-driven real-time SIEM streaming package (ECS & Splunk HEC compatible)."""

from core.siem.adapters import (
    AlertSink,
    AnomalyInjectorFactory,
    EventSource,
    InMemorySink,
    JsonlFileSink,
    ParquetReplaySource,
)
from core.siem.detector import (
    StreamingDetector,
    load_siem_meta,
    preprocess_siem_stream,
)
from core.siem.engine import (
    SIEMSimulationEngine,
    create_siem_session,
    run_siem_simulation,
    summarize_siem_alerts,
)
from core.siem.manager import DetectorManager
from core.siem.schema import (
    ANALYST_TAGS,
    EventRecord,
    SIEMAlert,
    alerts_to_jsonl,
    parse_timestamp,
)
from core.siem.state_store import SQLiteStateStore, StateStore

__all__ = [
    "ANALYST_TAGS",
    "AlertSink",
    "AnomalyInjectorFactory",
    "DetectorManager",
    "EventRecord",
    "EventSource",
    "InMemorySink",
    "JsonlFileSink",
    "ParquetReplaySource",
    "SIEMAlert",
    "SIEMSimulationEngine",
    "SQLiteStateStore",
    "StateStore",
    "StreamingDetector",
    "alerts_to_jsonl",
    "create_siem_session",
    "load_siem_meta",
    "parse_timestamp",
    "preprocess_siem_stream",
    "run_siem_simulation",
    "summarize_siem_alerts",
]
