"""SIEM-ready single-user streaming anomaly detection engine."""

from core.siem.adapters import (
    AlertSink,
    EventSource,
    InMemorySink,
    JsonlFileSink,
    ParquetReplaySource,
    SyntheticAttackFactory,
)
from core.siem.engine import (
    SIEMSimulationEngine,
    StreamingDetector,
    create_siem_session,
    load_siem_meta,
    preprocess_siem_stream,
    run_siem_simulation,
    summarize_siem_alerts,
)
from core.siem.features import StreamFeatureState
from core.siem.manager import DetectorManager
from core.siem.state_store import SQLiteStateStore, StateStore
from core.siem.schema import ANALYST_TAGS, LoginEvent, SIEMAlert, alerts_to_jsonl, parse_timestamp

__all__ = [
    "ANALYST_TAGS",
    "AlertSink",
    "DetectorManager",
    "EventSource",
    "InMemorySink",
    "JsonlFileSink",
    "LoginEvent",
    "ParquetReplaySource",
    "SIEMAlert",
    "SQLiteStateStore",
    "SIEMSimulationEngine",
    "StateStore",
    "StreamFeatureState",
    "StreamingDetector",
    "SyntheticAttackFactory",
    "alerts_to_jsonl",
    "create_siem_session",
    "load_siem_meta",
    "parse_timestamp",
    "preprocess_siem_stream",
    "run_siem_simulation",
    "summarize_siem_alerts",
]
