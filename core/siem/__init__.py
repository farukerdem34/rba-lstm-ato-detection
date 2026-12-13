"""SIEM-ready single-user streaming anomaly detection engine."""

from core.siem.adapters import (
    AlertSink,
    EventSource,
    InMemorySink,
    JsonlFileSink,
    ParquetReplaySource,
    SyntheticAttackFactory,
)
from core.siem.engine import SIEMSimulationEngine, StreamingDetector
from core.siem.features import StreamFeatureState
from core.siem.schema import LoginEvent, SIEMAlert, parse_timestamp

__all__ = [
    "AlertSink",
    "EventSource",
    "InMemorySink",
    "JsonlFileSink",
    "LoginEvent",
    "ParquetReplaySource",
    "SIEMAlert",
    "SIEMSimulationEngine",
    "StreamFeatureState",
    "StreamingDetector",
    "SyntheticAttackFactory",
    "parse_timestamp",
]
