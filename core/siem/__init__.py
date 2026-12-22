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
from core.siem.live_session import (
    CompositeAlertSink,
    LiveElasticSession,
    dataframe_to_event_records,
    index_dataframe_to_elasticsearch,
    load_elastic_env_file,
    provision_elasticsearch_assets,
    test_elasticsearch_connection,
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
    "CompositeAlertSink",
    "DetectorManager",
    "EventRecord",
    "EventSource",
    "InMemorySink",
    "JsonlFileSink",
    "LiveElasticSession",
    "ParquetReplaySource",
    "SIEMAlert",
    "SIEMSimulationEngine",
    "SQLiteStateStore",
    "StateStore",
    "StreamingDetector",
    "alerts_to_jsonl",
    "create_siem_session",
    "dataframe_to_event_records",
    "index_dataframe_to_elasticsearch",
    "load_elastic_env_file",
    "load_siem_meta",
    "parse_timestamp",
    "preprocess_siem_stream",
    "provision_elasticsearch_assets",
    "run_siem_simulation",
    "summarize_siem_alerts",
    "test_elasticsearch_connection",
]
