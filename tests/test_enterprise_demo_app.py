"""Smoke tests for the 5-step Streamlit Kibana demo orchestrator."""

from __future__ import annotations

import py_compile
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

from core.siem.detector import StreamingDetector
from core.siem.schema import EventRecord
from core.siem.state_store import SQLiteStateStore

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEMO_APP = _REPO_ROOT / "examples" / "enterprise_365d_demo_app.py"


@contextmanager
def _temp_sys_path(path: Path) -> Iterator[None]:
    """Temporarily prepend ``path`` to ``sys.path`` and restore it on exit."""
    orig = list(sys.path)
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    try:
        yield
    finally:
        sys.path[:] = orig


def test_enterprise_demo_app_compiles() -> None:
    py_compile.compile(str(_DEMO_APP), doraise=True)


def test_enterprise_demo_app_renders_all_five_steps() -> None:
    at = AppTest.from_file(str(_DEMO_APP), default_timeout=20)
    at.run()
    assert not at.exception
    button_keys = {b.key for b in at.button}
    assert {
        "demo_btn_provision",
        "demo_btn_seed",
        "demo_btn_detect",
        "demo_btn_feedback",
    }.issubset(button_keys)


def test_apply_persisted_feedback_updates_sqlite_detector(tmp_path: Path) -> None:
    with _temp_sys_path(_REPO_ROOT / "examples"):
        from enterprise_365d_demo_app import apply_persisted_feedback

    db_path = tmp_path / "demo_state.db"
    det = StreamingDetector.from_cold_start(seq_len=4, warmup_events=10)
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    for i in range(12):
        ev = EventRecord(
            entity_id="alice",
            timestamp=t0 + timedelta(minutes=i),
            event_id=f"e-{i}",
            fields={
                "IP Address": "10.0.0.1",
                "ASN": "64512",
                "Country": "US",
                "Region": "CA",
                "City": "San Jose",
                "OS Name and Version": "macOS 15",
                "Browser Name and Version": "Chrome 130",
                "Device Type": "desktop",
                "Login Successful": True,
            },
        )
        det.score_event(ev)

    store = SQLiteStateStore(db_path)
    try:
        store.save("alice", det.save_state())
    finally:
        store.close()

    result = apply_persisted_feedback(db_path, "alice", 11, "false_positive")
    assert result["tag"] == "false_positive"
    assert result["action"] == "trained_fp_as_normal"
    for key in ("score_before", "score_after", "threshold_before", "threshold_after"):
        assert isinstance(result[key], float)
