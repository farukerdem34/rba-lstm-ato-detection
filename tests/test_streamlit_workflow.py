"""End-to-end Streamlit AppTest verifying the 4-step drag-and-drop workflow and auto-streaming SIEM."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.components.column_dnd import apply_column_dtype_assignments, build_dnd_board_payload
from core.pipeline import PipelineManager
from core.preprocess import run_preprocessing
from core.presets import ecs_auth_profile, rba_dataset_profile, transaction_fraud_profile
from core.synthetic import generate_synthetic_entity

APP_MAIN = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


def test_apply_column_dtype_assignments_enforces_invariants() -> None:
    prof = rba_dataset_profile()

    # 1. Moving a semantic-role column to ignore clears role & feature flags
    country_col_name = prof.column_by_role("country").name
    updated = apply_column_dtype_assignments(prof, {country_col_name: "ignore"})
    c_spec = updated.column_by_name(country_col_name)
    assert c_spec is not None
    assert c_spec.dtype == "ignore"
    assert c_spec.role == "none"
    assert not (c_spec.embed or c_spec.track_novelty or c_spec.track_change or c_spec.distinct_24h or c_spec.log_scale)
    assert "geo" not in updated.active_semantic_packs()

    # 2. Moving a column with role='attack_ip' out of ignore is blocked
    atk_col = prof.column_by_role("attack_ip")
    assert atk_col is not None
    updated_atk = apply_column_dtype_assignments(prof, {atk_col.name: "binary"})
    atk_after = updated_atk.column_by_name(atk_col.name)
    assert atk_after is not None
    assert atk_after.dtype == "ignore"
    assert atk_after.role == "attack_ip"

    # 3. Payload marks attack_ip locked
    payload = build_dnd_board_payload(prof, labels={})
    atk_payload = next(c for c in payload["columns"] if c["name"] == atk_col.name)
    assert atk_payload["locked"] is True
    assert atk_payload["dtype"] == "ignore"

    # 4. Single-slot replacement demotes previous holder to ignore
    old_entity = prof.entity_col
    assert old_entity is not None
    other_cat = next(c.name for c in prof.categorical_feature_columns())
    updated_ent = apply_column_dtype_assignments(prof, {other_cat: "entity"})
    assert updated_ent.entity_col == other_cat
    assert updated_ent.column_by_name(old_entity).dtype == "ignore"

    # 5. Moving a column from ignore -> categorical enables sensible defaults
    ignored_base = apply_column_dtype_assignments(prof, {country_col_name: "ignore"})
    re_enabled = apply_column_dtype_assignments(ignored_base, {country_col_name: "categorical"})
    re_spec = re_enabled.column_by_name(country_col_name)
    assert re_spec is not None
    assert re_spec.dtype == "categorical"
    assert re_spec.embed is True
    assert re_spec.track_novelty is True


def test_four_step_workflow_gate_blocks_until_preprocess_complete(tmp_path: Path) -> None:
    root = str(tmp_path / "artifacts")
    at = AppTest.from_file(APP_MAIN, default_timeout=20)
    at.session_state["artifacts_root"] = root
    at.run()
    assert not at.exception

    # Trying to open Model Studio before Step 1 is gated
    at.switch_page("app_pages/model_studio.py")
    at.run()
    assert not at.exception
    assert any(b.key == "gate_go_pipeline" for b in at.button)

    # Register dataset without confirming profile (Step 1 done, Step 2 NOT confirmed)
    mgr = PipelineManager(root_dir=root)
    prof = transaction_fraud_profile()
    prof = replace(prof, metadata={**prof.metadata, "profile_confirmed": False})
    mgr.save_profile(prof)
    at.session_state["selected_dataset_id"] = prof.profile_id

    # SIEM Simulation must STILL be blocked until Step 2 & Step 3 complete
    at.switch_page("app_pages/siem_simulation.py")
    at.run()
    assert not at.exception
    assert any(b.key == "gate_go_pipeline" for b in at.button)

    # Confirm Step 2 and generate entity, but DO NOT run Step 3 preprocessing yet
    prof_confirmed = replace(prof, metadata={**prof.metadata, "profile_confirmed": True})
    mgr.save_profile(prof_confirmed)
    ws = mgr.workspace(prof.profile_id, "acct_gate")
    generate_synthetic_entity(
        prof_confirmed,
        num_events=60,
        scenario="numeric_spike",
        entity_id="acct_gate",
        seed=7,
        output_path=ws.events_path,
        synthesizer="heuristic",
    )
    at.session_state["selected_entity_slug"] = ws.entity_slug
    at.switch_page("app_pages/siem_simulation.py")
    at.run()
    assert not at.exception
    assert any(b.key == "gate_go_pipeline" for b in at.button)


def test_siem_auto_streams_immediately_on_initialize_and_supports_pause_resume(tmp_path: Path) -> None:
    root = str(tmp_path / "artifacts")
    mgr = PipelineManager(root_dir=root)
    prof = replace(transaction_fraud_profile(), metadata={"profile_confirmed": True})
    mgr.save_profile(prof)
    ws = mgr.workspace(prof.profile_id, "acct_ui")
    generate_synthetic_entity(
        prof,
        num_events=80,
        scenario="numeric_spike",
        entity_id="acct_ui",
        seed=42,
        output_path=ws.events_path,
        synthesizer="heuristic",
    )
    run_preprocessing(
        input_parquet=ws.events_path,
        profile=prof,
        output_dir=ws.processed_dir,
        seq_len=6,
        train_ratio=0.75,
        test_buffer=15,
    )

    at = AppTest.from_file(APP_MAIN, default_timeout=25)
    at.session_state["artifacts_root"] = root
    at.session_state["selected_dataset_id"] = prof.profile_id
    at.session_state["selected_entity_slug"] = ws.entity_slug
    at.run()
    assert not at.exception

    # Navigate to SIEM Simulation (Step 4)
    at.switch_page("app_pages/siem_simulation.py")
    at.run()
    assert not at.exception
    assert "_siem_engine" not in at.session_state
    # Verify Step 3 seq_len seeded Step 4
    assert at.number_input(key="siem_seq_len").value == 6

    # Configure warmup=20 and click Initialize & start stream
    at.number_input(key="siem_warmup").set_value(20)
    at.button(key="siem_btn_init").click()
    at.run()
    assert not at.exception
    assert "_siem_engine" in at.session_state
    assert at.session_state["_siem_streaming"] is True
    assert at.session_state["_siem_meta"]["seq_len"] == 6
    assert at.session_state["_siem_meta"]["warmup_events"] == 20

    # Auto-streaming fragment automatically processed the first batch immediately (default 3 events/tick)
    first_count = at.session_state["_siem_engine"].processed_count
    assert first_count == 3

    # Subsequent tick advances automatically without any manual step click
    at.run()
    assert not at.exception
    assert at.session_state["_siem_engine"].processed_count == 6

    # Pause halts auto-streaming cleanly
    at.button(key="siem_btn_pause").click()
    at.run()
    assert not at.exception
    assert at.session_state["_siem_streaming"] is False
    paused_count = at.session_state["_siem_engine"].processed_count

    # Running while paused does NOT advance events automatically
    at.run()
    assert at.session_state["_siem_engine"].processed_count == paused_count

    # Toggle Log MSE cleanly without errors
    at.toggle(key="siem_chart_log_scale").set_value(True)
    at.run()
    assert not at.exception
    assert at.session_state["siem_chart_log_scale"] is True

    # Resume restarts automatic streaming
    at.button(key="siem_btn_resume").click()
    at.run()
    assert not at.exception
    assert at.session_state["_siem_streaming"] is True
    assert at.session_state["_siem_engine"].processed_count == paused_count + 3


def test_siem_unlabeled_stream_never_marks_fp_and_stops_cleanly_at_end(tmp_path: Path) -> None:
    root = str(tmp_path / "artifacts")
    mgr = PipelineManager(root_dir=root)
    prof = replace(ecs_auth_profile(), metadata={"profile_confirmed": True})
    mgr.save_profile(prof)
    ws = mgr.workspace(prof.profile_id, "alice")
    generate_synthetic_entity(
        prof,
        num_events=30,
        scenario="impossible_travel",
        entity_id="alice",
        seed=42,
        output_path=ws.events_path,
        synthesizer="heuristic",
    )
    run_preprocessing(
        input_parquet=ws.events_path,
        profile=prof,
        output_dir=ws.processed_dir,
        seq_len=4,
        train_ratio=0.75,
        test_buffer=10,
    )

    at = AppTest.from_file(APP_MAIN, default_timeout=25)
    at.session_state["artifacts_root"] = root
    at.session_state["selected_dataset_id"] = prof.profile_id
    at.session_state["selected_entity_slug"] = ws.entity_slug
    at.run()
    at.switch_page("app_pages/siem_simulation.py")
    at.run()

    at.number_input(key="siem_seq_len").set_value(4)
    at.number_input(key="siem_warmup").set_value(10)
    at.select_slider(key="siem_events_per_tick").set_value(20)
    at.button(key="siem_btn_init").click()
    at.run()
    assert not at.exception
    # Finish the remaining events so the stream exhausts and stops cleanly
    at.run()
    assert not at.exception
    assert at.session_state["_siem_engine"].is_exhausted is True
    assert at.session_state["_siem_streaming"] is False
    # Unlabeled replay events must not be labeled FP or TN in the alert table
    table_df = at.dataframe[0].value
    assert set(table_df["outcome"].unique()).issubset({""})


def test_in_memory_sink_summary_matches_full_scan_with_eviction() -> None:
    from datetime import UTC, datetime

    from core.siem.adapters import InMemorySink
    from core.siem.engine import summarize_siem_alerts
    from core.siem.schema import EventRecord, SIEMAlert

    sink = InMemorySink(max_events=3)
    tiers = ["ALLOW", "MFA", "ALERT", "BLOCK", "ALLOW"]
    for i, tier in enumerate(tiers):
        ev = EventRecord(
            timestamp=datetime.now(UTC),
            entity_id="u1",
            fields={},
            source="replay",
        )
        sink.emit(
            SIEMAlert(
                event=ev,
                event_index=i,
                score=float(i),
                threshold=1.5,
                percentile=0.5,
                tier=tier,
                tier_level=0,
                scoring_mode="mse",
                ml_tier=tier,
                escalated=(tier == "BLOCK"),
                triggered_rules=("r1",) if tier == "BLOCK" else (),
                top_reasons=(),
                phase="MONITORING",
                inference_ms=float(i + 1),
            )
        )
    inc = sink.summary()
    full = summarize_siem_alerts(sink.alerts)
    for key in (
        "total_processed",
        "tier_counts",
        "high_alerts",
        "mfa_count",
        "escalated_count",
        "avg_inference_ms",
        "monitoring_allow_rate",
    ):
        assert inc[key] == full[key]

    sink.clear()
    assert sink.summary()["total_processed"] == 0
    assert sink.summary()["avg_inference_ms"] == 0.0


def test_global_css_injected_without_session_guard(monkeypatch) -> None:
    import streamlit as st

    from app.utils.styles import inject_global_css

    calls: list[str] = []
    monkeypatch.setattr(st, "html", lambda body, **_: calls.append(body))
    inject_global_css()
    inject_global_css()
    assert len(calls) == 2
    assert "<style>" in calls[0] and "<style>" in calls[1]


def test_siem_live_timeline_uses_lttb_and_hides_symbols_above_300_points(monkeypatch) -> None:
    import pandas as pd
    import streamlit as st

    from app.utils.charts import render_siem_live_timeline

    captured: list[dict] = []
    monkeypatch.setattr(st, "echarts_chart", lambda option, **_: captured.append(option))

    small_df = pd.DataFrame(
        {"event_idx": range(50), "score": [0.1] * 50, "tier": ["ALLOW"] * 50, "source": ["replay"] * 50}
    )
    render_siem_live_timeline(small_df, thresholds={"MFA": 1.0, "ALERT": 2.0, "BLOCK": 3.0})
    assert captured[-1]["series"][0]["showSymbol"] is True
    assert "sampling" not in captured[-1]["series"][0]

    large_df = pd.DataFrame(
        {"event_idx": range(350), "score": [0.1] * 350, "tier": ["ALLOW"] * 350, "source": ["replay"] * 350}
    )
    render_siem_live_timeline(large_df, thresholds={"MFA": 1.0, "ALERT": 2.0, "BLOCK": 3.0})
    assert captured[-1]["series"][0]["showSymbol"] is False
    assert captured[-1]["series"][0]["sampling"] == "lttb"
