"""End-to-end Streamlit AppTest verifying the strict 6-step linear workflow and auto-streaming SIEM."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from streamlit.testing.v1 import AppTest

from core.pipeline import PipelineManager
from core.presets import transaction_fraud_profile
from core.synthetic import generate_synthetic_entity

APP_MAIN = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


def test_linear_workflow_gate_blocks_model_and_siem_until_steps_complete(tmp_path: Path) -> None:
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

    # SIEM Simulation must STILL be blocked until Step 2 & Step 3/4 complete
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

    at = AppTest.from_file(APP_MAIN, default_timeout=25)
    at.session_state["artifacts_root"] = root
    at.session_state["selected_dataset_id"] = prof.profile_id
    at.session_state["selected_entity_slug"] = ws.entity_slug
    at.run()
    assert not at.exception

    # Navigate to SIEM Simulation
    at.switch_page("app_pages/siem_simulation.py")
    at.run()
    assert not at.exception
    assert "_siem_engine" not in at.session_state

    # Configure seq_len=6, warmup=20 and click Initialize & start stream
    at.number_input(key="siem_seq_len").set_value(6)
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

    # Toggle Log MSE and change max events filter cleanly without errors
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
    from core.presets import ecs_auth_profile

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
