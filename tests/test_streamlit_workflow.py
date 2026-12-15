"""End-to-end Streamlit AppTest verifying the strict 6-step linear workflow and SIEM Initialize Stream."""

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

    # SIEM Simulation must STILL be blocked until Step 2 (profile saved) & Step 3/4 (entity) complete
    at.switch_page("app_pages/siem_simulation.py")
    at.run()
    assert not at.exception
    assert any(b.key == "gate_go_pipeline" for b in at.button)


def test_siem_initialize_stream_and_stepping_end_to_end(tmp_path: Path) -> None:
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

    # Step 6 launch buttons must be visible on Data Pipeline
    assert any(b.key == "step6_go_siem" for b in at.button)
    assert any(b.key == "step6_go_model" for b in at.button)

    # Navigate to SIEM Simulation
    at.switch_page("app_pages/siem_simulation.py")
    at.run()
    assert not at.exception
    assert "_siem_engine" not in at.session_state

    # Configure seq_len=6, warmup=20 and click Initialize Stream
    at.number_input(key="siem_seq_len").set_value(6)
    at.number_input(key="siem_warmup").set_value(20)
    at.button(key="siem_btn_init").click()
    at.run()
    assert not at.exception
    assert "_siem_engine" in at.session_state
    assert at.session_state["_siem_meta"]["seq_len"] == 6
    assert at.session_state["_siem_meta"]["warmup_events"] == 20

    # Click Run Warmup
    at.button(key="siem_btn_run_warmup").click()
    at.run()
    assert not at.exception
    engine = at.session_state["_siem_engine"]
    assert engine.processed_count == 20
    assert engine.detector.current_phase == "MONITORING"

    # Click Step 1 Event
    at.button(key="siem_step_1").click()
    at.run()
    assert not at.exception
    assert at.session_state["_siem_engine"].processed_count == 21

    # Re-initialize with new seq_len=5 must cleanly re-preprocess and reset
    at.number_input(key="siem_seq_len").set_value(5)
    at.button(key="siem_btn_init").click()
    at.run()
    assert not at.exception
    assert at.session_state["_siem_meta"]["seq_len"] == 5
    assert at.session_state["_siem_engine"].processed_count == 0
