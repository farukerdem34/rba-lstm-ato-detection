"""Tests for generalized SIEM streaming, profile-driven SDV/synthetic generation, and benchmarks."""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from core.benchmark import (
    format_markdown_report,
    run_drift_study,
    run_latency_benchmark,
    run_scenario_eval,
)
from core.pipeline import PipelineManager
from core.presets import rba_dataset_profile, transaction_fraud_profile
from core.schema import ColumnSpec, DatasetProfile
from core.siem import (
    AnomalyInjectorFactory,
    alerts_to_jsonl,
    run_siem_simulation,
)
from core.synthetic import available_synthetic_scenarios, generate_synthetic_entity


def test_siem_streaming_transactions_and_feedback_and_exports(tmp_path: Path) -> None:
    profile = transaction_fraud_profile()
    df, _pq_path, _ = generate_synthetic_entity(
        profile,
        num_events=90,
        scenario="numeric_spike",
        entity_id="acct_stream",
        seed=42,
        output_dir=str(tmp_path),
        synthesizer="heuristic",
    )
    assert df.height >= 85
    assert "numeric_spike" in available_synthetic_scenarios(profile)
    assert "impossible_travel" in available_synthetic_scenarios(profile)

    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    mgr.register_dataset(profile=profile)
    mgr.import_entity_dataframe(profile.profile_id, "acct_stream", df)

    engine, mem_sink, siem_meta = mgr.create_stream_session(
        profile.profile_id,
        "acct_stream",
        seq_len=6,
        warmup_events=25,
        hidden_dim=16,
        num_layers=1,
    )
    assert siem_meta["profile_hash"] == profile.schema_hash()

    # Step through warmup + monitoring
    for _ in range(30):
        engine.step()
    assert engine.detector.current_phase == "MONITORING"

    # Inject a generic numeric_spike anomaly live
    injected = AnomalyInjectorFactory.generate(
        "numeric_spike",
        profile=profile,
        entity_id="acct_stream",
        last_timestamp=engine.detector.last_timestamp,
        baseline_fields=engine.detector.last_baseline_fields,
    )
    engine.inject(injected)
    alert = engine.step()
    assert alert is not None
    assert alert.event.anomaly_scenario == "numeric_spike"
    assert alert.score > 0.0

    # Test SOC analyst feedback loop (FP + FN + revert)
    fb_fn = engine.tag_event(alert.event_index, "false_negative")
    assert fb_fn["action"] == "purged_and_penalized_fn"
    fb_rev = engine.tag_event(alert.event_index, "default")
    assert fb_rev["action"] == "reverted_to_default"

    # Verify ECS and Splunk JSONL export carry custom schema fields cleanly
    ecs_lines = alerts_to_jsonl(mem_sink.alerts[:5], "ecs", profile=profile).strip().splitlines()
    splunk_lines = alerts_to_jsonl(mem_sink.alerts[:5], "splunk", profile=profile).strip().splitlines()
    ecs_doc = json.loads(ecs_lines[0])
    splunk_doc = json.loads(splunk_lines[0])
    assert ecs_doc["user"]["id"] == "acct_stream"
    assert "entity" not in ecs_doc
    assert "amount" in ecs_doc["labels"]
    assert "amount" in splunk_doc["event"]["fields"]


def test_siem_streaming_numeric_only_zero_categoricals(tmp_path: Path) -> None:
    profile = DatasetProfile(
        profile_id="cpu_stream",
        name="CPU Telemetry",
        timestamp_col="ts",
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("cpu", dtype="numeric"),
            ColumnSpec("mem", dtype="numeric"),
        ),
    )
    _, pq_path, _ = generate_synthetic_entity(
        profile,
        num_events=70,
        scenario="numeric_spike",
        seed=7,
        output_dir=str(tmp_path),
        synthesizer="heuristic",
    )
    buf = io.StringIO()
    summary = run_siem_simulation(
        pq_path,
        profile,
        seq_len=5,
        warmup_events=20,
        hidden_dim=12,
        num_layers=1,
        inject="numeric_spike",
        output=buf,
        siem_format="ecs",
    )
    assert summary["emitted_events"] >= 70
    lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert any(d["anomaly_engine"]["anomaly_scenario"] == "numeric_spike" for d in lines)


def test_sdv_synthesizer_profile_driven_on_transactions(tmp_path: Path) -> None:
    profile = transaction_fraud_profile()
    df, pq_path, report = generate_synthetic_entity(
        profile,
        num_events=80,
        scenario="unseen_category_burst",
        seed=42,
        output_dir=str(tmp_path),
        synthesizer="gaussian_copula",
        evaluate_sdv=True,
    )
    assert df.height >= 75
    assert Path(pq_path).is_file()
    assert report is not None
    assert report["synthesizer"] == "gaussian_copula"
    assert report["overall_quality_pct"] > 0.0
    assert Path(report["report_path"]).is_file()


def test_dataset_agnostic_benchmarks_on_transactions() -> None:
    profile = transaction_fraud_profile()
    lat = run_latency_benchmark(profile, num_events=80, warmup_events=20, seq_len=6, hidden_dim=16, num_layers=1)
    assert "scoring_only" in lat["regimes"]
    assert lat["regimes"]["online_learning"]["events_measured"] > 0

    scen = run_scenario_eval(
        profile,
        scenarios=["numeric_spike"],
        num_events=110,
        seq_len=6,
        test_buffer=18,
        epochs=3,
        hidden_dim=16,
    )
    assert len(scen["scenarios"]) == 1
    assert scen["scenarios"][0]["scenario"] == "numeric_spike"

    drift = run_drift_study(profile, phase_a_events=45, phase_b_events=45, warmup_events=20, seq_len=6)
    assert set(drift["regimes"].keys()) == {"static_frozen", "online_adaptive", "online_adaptive_soc"}

    md = format_markdown_report({"profile_id": profile.profile_id, "latency": lat, "scenarios": scen, "drift": drift})
    assert "Latency & Throughput" in md
    assert "Behavioral Drift Study" in md


def test_siem_mfa_rule_escalation_does_not_starve_online_training(tmp_path: Path) -> None:
    """Post-inference MFA rule escalation (e.g. high_fail_rate) must not freeze ML online learning."""
    profile = rba_dataset_profile()
    base = datetime(2025, 1, 15, 9, 0, 0)
    rows = []
    for i in range(60):
        rows.append(
            {
                "Login Timestamp": base + timedelta(seconds=50 * i),
                "User ID": "u_noisy",
                "IP Address": "10.0.0.1",
                "Country": "US",
                "Region": "TX",
                "City": "Austin",
                "ASN": "15169",
                "User Agent String": "Mozilla/5.0 Chrome/120.0",
                "Browser Name and Version": "Chrome 120.0",
                "OS Name and Version": "Windows 11",
                "Device Type": "desktop",
                "Login Successful": (i % 4 != 0),  # 25% failures -> triggers high_fail_rate (MFA)
                "Is Attack IP": False,
                "Is Account Takeover": 0,
            }
        )
    df = pl.DataFrame(rows)
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    mgr.register_dataset(profile=profile)
    mgr.import_entity_dataframe(profile.profile_id, "u_noisy", df)

    eng, sink, _ = mgr.create_stream_session(
        profile.profile_id,
        "u_noisy",
        seq_len=6,
        warmup_events=20,
        hidden_dim=16,
        num_layers=1,
        sigma=4.0,
        enable_rule_escalation=True,
    )
    eng.run_all()
    mon_alerts = [a for a in sink.alerts if a.phase == "MONITORING"]
    mfa_escalated = [a for a in mon_alerts if a.ml_tier == "ALLOW" and a.tier == "MFA" and a.escalated]
    assert len(mfa_escalated) > 0
    assert all(a.model_updated for a in mfa_escalated)
    assert eng.detector.train_steps > 35


def test_siem_fp_feedback_learns_readmits_window_and_recalibrates(tmp_path: Path) -> None:
    """Confirmed false_positive feedback must lower FP score, re-admit the popped event, and recalibrate baseline."""
    profile = transaction_fraud_profile()
    df, _, _ = generate_synthetic_entity(
        profile,
        num_events=80,
        scenario="numeric_spike",
        entity_id="acct_fp",
        seed=42,
        output_dir=str(tmp_path),
        synthesizer="heuristic",
    )
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    mgr.register_dataset(profile=profile)
    mgr.import_entity_dataframe(profile.profile_id, "acct_fp", df)

    eng, _, _ = mgr.create_stream_session(
        profile.profile_id,
        "acct_fp",
        seq_len=6,
        warmup_events=25,
        hidden_dim=16,
        num_layers=1,
        sigma=3.0,
        enable_rule_escalation=False,
    )
    for _ in range(30):
        eng.step()

    # Inject a high-score out-of-distribution event that gets flagged ALERT/BLOCK and popped
    injected = AnomalyInjectorFactory.generate(
        "numeric_spike",
        profile=profile,
        entity_id="acct_fp",
        last_timestamp=eng.detector.last_timestamp,
        baseline_fields=eng.detector.last_baseline_fields,
    )
    eng.inject(injected)
    alert = eng.step()
    assert alert is not None
    assert alert.tier in ("ALERT", "BLOCK")
    assert alert.event_index not in eng.detector._window_ids

    # Tag as false_positive: must lower FP score, recalibrate baseline, cut excess margin, and re-admit window
    fb = eng.tag_event(alert.event_index, "false_positive")
    assert fb["action"] == "trained_fp_as_normal"
    assert fb["score_after"] < fb["score_before"]
    assert fb["threshold_after"] > fb["threshold_before"]
    gap_before = fb["score_before"] - fb["threshold_before"]
    gap_after = fb["score_after"] - fb["threshold_after"]
    assert gap_after < gap_before * 0.65
    assert eng.detector._window_ids[-1] == alert.event_index
    assert alert.event_index in {w[0] for w in eng.detector._replay_windows}

    # Reverting back to default pops the event back out cleanly
    rev = eng.tag_event(alert.event_index, "default")
    assert rev["action"] == "reverted_to_default"
    assert alert.event_index not in eng.detector._window_ids


def test_siem_auto_soc_recovers_from_sudden_legitimate_drift() -> None:
    """With SOC FP feedback enabled, sudden legitimate drift must recover while preserving anomaly detection."""
    for profile in (transaction_fraud_profile(), rba_dataset_profile()):
        drift = run_drift_study(
            profile,
            phase_a_events=50,
            phase_b_events=60,
            warmup_events=25,
            seq_len=6,
            seed=42,
        )
        adaptive = drift["regimes"]["online_adaptive"]
        soc = drift["regimes"]["online_adaptive_soc"]
        assert soc["post_drift_far_pct"] < 30.0
        assert soc["post_drift_far_pct"] < adaptive["post_drift_far_pct"] * 0.5
        assert soc["post_drift_anomaly_detected"] is True


def test_siem_auto_soc_ignores_benign_attack_ip_flag(tmp_path: Path) -> None:
    """Auto SOC must rely strictly on ground-truth anomaly labels / injections, never benign Is Attack IP flags."""
    profile = rba_dataset_profile()
    base = datetime(2025, 1, 15, 9, 0, 0)
    rows = []
    for i in range(60):
        rows.append(
            {
                "Login Timestamp": base + timedelta(seconds=60 * i),
                "User ID": "u_vpn",
                "IP Address": "198.51.100.7",
                "Country": "US",
                "Region": "CA",
                "City": "San Jose",
                "ASN": "15169",
                "User Agent String": "Mozilla/5.0 Chrome/120.0",
                "Browser Name and Version": "Chrome 120.0",
                "OS Name and Version": "Windows 11",
                "Device Type": "desktop",
                "Login Successful": True,
                "Is Attack IP": (i >= 25),  # Benign VPN/shared IP flagged as Attack IP, but ATO == 0
                "Is Account Takeover": 0,
            }
        )
    df = pl.DataFrame(rows)
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    mgr.register_dataset(profile=profile)
    mgr.import_entity_dataframe(profile.profile_id, "u_vpn", df)

    eng, sink, _ = mgr.create_stream_session(
        profile.profile_id,
        "u_vpn",
        seq_len=6,
        warmup_events=20,
        hidden_dim=16,
        num_layers=1,
        sigma=3.0,
        auto_soc_analyst=True,
    )
    eng.run_all()
    fn_tags = [a for a in sink.alerts if a.analyst_tag == "false_negative"]
    assert len(fn_tags) == 0


def test_synthetic_timestamps_monotonic_and_anomaly_at_tail(tmp_path: Path) -> None:
    from core.synthetic import _generate_heuristic_normal_rows

    profile = rba_dataset_profile()
    normal = _generate_heuristic_normal_rows(
        profile, 60, entity_id="u_mono", rng=np.random.default_rng(42), start_time=datetime(2025, 1, 15, 9, 0, 0)
    )
    ts_list = [r[profile.timestamp_col] for r in normal]
    assert all(ts_list[i] >= ts_list[i - 1] for i in range(1, len(ts_list)))

    df, _, _ = generate_synthetic_entity(
        profile, num_events=60, scenario="impossible_travel", seed=42, output_dir=str(tmp_path)
    )
    assert int(df[profile.label_col][-1]) == 1


def test_siem_streaming_mahalanobis_scoring_mode(tmp_path: Path) -> None:
    profile = transaction_fraud_profile()
    df, _, _ = generate_synthetic_entity(
        profile, num_events=70, scenario="numeric_spike", entity_id="acct_maha", seed=42, output_dir=str(tmp_path)
    )
    mgr = PipelineManager(root_dir=str(tmp_path / "artifacts"))
    mgr.register_dataset(profile=profile)
    mgr.import_entity_dataframe(profile.profile_id, "acct_maha", df)

    eng, sink, _ = mgr.create_stream_session(
        profile.profile_id,
        "acct_maha",
        seq_len=5,
        warmup_events=25,
        hidden_dim=12,
        num_layers=1,
        scoring_mode="mahalanobis",
    )
    eng.run_all()
    mon = [a for a in sink.alerts if a.phase == "MONITORING"]
    assert len(mon) > 0
    assert eng.detector.has_mahalanobis_stats is True
    assert any(a.scoring_mode == "mahalanobis" for a in mon)
    assert all(np.isfinite(a.score) for a in mon)


def test_siem_ecs_custom_mapping_anchor_purge_stdout_and_batch_size_1(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from core.siem import ParquetReplaySource, StreamingDetector, preprocess_siem_stream

    profile = rba_dataset_profile()
    # 1. ECS & Splunk custom payloads map onto rba_dataset profile columns
    ev_ecs = AnomalyInjectorFactory.from_custom_payload(
        {
            "source": {"ip": "185.220.101.47", "geo": {"country_iso_code": "RU"}, "as": {"number": 49505}},
            "event": {"outcome": "failure"},
        },
        profile=profile,
        entity_id="u1",
        default_timestamp=datetime(2025, 1, 15, 12, 0, 0),
    )
    assert ev_ecs.fields["IP Address"] == "185.220.101.47"
    assert ev_ecs.fields["Country"] == "RU"
    assert ev_ecs.fields["ASN"] == "49505"
    assert ev_ecs.fields["Login Successful"] == "failure"

    ev_splunk = AnomalyInjectorFactory.from_custom_payload(
        {"src_ip": "91.240.118.172", "src_country": "CN", "action": "failure"},
        profile=profile,
        entity_id="u1",
        default_timestamp=datetime(2025, 1, 15, 12, 5, 0),
    )
    assert ev_splunk.fields["IP Address"] == "91.240.118.172"
    assert ev_splunk.fields["Country"] == "CN"

    # 2. batch_size=1 does not crash and FN feedback purges _anchor_windows
    _, pq_path, _ = generate_synthetic_entity(
        profile, num_events=35, scenario="impossible_travel", seed=42, output_dir=str(tmp_path)
    )
    siem_meta = preprocess_siem_stream(pq_path, profile, seq_len=4, warmup_events=10)
    det = StreamingDetector(
        siem_meta, replay_buffer_size=8, batch_size=1, hidden_dim=8, num_layers=1
    )
    src = ParquetReplaySource(pq_path, profile, replay_all=True)
    for _ in range(15):
        ev = src.next_event()
        assert ev is not None
        det.score_event(ev)
    assert det._anchor_windows
    anchor_eid = det._anchor_windows[0][0]
    det.record_feedback(anchor_eid, "false_negative")
    assert all(anchor_eid not in w[3] for w in det._anchor_windows)

    # 3. Default output="-" writes to stdout, never creating a literal "-" file
    monkeypatch.chdir(tmp_path)
    run_siem_simulation(
        pq_path, profile, seq_len=4, warmup_events=10, hidden_dim=8, num_layers=1, max_events=5
    )
    assert not (tmp_path / "-").exists()
    out_lines = capsys.readouterr().out.strip().splitlines()
    assert len(out_lines) == 5


