"""Unit and integration tests for the standalone online-learning SIEM simulation engine and CLI."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cli.main import main as cli_main
from core.preprocess import build_features
from core.siem import (
    InMemorySink,
    LoginEvent,
    ParquetReplaySource,
    SIEMSimulationEngine,
    StreamFeatureState,
    StreamingDetector,
    SyntheticAttackFactory,
    load_siem_meta,
    preprocess_siem_stream,
)
from core.synthetic import generate_synthetic_user


@pytest.fixture(scope="module")
def siem_user_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Generate a synthetic user Parquet and run SIEM-only preprocessing (zero Model Studio artifacts)."""
    root = tmp_path_factory.mktemp("siem_online_workspace")
    data_dir = root / "data"
    siem_dir = root / "siem"

    _, parquet_path = generate_synthetic_user(
        num_logins=120,
        scenario="impossible_travel",
        seed=42,
        output_dir=str(data_dir),
        synthesizer="heuristic",
    )

    preprocess_siem_stream(
        parquet_path,
        output_dir=str(siem_dir),
        seq_len=6,
        warmup_events=25,
        fail_window=5,
        fast_switch_sec=7200,
    )
    return {
        "root": str(root),
        "parquet": parquet_path,
        "siem_dir": str(siem_dir),
    }


def test_stream_features_match_batch_preprocess(siem_user_workspace: dict[str, str]) -> None:
    """StreamFeatureState must match core.preprocess.build_features() within 1e-6 on all features."""
    parquet_path = siem_user_workspace["parquet"]
    meta = load_siem_meta(siem_user_workspace["siem_dir"])

    raw_df = pl.read_parquet(parquet_path)
    batch_df = build_features(
        raw_df,
        fail_window=int(meta["fail_window"]),
        fast_switch_sec=int(meta["fast_switch_sec"]),
    )

    sorted_raw = (
        raw_df.with_columns(pl.col("Login Timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S%.f"))
        .sort("Login Timestamp")
    )
    state = StreamFeatureState(
        fail_window=int(meta["fail_window"]),
        fast_switch_sec=int(meta["fast_switch_sec"]),
    )

    num_cols: list[str] = meta["num_cols"]
    cat_cols: list[str] = meta["cat_cols"]

    stream_num_rows: list[list[float]] = []
    stream_cat_rows: list[list[str]] = []
    for row in sorted_raw.to_dicts():
        ev = LoginEvent.from_rba_row(row)
        feats, cats = state.update_and_extract(ev)
        stream_num_rows.append([feats[c] for c in num_cols])
        stream_cat_rows.append([str(cats[c]) for c in cat_cols])

    stream_num = np.asarray(stream_num_rows, dtype=np.float64)
    batch_num = batch_df.select(num_cols).to_numpy().astype(np.float64)

    for j, col in enumerate(num_cols):
        np.testing.assert_allclose(
            stream_num[:, j],
            batch_num[:, j],
            atol=1e-6,
            rtol=1e-5,
            err_msg=f"Numeric feature mismatch for column '{col}'",
        )

    for j, col in enumerate(cat_cols):
        batch_vals = batch_df[col].cast(pl.String).to_list()
        stream_vals = [r[j] for r in stream_cat_rows]
        assert stream_vals == batch_vals, f"Categorical feature mismatch for column '{col}'"


@pytest.mark.parametrize("scoring_mode", ["mse", "mahalanobis"])
def test_online_detector_trains_from_scratch_and_transitions_phases(
    siem_user_workspace: dict[str, str],
    scoring_mode: str,
) -> None:
    """StreamingDetector trains from scratch during warmup, lowers reconstruction error, and calibrates."""
    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    parquet_path = siem_user_workspace["parquet"]

    detector = StreamingDetector(
        siem_meta,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        lr=0.01,
        seed=42,
        sigma=3.0,
        scoring_mode=scoring_mode,
    )
    source = ParquetReplaySource(parquet_path, replay_all=True)
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])

    emitted = engine.run_all(max_events=45)
    assert emitted == 45
    assert detector.train_steps >= 20

    warmup_alerts = [a for a in sink.alerts if a.phase == "WARMUP"]
    monitoring_alerts = [a for a in sink.alerts if a.phase == "MONITORING"]
    assert len(warmup_alerts) == siem_meta["warmup_events"]
    assert len(monitoring_alerts) == 45 - siem_meta["warmup_events"]

    # Online training from scratch must reduce reconstruction loss over the warmup period
    early_losses = [a.train_loss for a in warmup_alerts[:5] if a.train_loss is not None]
    late_losses = [a.train_loss for a in warmup_alerts[-5:] if a.train_loss is not None]
    assert early_losses and late_losses
    assert float(np.mean(late_losses)) < float(np.mean(early_losses))

    # Post-warmup threshold is calibrated (> 0) and reset() re-initializes from scratch
    assert detector.static_alert_threshold > 0.0
    engine.reset()
    assert detector.train_steps == 0
    assert detector.current_phase == "WARMUP"


def test_ecs_and_splunk_schema_formatters_and_roundtrip(siem_user_workspace: dict[str, str]) -> None:
    """ECS 8.x and Splunk HEC formatters include online-learning fields and round-trip into LoginEvent."""
    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    parquet_path = siem_user_workspace["parquet"]

    source = ParquetReplaySource(parquet_path, replay_all=True)
    detector = StreamingDetector(siem_meta, hidden_dim=16, num_layers=1, dropout=0.0)
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])
    alert = engine.step()
    assert alert is not None
    assert alert.phase == "WARMUP"
    assert alert.model_updated is True
    assert alert.train_loss is not None

    ecs = alert.to_ecs_dict()
    assert ecs["ecs"]["version"] == "8.11.0"
    assert ecs["event"]["category"] == ["authentication"]
    assert ecs["user"]["name"] == alert.event.user_id
    assert ecs["source"]["ip"] == alert.event.ip_address
    assert ecs["rba_lstm"]["rba_tier"] == alert.tier
    assert ecs["rba_lstm"]["phase"] == "WARMUP"
    assert ecs["rba_lstm"]["model_updated"] is True
    assert "train_loss" in ecs["rba_lstm"]

    hec = alert.to_splunk_hec_dict(index="sec_rba", sourcetype="rba:test")
    assert hec["index"] == "sec_rba"
    assert hec["sourcetype"] == "rba:test"
    assert isinstance(hec["time"], float)
    assert hec["event"]["src_ip"] == alert.event.ip_address
    assert hec["event"]["rba_tier"] == alert.tier
    assert hec["event"]["phase"] == "WARMUP"
    assert hec["event"]["model_updated"] is True

    # Round-trip parsers
    ev_from_ecs = LoginEvent.from_ecs_dict(ecs)
    assert ev_from_ecs.ip_address == alert.event.ip_address
    assert ev_from_ecs.country == alert.event.country
    assert ev_from_ecs.user_id == alert.event.user_id

    ev_from_splunk = LoginEvent.from_splunk_dict(hec)
    assert ev_from_splunk.ip_address == alert.event.ip_address
    assert ev_from_splunk.country == alert.event.country
    assert ev_from_splunk.user_id == alert.event.user_id

    # Auto-detect custom payload factory
    custom_ecs = SyntheticAttackFactory.from_custom_payload(
        ecs,
        user_id="override-user",
        default_timestamp=datetime(2026, 1, 1, 12, 0, 0),
    )
    assert custom_ecs.source == "custom"
    assert custom_ecs.user_id == "override-user"


def test_live_attack_injection_triggers_alert_and_does_not_poison_model(
    siem_user_workspace: dict[str, str],
) -> None:
    """Injected Impossible Travel and Bot/Legacy UA events trigger ALERT/BLOCK and skip weight updates."""
    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    parquet_path = siem_user_workspace["parquet"]

    source = ParquetReplaySource(parquet_path, replay_all=True)
    detector = StreamingDetector(
        siem_meta,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        enable_rule_escalation=True,
    )
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])
    # Stream through warmup so detector enters MONITORING
    engine.run_all(max_events=siem_meta["warmup_events"])
    assert detector.current_phase == "MONITORING"

    steps_before = detector.train_steps
    buf_before = list(detector._adaptive_buffer)

    # Inject impossible travel -> must alert and NOT update model or adaptive buffer
    travel_evs = SyntheticAttackFactory.impossible_travel(
        user_id=source.user_id,
        last_timestamp=detector.last_timestamp,
        home_country=detector.home_country,
    )
    engine.inject(travel_evs)
    travel_alert = engine.step()
    assert travel_alert is not None
    assert travel_alert.tier in ("ALERT", "BLOCK")
    assert travel_alert.model_updated is False
    assert detector.train_steps == steps_before
    assert list(detector._adaptive_buffer) == buf_before
    assert len(travel_alert.triggered_rules) >= 1
    assert len(travel_alert.top_reasons) >= 1

    # Inject bot / legacy UA -> must also alert and skip weight update
    bot_evs = SyntheticAttackFactory.bot_legacy_ua(
        user_id=source.user_id,
        last_timestamp=detector.last_timestamp,
        home_country=detector.home_country,
    )
    engine.inject(bot_evs)
    bot_alert = engine.step()
    assert bot_alert is not None
    assert bot_alert.tier in ("ALERT", "BLOCK")
    assert bot_alert.model_updated is False
    assert detector.train_steps == steps_before
    assert len(bot_alert.triggered_rules) >= 1


@pytest.mark.parametrize("siem_format", ["ecs", "splunk"])
def test_cli_simulate_trains_from_scratch_and_emits_valid_jsonl(
    siem_user_workspace: dict[str, str],
    tmp_path: Path,
    siem_format: str,
) -> None:
    """CLI `simulate` trains from scratch using only --parquet (no Model Studio dirs) and writes JSONL."""
    out_file = tmp_path / f"alerts_{siem_format}.jsonl"
    cli_main(
        [
            "simulate",
            "--parquet",
            siem_user_workspace["parquet"],
            "--seq-len",
            "6",
            "--warmup-events",
            "10",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--format",
            siem_format,
            "--output",
            str(out_file),
            "--inject",
            "impossible_travel",
            "--adaptive-window",
            "20",
            "--max-events",
            "15",
        ]
    )

    lines = [ln for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 15
    docs = [json.loads(ln) for ln in lines]
    injected_doc = docs[10]
    if siem_format == "ecs":
        assert injected_doc["ecs"]["version"] == "8.11.0"
        assert injected_doc["rba_lstm"]["attack_scenario"] == "impossible_travel"
    else:
        assert injected_doc["sourcetype"] == "rba_lstm:alert"
        assert injected_doc["event"]["attack_scenario"] == "impossible_travel"


def test_audit_edge_cases_out_of_order_nulls_datetime_and_boundaries(tmp_path: Path) -> None:
    """Edge-case regression tests covering out-of-order streams, native Datetime Parquet, nulls, and boundaries."""
    from core.decision import DecisionConfig, decide_window
    from core.extract import resolve_csv_path
    from core.siem import parse_timestamp

    # 1. Out-of-order stream event must NOT trigger fast_country_switch or rewind prev_timestamp
    state = StreamFeatureState(fail_window=5, fast_switch_sec=7200)
    ev_later = LoginEvent(
        timestamp=datetime(2026, 1, 1, 12, 0, 0),
        user_id="u1",
        ip_address="1.2.3.4",
        country="US",
        region="CA",
        city="LA",
        asn="100",
        user_agent="Mozilla/5.0",
        browser="Chrome 120",
        os_name="Windows 10",
        device_type="desktop",
        login_successful=True,
    )
    ev_older = LoginEvent(
        timestamp=datetime(2026, 1, 1, 11, 55, 0),
        user_id="u1",
        ip_address="5.6.7.8",
        country="RU",
        region="Moscow",
        city="Moscow",
        asn="200",
        user_agent="Mozilla/5.0",
        browser="Chrome 120",
        os_name="Windows 10",
        device_type="desktop",
        login_successful=True,
    )
    state.update_and_extract(ev_later)
    feats_older, _ = state.update_and_extract(ev_older)
    assert feats_older["fast_country_switch"] == 0.0
    assert state.prev_timestamp == ev_later.timestamp

    # 2. Invalid timestamp raises ValueError
    with pytest.raises(ValueError):
        parse_timestamp("not-a-timestamp")

    # 3. Missing explicit --csv-path fails fast instead of downloading Kaggle
    with pytest.raises(FileNotFoundError):
        resolve_csv_path(str(tmp_path / "does_not_exist.csv"))

    # 4. Native Parquet Datetime column + null Login Successful + 1-login replay work cleanly
    dt_parquet = tmp_path / "native_dt.parquet"
    df_dt = pl.DataFrame(
        {
            "Login Timestamp": [datetime(2026, 1, 1, 10, 0, 0)],
            "User ID": [123],
            "IP Address": ["10.0.0.1"],
            "Country": ["US"],
            "Region": ["-"],
            "City": ["-"],
            "ASN": [15169],
            "User Agent String": ["Mozilla/5.0"],
            "Browser Name and Version": ["Chrome 120.0"],
            "OS Name and Version": ["Windows 10"],
            "Device Type": ["desktop"],
            "Login Successful": [None],
            "Is Account Takeover": [False],
            "Is Attack IP": [False],
        },
        schema_overrides={"Login Successful": pl.Boolean},
    )
    df_dt.write_parquet(dt_parquet)

    built = build_features(df_dt, fail_window=5, fast_switch_sec=7200)
    assert built["Login Successful"].null_count() == 0
    assert built["Login Successful"][0] == 0

    src_one = ParquetReplaySource(str(dt_parquet), val_end_idx=0)
    assert src_one.peek_remaining() == 1
    assert src_one.next_event() is not None
    assert src_one.next_event() is None

    # Empty Parquet replay returns None cleanly
    empty_parquet = tmp_path / "empty.parquet"
    df_dt.clear().write_parquet(empty_parquet)
    src_empty = ParquetReplaySource(str(empty_parquet), val_end_idx=0)
    assert src_empty.peek_remaining() == 0
    assert src_empty.next_event() is None

    # 5. Zero-spread validation (val_std == 0) does not mark equal score as BLOCK
    dec = decide_window(
        score=0.5,
        percentile=0.5,
        val_mean=0.5,
        val_std=0.0,
        config=DecisionConfig.from_sigma(3.0, mode="sigma", enable_rule_escalation=False),
    )
    assert dec["tier"] == "ALLOW"


def test_adaptive_threshold_updates_on_allow_during_monitoring(
    siem_user_workspace: dict[str, str],
) -> None:
    """In MONITORING phase, ALLOW events update both model weights and the adaptive baseline buffer."""
    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    parquet_path = siem_user_workspace["parquet"]

    source = ParquetReplaySource(parquet_path, replay_all=True)
    detector = StreamingDetector(
        siem_meta,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        sigma=3.0,
        adaptive_threshold=True,
        adaptive_window=20,
    )
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])
    engine.run_all(max_events=siem_meta["warmup_events"])

    allow_alert = None
    for _ in range(15):
        candidate = engine.step()
        if candidate is None:
            break
        if candidate.tier == "ALLOW":
            allow_alert = candidate
            break
    assert allow_alert is not None, "Expected at least one ALLOW event in monitoring stream"
    assert allow_alert.model_updated is True
    assert detector._adaptive_buffer[-1] == pytest.approx(allow_alert.score)


def test_cli_rejects_invalid_adaptive_window_and_chart_log_adaptive(
    siem_user_workspace: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI rejects --adaptive-window < 10 and live chart handles log scale + 0.0 scores + adaptive line."""
    import pandas as pd

    from app.utils import charts

    with pytest.raises(SystemExit):
        cli_main(
            [
                "simulate",
                "--parquet",
                siem_user_workspace["parquet"],
                "--adaptive-window",
                "5",
            ]
        )

    captured: dict = {}

    def _fake_echarts(option: dict, **_kwargs) -> None:
        captured["option"] = option

    monkeypatch.setattr(charts.st, "echarts_chart", _fake_echarts)
    df = pd.DataFrame(
        {
            "event_idx": [0, 1, 2],
            "score": [0.0, 0.25, 120.0],
            "threshold": [0.0, 0.5, 0.55],
            "tier": ["ALLOW", "ALLOW", "BLOCK"],
            "source": ["replay", "replay", "injected"],
        }
    )
    charts.render_siem_live_timeline(
        df,
        thresholds={"MFA": 0.2, "ALERT": 0.55, "BLOCK": 0.9},
        scoring_mode="mahalanobis",
        adaptive_threshold=True,
        log_scale=True,
    )
    opt = captured["option"]
    assert opt["yAxis"]["type"] == "log"
    assert len(opt["series"]) == 2
    assert (opt["dataset"]["source"]["score"] >= 1e-6).all()
    assert (opt["dataset"]["source"]["threshold"] >= 1e-6).all()


@pytest.mark.parametrize("adaptive_threshold", [True, False])
def test_mahalanobis_activates_after_short_warmup_without_block_deadlock(
    siem_user_workspace: dict[str, str],
    adaptive_threshold: bool,
) -> None:
    """Mahalanobis must backfill its baseline on activation instead of comparing against MSE thresholds."""
    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    detector = StreamingDetector(
        siem_meta,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        lr=0.01,
        seed=42,
        sigma=3.0,
        scoring_mode="mahalanobis",
        adaptive_threshold=adaptive_threshold,
    )
    source = ParquetReplaySource(siem_user_workspace["parquet"], replay_all=True)
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])

    emitted = engine.run_all(max_events=80)
    assert emitted == 80
    assert detector.has_mahalanobis_stats

    maha_alerts = [a for a in sink.alerts if a.scoring_mode == "mahalanobis"]
    assert len(maha_alerts) >= 15
    allow_count = sum(1 for a in maha_alerts if a.tier == "ALLOW")
    assert allow_count >= len(maha_alerts) // 2


def test_cli_simulate_inject_runs_after_warmup_with_replay_timestamp(
    siem_user_workspace: dict[str, str],
    tmp_path: Path,
) -> None:
    """CLI --inject must fire after warmup using the replay's real timestamp, not datetime.now()."""
    out_file = tmp_path / "injected_ecs.jsonl"
    cli_main(
        [
            "simulate",
            "--parquet",
            siem_user_workspace["parquet"],
            "--warmup-events",
            "20",
            "--max-events",
            "30",
            "--inject",
            "impossible_travel",
            "--output",
            str(out_file),
        ]
    )
    docs = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(docs) == 30

    injected_docs = [d for d in docs if d["rba_lstm"]["source"] == "injected"]
    assert len(injected_docs) == 1
    inj = injected_docs[0]
    assert inj["rba_lstm"]["event_index"] == 20
    assert inj["rba_lstm"]["phase"] == "MONITORING"
    assert inj["rba_lstm"]["rba_tier"] in ("ALERT", "BLOCK")
    assert inj["@timestamp"].startswith("2024-")


@pytest.mark.parametrize("scoring_mode", ["mse", "mahalanobis"])
def test_soc_analyst_feedback_scenarios_fn_fp_and_default(
    siem_user_workspace: dict[str, str],
    scoring_mode: str,
) -> None:
    """Simulate SOC analyst tagging for False Negative, False Positive, and TP/TN Default."""
    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    parquet_path = siem_user_workspace["parquet"]

    source = ParquetReplaySource(parquet_path, replay_all=True)
    detector = StreamingDetector(
        siem_meta,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        lr=0.01,
        seed=42,
        sigma=3.0,
        scoring_mode=scoring_mode,
        feedback_grad_steps=8,
    )
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])

    # Run through warmup + a few monitoring events
    engine.run_all(max_events=siem_meta["warmup_events"] + 5)
    assert detector.current_phase == "MONITORING"

    # --- Scenario 3: TP/TN (Default) confirmation ---
    normal_alerts = [a for a in sink.alerts if a.phase == "MONITORING" and a.tier == "ALLOW"]
    assert normal_alerts, "Expected at least one ALLOW event in MONITORING"
    default_idx = normal_alerts[0].event_index
    steps_before_default = detector.train_steps

    res_default = engine.tag_event(default_idx, "default")
    assert res_default["tag"] == "default"
    assert res_default["action"] == "confirmed_default"
    assert detector.train_steps == steps_before_default
    assert default_idx not in detector._feedback_tags

    # --- Scenario 1: SOC Analyst tags an ALLOW event as False Negative (missed attack) ---
    fn_idx = normal_alerts[-1].event_index
    assert any(w[0] == fn_idx for w in detector._replay_windows)
    res_fn = engine.tag_event(fn_idx, "false_negative")
    assert res_fn["tag"] == "false_negative"
    assert res_fn["action"] == "purged_and_penalized_fn"
    assert not any(w[0] == fn_idx for w in detector._replay_windows)
    assert any(w[0] == fn_idx for w in detector._attack_windows)
    assert np.isfinite(res_fn["mse_after"])
    assert res_fn["mse_after"] > res_fn["mse_before"]
    fn_alert = next(a for a in sink.alerts if a.event_index == fn_idx)
    assert fn_alert.analyst_tag == "false_negative"
    assert fn_alert.to_ecs_dict()["rba_lstm"]["analyst_tag"] == "false_negative"
    assert fn_alert.to_splunk_hec_dict()["event"]["analyst_tag"] == "false_negative"

    # Re-applying the same FN tag is idempotent (no extra gradient steps)
    steps_after_fn = detector.train_steps
    res_fn_again = engine.tag_event(fn_idx, "false_negative")
    assert res_fn_again["action"] == "already_tagged"
    assert res_fn_again["train_loss"] is None
    assert detector.train_steps == steps_after_fn

    # --- Scenario 2: SOC Analyst tags an ALERT/BLOCK event as False Positive (benign) ---
    win_before_attack = [arr.copy() for arr in detector._window_num]
    travel_evs = SyntheticAttackFactory.impossible_travel(
        user_id=source.user_id,
        last_timestamp=detector.last_timestamp,
        home_country=detector.home_country,
    )
    engine.inject(travel_evs)
    alert_ev = engine.step()
    assert alert_ev is not None
    assert alert_ev.tier in ("ALERT", "BLOCK")
    # Flagged attack must be rolled back from the sliding sequence window
    assert len(detector._window_num) == len(win_before_attack) - 1
    assert np.allclose(detector._window_num[-1], win_before_attack[-1])

    fp_idx = alert_ev.event_index
    assert not any(w[0] == fp_idx for w in detector._replay_windows)

    res_fp = engine.tag_event(fp_idx, "false_positive")
    assert res_fp["tag"] == "false_positive"
    assert res_fp["action"] == "trained_fp_as_normal"
    assert any(w[0] == fp_idx for w in detector._replay_windows)
    assert np.isfinite(res_fp["mse_after"])
    assert res_fp["mse_after"] < res_fp["mse_before"]
    fp_alert = next(a for a in sink.alerts if a.event_index == fp_idx)
    assert fp_alert.analyst_tag == "false_positive"

    # Re-applying the same FP tag is idempotent
    steps_after_fp = detector.train_steps
    res_fp_again = engine.tag_event(fp_idx, "false_positive")
    assert res_fp_again["action"] == "already_tagged"
    assert detector.train_steps == steps_after_fp

    # --- Revert FN back to TP/TN (Default) ---
    res_revert = engine.tag_event(fn_idx, "default")
    assert res_revert["action"] == "reverted_to_default"
    assert not any(w[0] == fn_idx for w in detector._attack_windows)
    assert fn_idx not in detector._feedback_tags
    assert detector._feedback_tags == {fp_idx: "false_positive"}


def test_purging_all_replay_windows_clears_stale_baselines(
    siem_user_workspace: dict[str, str],
) -> None:
    """Purging replay windows below 10 (and to 0) must clear stale Mahalanobis and MSE baselines."""
    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    parquet_path = siem_user_workspace["parquet"]

    source = ParquetReplaySource(parquet_path, replay_all=True)
    detector = StreamingDetector(
        siem_meta,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        scoring_mode="mahalanobis",
        replay_buffer_size=10,
    )
    engine = SIEMSimulationEngine(source=source, detector=detector)
    engine.run_all(max_events=siem_meta["warmup_events"])
    assert detector.has_mahalanobis_stats

    # Purge one replay window -> drops below 10, so Mahalanobis stats must be cleared
    ids = [w[0] for w in detector._replay_windows]
    engine.tag_event(ids[0], "false_negative")
    assert not detector.has_mahalanobis_stats
    assert len(detector._calibrated_maha_errors) == 0

    # Purge remaining replay windows -> all calibrated baselines must be cleared
    for eid in ids[1:]:
        engine.tag_event(eid, "false_negative")
    assert len(detector._replay_windows) == 0
    assert len(detector._calibrated_mse_errors) == 0
    assert detector.tier_thresholds["ALERT"] == 0.0


def test_auto_soc_analyst_tags_fp_and_fn_during_replay(
    siem_user_workspace: dict[str, str],
) -> None:
    """Automated SOC analyst inspects ground-truth post-scoring to auto-tag FP and FN without leaking labels to inference."""
    from dataclasses import replace

    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    parquet_path = siem_user_workspace["parquet"]

    source = ParquetReplaySource(parquet_path, replay_all=True)
    detector = StreamingDetector(
        siem_meta,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        lr=0.01,
        seed=42,
        sigma=3.0,
        enable_rule_escalation=True,
    )
    sink = InMemorySink()
    engine = SIEMSimulationEngine(
        source=source,
        detector=detector,
        sinks=[sink],
        auto_soc_analyst=True,
    )

    # Warmup events must stay default even with auto_soc_analyst=True
    engine.run_all(max_events=siem_meta["warmup_events"])
    assert all(a.analyst_tag == "default" for a in sink.alerts)

    # 1. Benign event that triggers ALERT/BLOCK (false positive) -> auto-tagged FP & admitted to replay
    fp_event = replace(
        SyntheticAttackFactory.impossible_travel(
            user_id=source.user_id,
            last_timestamp=detector.last_timestamp,
            home_country=detector.home_country,
        )[0],
        source="replay",
        ground_truth_ato=False,
        is_attack_ip=False,
    )
    engine.inject(fp_event)
    fp_alert = engine.step()
    assert fp_alert is not None
    assert fp_alert.tier in ("ALERT", "BLOCK")
    assert fp_alert.analyst_tag == "false_positive"
    assert fp_alert.model_updated is True
    assert fp_alert.train_loss is not None
    assert sink.alerts[-1].analyst_tag == "false_positive"
    assert any(w[0] == fp_alert.event_index for w in detector._replay_windows)

    # 2. Normal-looking event with ground_truth_ato=True scored as ALLOW (false negative) -> auto-tagged FN & purged
    next_normal = source.next_event()
    assert next_normal is not None
    fn_event = replace(next_normal, ground_truth_ato=True, is_attack_ip=False)
    engine.inject(fn_event)
    fn_alert = engine.step()
    assert fn_alert is not None
    assert fn_alert.tier == "ALLOW"
    assert fn_alert.analyst_tag == "false_negative"
    assert sink.alerts[-1].analyst_tag == "false_negative"
    assert not any(w[0] == fn_alert.event_index for w in detector._replay_windows)
    assert any(w[0] == fn_alert.event_index for w in detector._attack_windows)

    # 3. True positive (injected attack caught as ALERT/BLOCK) -> stays default
    tp_ev = SyntheticAttackFactory.bot_legacy_ua(
        user_id=source.user_id,
        last_timestamp=detector.last_timestamp,
        home_country=detector.home_country,
    )
    engine.inject(tp_ev)
    tp_alert = engine.step()
    assert tp_alert is not None
    assert tp_alert.tier in ("ALERT", "BLOCK")
    assert tp_alert.analyst_tag == "default"


def test_stability_guardrails_anchor_clamp_contamination_ttl_and_sampling(
    siem_user_workspace: dict[str, str],
) -> None:
    """Verify frozen anchor, adaptive clamping, delayed FN contamination purge, FN TTL, feedback LR, and replay sampling."""
    siem_meta = load_siem_meta(siem_user_workspace["siem_dir"])
    parquet_path = siem_user_workspace["parquet"]

    source = ParquetReplaySource(parquet_path, replay_all=True)
    detector = StreamingDetector(
        siem_meta,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        lr=0.01,
        seed=42,
        sigma=3.0,
        adaptive_threshold=True,
        threshold_clamp_min=0.8,
        threshold_clamp_max=1.5,
        fn_ttl=2,
        feedback_lr_scale=0.25,
    )
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])

    # Warmup + several monitoring events so sliding windows overlap
    engine.run_all(max_events=siem_meta["warmup_events"] + 12)
    anchor_before = detector._calibrated_mse_errors.copy()
    anchor_alert_thr = detector.static_alert_threshold
    assert len(anchor_before) >= 5 and anchor_alert_thr > 0.0

    # 1. Adaptive threshold clamping: force extreme adaptive buffer values and verify clamping to anchor band
    saved_buf = list(detector._adaptive_mse_buffer)
    detector._adaptive_mse_buffer.clear()
    detector._adaptive_mse_buffer.extend([1e-6] * 10)
    assert detector.tier_thresholds["ALERT"] == pytest.approx(anchor_alert_thr * 0.8)
    detector._adaptive_mse_buffer.clear()
    detector._adaptive_mse_buffer.extend([1e4] * 10)
    assert detector.tier_thresholds["ALERT"] == pytest.approx(anchor_alert_thr * 1.5)
    detector._adaptive_mse_buffer.clear()
    detector._adaptive_mse_buffer.extend(saved_buf)

    # 2. Delayed FN contamination purge: pick an earlier ALLOW event that appears in subsequent windows
    allow_events = [a.event_index for a in sink.alerts if a.phase == "MONITORING" and a.tier == "ALLOW"]
    assert len(allow_events) >= 4
    delayed_fn_idx = allow_events[0]
    contaminated_before = [w[0] for w in detector._replay_windows if delayed_fn_idx in w[3]]
    assert len(contaminated_before) >= 2, "Expected delayed event to contaminate multiple subsequent windows"

    buf_len_before = len(detector._adaptive_mse_buffer)
    engine.tag_event(delayed_fn_idx, "false_negative")

    # Static anchor must remain frozen after feedback; contaminated windows must be purged from replay & adaptive buffers
    np.testing.assert_array_equal(detector._calibrated_mse_errors, anchor_before)
    assert not any(delayed_fn_idx in w[3] for w in detector._replay_windows)
    assert not any(delayed_fn_idx in ids for ids in detector._adaptive_mse_ids)
    assert len(detector._adaptive_mse_buffer) < buf_len_before
    # Base optimizer LR must be restored after feedback_lr_scale
    assert detector.optimizer.param_groups[0]["lr"] == pytest.approx(0.01)

    # 3. FN TTL expiry: fn_ttl=2 expires after 2 normal online training steps
    assert any(w[0] == delayed_fn_idx for w in detector._attack_windows)
    normal_steps = 0
    for _ in range(15):
        al = engine.step()
        if al is None:
            break
        if al.model_updated:
            normal_steps += 1
        if normal_steps >= 2:
            break
    assert normal_steps >= 2
    assert not any(w[0] == delayed_fn_idx for w in detector._attack_windows)

    # 4. Random replay sampling draws from earlier than the tail batch_size
    assert len(detector._replay_windows) > detector.batch_size
    tail_ids = {w[0] for w in list(detector._replay_windows)[-detector.batch_size :]}
    sampled_ids: set[int] = set()
    for _ in range(10):
        sampled_ids.update(w[0] for w in detector._sample_replay_batch(focus_latest=True))
    assert len(sampled_ids - tail_ids) > 0, "Expected random replay sampling to include older windows"


def test_cli_simulate_guardrail_flags_and_validation(
    siem_user_workspace: dict[str, str],
    tmp_path: Path,
) -> None:
    """CLI simulate accepts valid guardrail flags and rejects invalid bounds."""
    out_file = tmp_path / "guardrails.jsonl"
    cli_main(
        [
            "simulate",
            "--parquet",
            siem_user_workspace["parquet"],
            "--warmup-events",
            "10",
            "--max-events",
            "15",
            "--threshold-clamp-min",
            "0.6",
            "--threshold-clamp-max",
            "2.5",
            "--fn-ttl",
            "10",
            "--feedback-lr-scale",
            "0.4",
            "--output",
            str(out_file),
        ]
    )
    assert len([ln for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]) == 15

    with pytest.raises(SystemExit):
        cli_main(
            [
                "simulate",
                "--parquet",
                siem_user_workspace["parquet"],
                "--threshold-clamp-min",
                "2.0",
                "--threshold-clamp-max",
                "1.0",
            ]
        )
    with pytest.raises(SystemExit):
        cli_main(
            [
                "simulate",
                "--parquet",
                siem_user_workspace["parquet"],
                "--fn-ttl",
                "-1",
            ]
        )
    with pytest.raises(SystemExit):
        cli_main(
            [
                "simulate",
                "--parquet",
                siem_user_workspace["parquet"],
                "--feedback-lr-scale",
                "0",
            ]
        )


def test_siem_live_timeline_distinguishes_tp_fp_fn(monkeypatch: pytest.MonkeyPatch) -> None:
    """render_siem_live_timeline renders distinct TP, FP, and FN scatter series when outcome column is present."""
    import pandas as pd

    from app.utils import charts

    captured: dict = {}
    monkeypatch.setattr(charts.st, "echarts_chart", lambda option, **_kw: captured.__setitem__("option", option))

    df = pd.DataFrame(
        {
            "event_idx": [0, 1, 2, 3],
            "score": [0.1, 2.5, 1.8, 0.2],
            "threshold": [0.5, 0.5, 0.5, 0.5],
            "tier": ["ALLOW", "BLOCK", "ALERT", "ALLOW"],
            "source": ["replay", "injected", "replay", "replay"],
            "outcome": ["", "TP", "FP", "FN"],
        }
    )
    charts.render_siem_live_timeline(
        df,
        thresholds={"MFA": 0.3, "ALERT": 0.5, "BLOCK": 0.8},
        scoring_mode="mse",
        adaptive_threshold=True,
    )
    series_by_name = {s["name"]: s for s in captured["option"]["series"]}
    assert {"TP", "FP", "FN"} <= set(series_by_name)
    assert series_by_name["TP"]["data"] == [["1", 2.5]]
    assert series_by_name["FP"]["data"] == [["2", 1.8]]
    assert series_by_name["FN"]["data"] == [["3", 0.2]]
    assert len({series_by_name[k]["symbol"] for k in ("TP", "FP", "FN")}) == 3
    assert len({series_by_name[k]["itemStyle"]["color"] for k in ("TP", "FP", "FN")}) == 3



