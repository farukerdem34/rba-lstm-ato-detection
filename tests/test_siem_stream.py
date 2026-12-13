"""Unit and integration tests for the SIEM streaming simulation engine, parity, schemas, and CLI."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cli.main import main as cli_main
from core.evaluate import compute_test_errors
from core.preprocess import build_features, run_preprocessing
from core.siem import (
    InMemorySink,
    JsonlFileSink,
    LoginEvent,
    ParquetReplaySource,
    SIEMSimulationEngine,
    StreamFeatureState,
    StreamingDetector,
    SyntheticAttackFactory,
)
from core.synthetic import generate_synthetic_user
from core.train import train_model


@pytest.fixture(scope="module")
def trained_user_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Generate a synthetic user, preprocess, and train a tiny LSTM model once for the module."""
    root = tmp_path_factory.mktemp("siem_workspace")
    data_dir = root / "data"
    proc_dir = root / "processed"
    model_dir = root / "model"

    _, parquet_path = generate_synthetic_user(
        num_logins=140,
        scenario="impossible_travel",
        seed=42,
        output_dir=str(data_dir),
        synthesizer="heuristic",
    )

    run_preprocessing(
        input_parquet=parquet_path,
        output_dir=str(proc_dir),
        seq_len=6,
        train_ratio=0.8,
        test_buffer=15,
        fail_window=5,
        fast_switch_sec=7200,
    )
    train_model(
        data_dir=str(proc_dir),
        output_dir=str(model_dir),
        epochs=4,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        batch_size=16,
        lr=0.01,
        patience=3,
        seed=42,
        device_arg="cpu",
    )
    return {
        "root": str(root),
        "parquet": parquet_path,
        "processed": str(proc_dir),
        "model": str(model_dir),
    }


def test_stream_features_match_batch_preprocess(trained_user_workspace: dict[str, str]) -> None:
    """StreamFeatureState must match core.preprocess.build_features() within 1e-6 on all features."""
    parquet_path = trained_user_workspace["parquet"]
    with open(Path(trained_user_workspace["processed"]) / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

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
def test_streaming_detector_matches_batch_evaluation(
    trained_user_workspace: dict[str, str],
    scoring_mode: str,
) -> None:
    """StreamingDetector scores on Test events must match batch compute_test_errors()."""
    proc_dir = trained_user_workspace["processed"]
    model_dir = trained_user_workspace["model"]
    parquet_path = trained_user_workspace["parquet"]

    batch_eval = compute_test_errors(
        data_dir=proc_dir,
        model_dir=model_dir,
        batch_size=16,
        scoring_mode=scoring_mode,
    )
    meta = batch_eval["meta"]
    val_end_idx = int(meta["splits"]["val_end_idx"])
    seq_len = int(meta["seq_len"])

    source = ParquetReplaySource(parquet_path, val_end_idx=val_end_idx)
    detector = StreamingDetector(
        data_dir=proc_dir,
        model_dir=model_dir,
        sigma=3.0,
        scoring_mode=scoring_mode,
    )
    sink = InMemorySink()
    engine = SIEMSimulationEngine(
        source=source,
        detector=detector,
        sinks=[sink],
        populate_window_on_warmup=False,
    )
    engine.run_all()

    # Non-padded windows begin at index (seq_len - 1), matching batch create_windows() on test_df
    full_window_alerts = [a for a in sink.alerts if not a.is_warmup_padded]
    assert len(full_window_alerts) == len(batch_eval["test_errors"])
    assert len(sink.alerts) - len(full_window_alerts) == seq_len - 1

    stream_scores = np.array([a.score for a in full_window_alerts], dtype=np.float64)
    np.testing.assert_allclose(
        stream_scores,
        batch_eval["test_errors"],
        atol=1e-5,
        rtol=1e-4,
    )


def test_ecs_and_splunk_schema_formatters_and_roundtrip(trained_user_workspace: dict[str, str]) -> None:
    """ECS 8.x and Splunk HEC formatters produce valid SIEM documents and round-trip into LoginEvent."""
    proc_dir = trained_user_workspace["processed"]
    model_dir = trained_user_workspace["model"]
    parquet_path = trained_user_workspace["parquet"]

    with open(Path(proc_dir) / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    source = ParquetReplaySource(parquet_path, val_end_idx=int(meta["splits"]["val_end_idx"]))
    detector = StreamingDetector(data_dir=proc_dir, model_dir=model_dir)
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])
    alert = engine.step()
    assert alert is not None

    ecs = alert.to_ecs_dict()
    assert ecs["ecs"]["version"] == "8.11.0"
    assert ecs["event"]["category"] == ["authentication"]
    assert ecs["user"]["name"] == alert.event.user_id
    assert ecs["source"]["ip"] == alert.event.ip_address
    assert ecs["rba_lstm"]["rba_tier"] == alert.tier
    assert "anomaly_score" in ecs["rba_lstm"]

    hec = alert.to_splunk_hec_dict(index="sec_rba", sourcetype="rba:test")
    assert hec["index"] == "sec_rba"
    assert hec["sourcetype"] == "rba:test"
    assert isinstance(hec["time"], float)
    assert hec["event"]["src_ip"] == alert.event.ip_address
    assert hec["event"]["rba_tier"] == alert.tier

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


def test_live_attack_injection_triggers_alert(trained_user_workspace: dict[str, str]) -> None:
    """Injected Impossible Travel and Bot/Legacy UA events must escalate to ALERT or BLOCK."""
    proc_dir = trained_user_workspace["processed"]
    model_dir = trained_user_workspace["model"]
    parquet_path = trained_user_workspace["parquet"]

    with open(Path(proc_dir) / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    source = ParquetReplaySource(parquet_path, val_end_idx=int(meta["splits"]["val_end_idx"]))
    detector = StreamingDetector(data_dir=proc_dir, model_dir=model_dir, enable_rule_escalation=True)
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])
    engine.warmup()

    # Inject impossible travel
    travel_evs = SyntheticAttackFactory.impossible_travel(
        user_id=source.user_id,
        last_timestamp=detector.last_timestamp,
        home_country=detector.home_country,
    )
    engine.inject(travel_evs)
    travel_alert = engine.step()
    assert travel_alert is not None
    assert travel_alert.tier in ("ALERT", "BLOCK")
    assert len(travel_alert.triggered_rules) >= 1
    assert len(travel_alert.top_reasons) >= 1

    # Inject bot / legacy UA
    bot_evs = SyntheticAttackFactory.bot_legacy_ua(
        user_id=source.user_id,
        last_timestamp=detector.last_timestamp,
        home_country=detector.home_country,
    )
    engine.inject(bot_evs)
    bot_alert = engine.step()
    assert bot_alert is not None
    assert bot_alert.tier in ("ALERT", "BLOCK")
    assert len(bot_alert.triggered_rules) >= 1


@pytest.mark.parametrize("siem_format", ["ecs", "splunk"])
def test_cli_simulate_emits_valid_jsonl(
    trained_user_workspace: dict[str, str],
    tmp_path: Path,
    siem_format: str,
) -> None:
    """CLI `simulate` subcommand writes valid ECS or Splunk HEC JSONL files."""
    out_file = tmp_path / f"alerts_{siem_format}.jsonl"
    cli_main(
        [
            "simulate",
            "--parquet",
            trained_user_workspace["parquet"],
            "--data-dir",
            trained_user_workspace["processed"],
            "--model-dir",
            trained_user_workspace["model"],
            "--format",
            siem_format,
            "--output",
            str(out_file),
            "--inject",
            "impossible_travel",
            "--adaptive-threshold",
            "--adaptive-window",
            "20",
            "--max-events",
            "5",
        ]
    )

    lines = [ln for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 5
    first_doc = json.loads(lines[0])
    if siem_format == "ecs":
        assert first_doc["ecs"]["version"] == "8.11.0"
        assert first_doc["rba_lstm"]["attack_scenario"] == "impossible_travel"
    else:
        assert first_doc["sourcetype"] == "rba_lstm:alert"
        assert first_doc["event"]["attack_scenario"] == "impossible_travel"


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


def test_adaptive_threshold_updates_on_allow_and_ignores_attacks(
    trained_user_workspace: dict[str, str],
) -> None:
    """Adaptive threshold buffer appends ALLOW scores and never lets ALERT/BLOCK spikes poison it."""
    proc_dir = trained_user_workspace["processed"]
    model_dir = trained_user_workspace["model"]
    parquet_path = trained_user_workspace["parquet"]

    with open(Path(proc_dir) / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    source = ParquetReplaySource(parquet_path, val_end_idx=int(meta["splits"]["val_end_idx"]))
    detector = StreamingDetector(
        data_dir=proc_dir,
        model_dir=model_dir,
        sigma=3.0,
        adaptive_threshold=True,
        adaptive_window=20,
    )
    sink = InMemorySink()
    engine = SIEMSimulationEngine(source=source, detector=detector, sinks=[sink])
    engine.warmup()

    # Step until an ALLOW event occurs and assert it is appended to _adaptive_buffer
    allow_alert = None
    for _ in range(15):
        candidate = engine.step()
        if candidate is None:
            break
        if candidate.tier == "ALLOW":
            allow_alert = candidate
            break
    assert allow_alert is not None, "Expected at least one ALLOW event in replay stream"
    assert detector._adaptive_buffer[-1] == pytest.approx(allow_alert.score)

    # Inject an impossible-travel attack -> must be ALERT/BLOCK and NOT appended to _adaptive_buffer
    buf_before = list(detector._adaptive_buffer)
    engine.inject(
        SyntheticAttackFactory.impossible_travel(
            user_id=source.user_id,
            last_timestamp=detector.last_timestamp,
            home_country=detector.home_country,
        )
    )
    attack_alert = engine.step()
    assert attack_alert is not None
    assert attack_alert.tier in ("ALERT", "BLOCK")
    assert list(detector._adaptive_buffer) == buf_before


def test_cli_rejects_invalid_adaptive_window_and_chart_log_adaptive(
    trained_user_workspace: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI rejects --adaptive-window < 10 and live chart handles log scale + 0.0 scores + adaptive line."""
    import pandas as pd

    from app.utils import charts

    with pytest.raises(SystemExit):
        cli_main(
            [
                "simulate",
                "--data-dir",
                trained_user_workspace["processed"],
                "--model-dir",
                trained_user_workspace["model"],
                "--adaptive-threshold",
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
