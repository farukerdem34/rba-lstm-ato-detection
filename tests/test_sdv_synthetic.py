"""Unit and integration tests for SDV 2.2.0 synthetic RBA data generation."""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl
import pytest

from core.evaluate import compute_test_errors, evaluate_predictions
from core.preprocess import build_features, run_preprocessing
from core.sdv_engine import (
    DEVICE_COMBO_COLS,
    GEO_COMBO_COLS,
    prepare_normal_training_frame,
)
from core.synthetic import (
    SCENARIO_CHOICES,
    SYNTHESIZER_CHOICES,
    generate_synthetic_user,
    load_sdv_report,
)
from core.train import train_model

EXPECTED_RBA_COLS = {
    "index",
    "Login Timestamp",
    "User ID",
    "Round-Trip Time [ms]",
    "IP Address",
    "Country",
    "Region",
    "City",
    "ASN",
    "User Agent String",
    "Browser Name and Version",
    "OS Name and Version",
    "Device Type",
    "Login Successful",
    "Is Attack IP",
    "Is Account Takeover",
}


@pytest.mark.parametrize("synthesizer", SYNTHESIZER_CHOICES)
def test_all_synthesizers_schema_chronology_and_reports(tmp_path: Path, synthesizer: str) -> None:
    df, out_path = generate_synthetic_user(
        num_logins=120,
        scenario="impossible_travel",
        synthesizer=synthesizer,
        epochs=10,
        seed=42,
        output_dir=str(tmp_path),
        evaluate=True,
    )
    assert os.path.isfile(out_path)
    assert set(df.columns) == EXPECTED_RBA_COLS
    assert df.height >= 118  # allows minor ATO splice adjustment

    # Strictly chronological timestamps
    ts = df["Login Timestamp"].str.to_datetime("%Y-%m-%d %H:%M:%S%.f")
    diffs = ts.diff().drop_nulls().dt.total_milliseconds()
    assert (diffs >= 0).all(), f"{synthesizer}: timestamps not monotonic!"

    # Exactly 1 ATO event
    assert int(df["Is Account Takeover"].cast(pl.Int8).sum()) == 1

    # Sidecar SDV report exists and passes diagnostic checks
    report = load_sdv_report(out_path)
    assert report is not None
    assert report["synthesizer"] == synthesizer
    if synthesizer != "heuristic":
        assert report["diagnostic_pct"] == 100.0
        assert report["overall_quality_pct"] > 50.0


def test_reference_parquet_zero_ato_leakage_and_cag_integrity(tmp_path: Path) -> None:
    ref_path = Path("data/user_7470558100220665624.parquet")
    if not ref_path.is_file():
        pytest.skip("Reference real user parquet not present in data/")

    ref_df = pl.read_parquet(ref_path)
    normal_train = prepare_normal_training_frame(ref_df)
    # Zero ATO leakage: training frame excludes ATO rows and never carries label columns
    assert len(normal_train) == int((ref_df["Is Account Takeover"].cast(pl.Int8) == 0).sum())
    assert "Is Account Takeover" not in normal_train.columns
    assert "Is Attack IP" not in normal_train.columns

    valid_geo = set(normal_train[GEO_COMBO_COLS[:-1]].itertuples(index=False, name=None))
    valid_dev = set(normal_train[DEVICE_COMBO_COLS].itertuples(index=False, name=None))

    synth_df, out_path = generate_synthetic_user(
        num_logins=180,
        scenario="bot_takeover",
        synthesizer="gaussian_copula",
        reference_parquet=str(ref_path),
        seed=42,
        output_dir=str(tmp_path),
        evaluate=True,
    )

    # Check 100% FixedCombinations consistency on all non-attack rows
    normal_synth = synth_df.filter(~pl.col("Is Attack IP")).to_pandas()
    normal_synth["ASN"] = normal_synth["ASN"].astype(str)
    for row in normal_synth[["Country", "Region", "City", "ASN"]].itertuples(index=False, name=None):
        assert row in valid_geo, f"Invalid geo/ASN combination synthesized: {row}"
    for row in normal_synth[DEVICE_COMBO_COLS].itertuples(index=False, name=None):
        assert row in valid_dev, f"Invalid device/UA combination synthesized: {row}"

    report = load_sdv_report(out_path)
    assert report is not None
    assert report["reference_source"] == ref_path.name
    assert report["diagnostic_pct"] == 100.0
    assert report["overall_quality_pct"] >= 70.0


@pytest.mark.parametrize("scenario", SCENARIO_CHOICES)
def test_all_five_ato_scenarios_produce_expected_signals(tmp_path: Path, scenario: str) -> None:
    df, _ = generate_synthetic_user(
        num_logins=140,
        scenario=scenario,
        synthesizer="gaussian_copula",
        seed=42,
        output_dir=str(tmp_path),
        evaluate=False,
    )
    feat = build_features(df, fail_window=5, fast_switch_sec=7200)
    ato_rows = feat.filter(pl.col("Is Account Takeover") == 1)
    assert ato_rows.height == 1
    ato = ato_rows.to_dicts()[0]

    if scenario == "impossible_travel":
        assert ato["fast_country_switch"] == 1
    elif scenario == "credential_stuffing":
        assert ato["recent_fail_rate_5"] >= 0.6
    elif scenario == "bot_takeover":
        assert ato["is_legacy_or_auto_ua"] == 1
        assert ato["recent_fail_rate_5"] >= 0.6
    elif scenario == "new_device_night":
        assert 2 <= ato["hour"] <= 5
    elif scenario == "session_hijack":
        assert ato["asn_changed"] == 1


def test_sdv_par_end_to_end_with_rba_lstm_pipeline(tmp_path: Path) -> None:
    _, pq_path = generate_synthetic_user(
        num_logins=160,
        scenario="session_hijack",
        synthesizer="par",
        epochs=8,
        seed=42,
        output_dir=str(tmp_path),
        evaluate=True,
    )
    proc_dir = str(tmp_path / "proc")
    model_dir = str(tmp_path / "model")
    run_preprocessing(pq_path, output_dir=proc_dir, seq_len=10, test_buffer=15)
    train_model(proc_dir, model_dir, hidden_dim=16, epochs=4, rnn_type="gru", device_arg="cpu")
    bundle = compute_test_errors(proc_dir, model_dir, scoring_mode="mahalanobis")
    metrics = evaluate_predictions(bundle["test_errors"], bundle["val_errors"], bundle["y_test"], sigma=3.0)
    assert metrics["ato_idx"] is not None
    assert 0.0 <= metrics["ato_percentile"] <= 1.0
