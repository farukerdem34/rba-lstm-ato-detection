"""Tests for elastic causal features: IPv6, CV floor, Dirichlet surprisal, ToD Von Mises, and parity."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from core.features.engine import (
    CausalStreamState,
    FeatureEngine,
    _compute_causal_dirichlet_surprisal,
    _compute_causal_welford_zscore,
)
from core.features.parsing import (
    extract_browser_family,
    extract_ip_subnet,
    extract_os_family,
    parse_timestamp_column,
    parse_timestamp_value,
)
from core.presets import rba_dataset_profile, transaction_fraud_profile


def test_ipv6_and_ipv4_subnet_extraction() -> None:
    assert extract_ip_subnet("192.168.1.42") == "192.168"
    assert extract_ip_subnet("10.0.255.1") == "10.0"
    assert extract_ip_subnet("2001:0db8:85a3:0000:0000:8a2e:0370:7334") == "2001:db8::/32"
    assert extract_ip_subnet("2001:db8:1234::1") == "2001:db8::/32"
    assert extract_ip_subnet("::ffff:192.168.1.10") == "192.168"
    assert extract_ip_subnet(None) == "0.0"
    assert extract_ip_subnet("not-an-ip") == "0.0"


def test_parse_timestamp_value_epochs_bool_nan_and_numeric_strings() -> None:
    expected = datetime(2023, 11, 14, 22, 13, 20)
    assert parse_timestamp_value(1_700_000_000) == expected
    assert parse_timestamp_value(1_700_000_000_000) == expected
    assert parse_timestamp_value(1_700_000_000_000_000) == expected
    assert parse_timestamp_value(1_700_000_000_000_000_000) == expected
    assert parse_timestamp_value("1700000000") == expected
    assert parse_timestamp_value("1700000000000") == expected
    assert parse_timestamp_value("1700000000000000") == expected
    assert parse_timestamp_value("1700000000000000000") == expected
    assert parse_timestamp_value("20250101") == datetime(2025, 1, 1, 0, 0, 0)

    for bad in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            parse_timestamp_value(bad)


def test_parse_timestamp_column_vectorized_iso_without_format() -> None:
    from core.schema import ColumnSpec, DatasetProfile

    profile = DatasetProfile(
        profile_id="vec_ts",
        name="Vec TS",
        timestamp_col="ts",
        columns=(ColumnSpec("ts", dtype="timestamp"),),
    )
    df = pl.DataFrame({"ts": ["2025-05-01T12:00:00Z", "2025-05-01T10:00:00Z"]})
    out = parse_timestamp_column(df, profile)
    assert out["ts"].to_list() == [datetime(2025, 5, 1, 10, 0, 0), datetime(2025, 5, 1, 12, 0, 0)]


def test_ua_browser_and_os_priority_order() -> None:
    edge_ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0"
    assert extract_browser_family(None, edge_ua) == "edge"
    chrome_ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
    assert extract_browser_family(None, chrome_ua) == "chrome"
    safari_ua = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_2) AppleWebKit/605.1.15 Version/17.2 Safari/605.1.15"
    assert extract_browser_family(None, safari_ua) == "safari"

    android_ua = "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/120.0.0.0 Mobile Safari/537.36"
    assert extract_os_family(None, android_ua) == "android"
    ios_ua = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_2 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1"
    assert extract_os_family(None, ios_ua) == "ios"
    linux_ua = "Mozilla/5.0 (X11; Linux x86_64; rv:122.0) Gecko/20100101 Firefox/122.0"
    assert extract_os_family(None, linux_ua) == "linux"


def test_local_file_connector_reads_tsv_with_tab_separator(tmp_path) -> None:
    from core.connectors import LocalFileConnector

    tsv_path = tmp_path / "events.tsv"
    tsv_path.write_text("ts\tuser\tamount\n2025-01-01T00:00:00Z\talice\t42.5\n", encoding="utf-8")
    df = LocalFileConnector(str(tsv_path)).resolve().collect()
    assert df.columns == ["ts", "user", "amount"]
    assert df["user"][0] == "alice"
    assert df["amount"][0] == 42.5


def test_cv_floor_on_large_magnitude_near_constant() -> None:
    # Mean ~ 1e6, tiny jitter 1e-3 -> without CV floor, std=1e-3 would give huge z-score for 1.0 shift
    # With CV floor: sigma_floor = max(1e-3, 1e-4 * 1e6) = 100.0 -> z-score for +1.0 shift is 0.01
    vals = np.array([1_000_000.0] * 10 + [1_000_001.0], dtype=np.float64)
    ts = np.arange(11, dtype=np.float64) * 60.0
    z = _compute_causal_welford_zscore(vals, timestamps=ts)
    assert z[-1] == pytest.approx(0.01, abs=1e-4)


def test_dirichlet_surprisal_entropy_sensitivity_and_decay() -> None:
    # Repeated category has low surprisal; unseen category has higher surprisal
    vals = ["DE"] * 20 + ["KP"]
    ts = np.arange(21, dtype=np.float64) * 3600.0
    surp = _compute_causal_dirichlet_surprisal(vals, ts)
    assert surp[19] < surp[20]
    assert 0.0 <= surp[20] <= 10.0

    # After 90 days (3 half-lives), old counts decay by 1/8, so "DE" surprisal increases vs 1 hour later
    ts_decay = np.array([0.0] * 10 + [10 * 3600.0, 90 * 86400.0], dtype=np.float64)
    surp_short = _compute_causal_dirichlet_surprisal(["DE"] * 11, ts_decay[:11])
    surp_long = _compute_causal_dirichlet_surprisal(["DE"] * 10 + ["US", "DE"], ts_decay)
    assert surp_long[-1] > surp_short[-1]


def test_bimodal_tod_surprisal_flags_3am() -> None:
    profile = rba_dataset_profile()
    engine = FeatureEngine(profile)
    base = datetime(2025, 6, 2, 0, 0, 0)  # Monday
    rows = []
    for day in range(10):
        d = base + timedelta(days=day)
        if d.weekday() < 5:
            rows.append({"Login Timestamp": d.replace(hour=9, minute=0), "IP Address": "1.2.3.4", "Country": "DE"})
            rows.append({"Login Timestamp": d.replace(hour=21, minute=0), "IP Address": "1.2.3.4", "Country": "DE"})
    # Normal 09:00 vs anomalous 03:00 AM on weekday
    rows.append({"Login Timestamp": datetime(2025, 6, 16, 9, 0), "IP Address": "1.2.3.4", "Country": "DE"})
    rows.append({"Login Timestamp": datetime(2025, 6, 17, 3, 0), "IP Address": "1.2.3.4", "Country": "DE"})

    df = pl.DataFrame(rows)
    out = engine.transform_batch(df)
    surp_9am = float(out["causal_tod_surprisal"][-2])
    surp_3am = float(out["causal_tod_surprisal"][-1])
    assert surp_3am > surp_9am + 2.0
    assert surp_3am <= 8.0


def test_batch_stream_parity_and_state_roundtrip() -> None:
    profile = transaction_fraud_profile()
    engine = FeatureEngine(profile)
    base = datetime(2025, 6, 1, 8, 0, 0)
    df = pl.DataFrame(
        {
            "timestamp": [base + timedelta(hours=3 * i) for i in range(15)],
            "account_id": ["acct_1"] * 15,
            "amount": [50.0 + (i % 3) * 10.0 for i in range(14)] + [5000.0],
            "currency": ["EUR"] * 14 + ["USD"],
            "merchant_category": ["grocery", "cafe", "transit"] * 5,
            "merchant_id": [f"m_{i % 4}" for i in range(14)] + ["m_new"],
            "country": ["DE"] * 14 + ["US"],
            "channel": ["pos"] * 14 + ["online"],
            "is_fraud": [0] * 14 + [1],
        }
    )

    batch_df = engine.transform_batch(df)
    stream = CausalStreamState(profile, engine.plan)
    rows = df.to_dicts()

    for i, row in enumerate(rows):
        if i == 7:
            # Round-trip state mid-stream
            state_dict = stream.to_state_dict()
            stream = CausalStreamState.from_state_dict(state_dict)
        s_num, _ = stream.update_and_extract(row)
        for col in engine.plan.num_cols:
            assert s_num[col] == pytest.approx(float(batch_df[col][i]), abs=1e-9), f"Mismatch at row {i} col {col}"


def test_zero_future_leakage() -> None:
    profile = rba_dataset_profile()
    engine = FeatureEngine(profile)
    base = datetime(2025, 6, 1, 9, 0, 0)
    df1 = pl.DataFrame(
        {
            "Login Timestamp": [base + timedelta(hours=i) for i in range(5)],
            "IP Address": ["10.0.0.1"] * 5,
            "Country": ["DE"] * 5,
        }
    )
    df2 = pl.DataFrame(
        {
            "Login Timestamp": [base + timedelta(hours=i) for i in range(5)] + [base + timedelta(hours=10)],
            "IP Address": ["10.0.0.1"] * 5 + ["2001:db8::1"],
            "Country": ["DE"] * 5 + ["KP"],
        }
    )
    out1 = engine.transform_batch(df1)
    out2 = engine.transform_batch(df2).head(5)
    for col in engine.plan.num_cols:
        np.testing.assert_allclose(out1[col].to_numpy(), out2[col].to_numpy(), atol=1e-12)
