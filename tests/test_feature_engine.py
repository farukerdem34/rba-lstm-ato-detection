"""Tests for composable causal FeatureEngine: batch-stream parity, strict causality, and edge cases."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from core.features import FeatureEngine
from core.features.engine import CausalStreamState
from core.presets import (
    ecs_auth_profile,
    rba_dataset_profile,
    transaction_fraud_profile,
)
from core.profiler import AutoProfiler
from core.schema import ColumnSpec, DatasetProfile


def _assert_batch_stream_parity(df: pl.DataFrame, profile: DatasetProfile) -> None:
    engine = FeatureEngine(profile, fail_window=5, fast_switch_sec=7200)
    batch_df = engine.transform_batch(df)
    stream = engine.create_stream_state()

    # Feed chronologically sorted raw rows (same order batch uses after parse_timestamp_column)
    sorted_raw = batch_df.select([c for c in df.columns if c in batch_df.columns])
    num_cols = engine.num_cols
    cat_cols = engine.cat_cols

    batch_num = batch_df.select(num_cols).to_numpy().astype(np.float64)
    assert np.all(np.isfinite(batch_num)), "Batch features contain NaN or Inf"

    for row_idx, raw_row in enumerate(sorted_raw.to_dicts()):
        s_num, s_cat = stream.update_and_extract(raw_row)
        for col_idx, col_name in enumerate(num_cols):
            b_val = float(batch_num[row_idx, col_idx])
            s_val = float(s_num[col_name])
            assert np.isclose(b_val, s_val, atol=1e-6, rtol=1e-6), (
                f"Parity mismatch at row={row_idx}, col={col_name}: batch={b_val} vs stream={s_val}"
            )
        for cat_name in cat_cols:
            assert s_cat[cat_name] == str(batch_df[cat_name][row_idx]), (
                f"Cat parity mismatch at row={row_idx}, col={cat_name}: "
                f"batch={batch_df[cat_name][row_idx]!r} vs stream={s_cat[cat_name]!r}"
            )


def test_parity_rba_dataset_all_semantic_packs() -> None:
    base = datetime(2025, 1, 10, 8, 0, 0)
    rows = []
    for i in range(30):
        ts = base + timedelta(minutes=25 * i if i != 28 else 25 * 27 + 2)
        rows.append(
            {
                "Login Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S.123"),
                "User ID": 42,
                "IP Address": "10.0.1.5" if i < 25 else f"185.220.101.{i}",
                "Country": "US" if i < 28 else "RU",
                "Region": "-" if i % 4 == 0 else "CA",
                "City": "-" if i % 5 == 0 else "San Jose",
                "ASN": 15169 if i < 28 else 99999,
                "User Agent String": (
                    "Mozilla/5.0 Chrome/120.0" if i < 27 else "python-requests/2.31"
                ),
                "Browser Name and Version": "Chrome 120.0" if i < 27 else "Unknown",
                "OS Name and Version": "Windows 11" if i < 27 else "Windows XP",
                "Device Type": "desktop" if i % 3 else "mobile",
                "Login Successful": not i in (24, 25, 26),
                "Is Attack IP": i >= 28,
                "Is Account Takeover": i == 29,
            }
        )
    df = pl.DataFrame(rows)
    profile = rba_dataset_profile()
    _assert_batch_stream_parity(df, profile)

    engine = FeatureEngine(profile)
    out = engine.transform_batch(df)
    assert out["fast_country_switch"][28] == 1.0
    assert out["is_legacy_or_auto_ua"][27] == 1.0
    assert out["recent_fail_rate"][27] > 0.4


def test_parity_ecs_auth_string_outcomes_and_iso_timestamps() -> None:
    base = datetime(2025, 5, 1, 12, 0, 0)
    df = pl.DataFrame(
        {
            "@timestamp": [(base + timedelta(minutes=10 * i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(20)],
            "user.name": ["alice@corp.io"] * 20,
            "source.ip": ["192.168.10.2"] * 18 + ["45.33.12.9", "45.33.12.9"],
            "source.geo.country_iso_code": ["GB"] * 18 + ["NL", "NL"],
            "source.geo.region_name": ["London"] * 20,
            "source.geo.city_name": ["London"] * 18 + ["Amsterdam", "Amsterdam"],
            "source.as.number": ["2856"] * 18 + ["60781", "60781"],
            "user_agent.original": ["Mozilla/5.0 Firefox/122.0"] * 19 + ["curl/8.4.0"],
            "user_agent.name": ["Firefox 122"] * 19 + ["curl"],
            "user_agent.os.full": ["macOS 14.2"] * 19 + ["Linux 6.1"],
            "user_agent.device.name": ["desktop"] * 20,
            "event.outcome": ["success"] * 16 + ["failure", "failure", "failure", "success"],
        }
    )
    _assert_batch_stream_parity(df, ecs_auth_profile())


def test_parity_transactions_numeric_welford_and_geo() -> None:
    base = datetime(2025, 6, 1, 7, 30, 0)
    df = pl.DataFrame(
        {
            "timestamp": [base + timedelta(minutes=30 * i) for i in range(25)],
            "account_id": ["acct_99"] * 25,
            "amount": [15.0 + (i % 4) * 5.0 for i in range(23)] + [None, 12000.0],
            "currency": ["EUR"] * 24 + ["USD"],
            "merchant_category": ["grocery", "cafe", "transit", "pharmacy", "books"] * 5,
            "merchant_id": [f"m_{i % 6}" for i in range(24)] + ["m_unseen"],
            "country": ["DE"] * 24 + ["US"],
            "channel": ["pos"] * 24 + ["online"],
            "is_fraud": [0] * 24 + [1],
        }
    )
    profile = transaction_fraud_profile()
    _assert_batch_stream_parity(df, profile)

    engine = FeatureEngine(profile)
    out = engine.transform_batch(df)
    assert "log_amount" in engine.num_cols
    assert "delta_amount" in engine.num_cols
    assert "causal_z_amount" in engine.num_cols
    assert out["causal_z_amount"][24] > 3.0
    assert out["is_new_merchant_id"][24] == 1.0


def test_parity_numeric_only_unlabeled_no_categoricals() -> None:
    base = datetime(2025, 7, 1, 0, 0, 0)
    df = pl.DataFrame(
        {
            "ts": [base + timedelta(minutes=5 * i) for i in range(20)],
            "latency_ms": [25.0 + (i % 5) * 2.0 for i in range(19)] + [850.0],
            "err_rate": [0.01] * 19 + [0.45],
        }
    )
    profile = AutoProfiler().profile_dataframe(df)
    assert profile.embedded_columns() == []
    _assert_batch_stream_parity(df, profile)


def test_strict_causality_no_future_or_label_leakage() -> None:
    base = datetime(2025, 8, 1, 10, 0, 0)
    df = pl.DataFrame(
        {
            "timestamp": [base + timedelta(minutes=20 * i) for i in range(20)],
            "account_id": ["acct_1"] * 20,
            "amount": [20.0 + i for i in range(20)],
            "currency": ["USD"] * 20,
            "merchant_category": ["retail", "dining"] * 10,
            "merchant_id": [f"m_{i % 3}" for i in range(20)],
            "country": ["US"] * 20,
            "channel": ["card"] * 20,
            "is_fraud": [0] * 19 + [1],
        }
    )
    profile = transaction_fraud_profile()
    engine = FeatureEngine(profile)

    orig = engine.transform_batch(df).select(engine.num_cols).to_numpy()

    # Mutate future rows (12..19) wildly and flip labels everywhere
    mutated = df.with_columns(
        [
            pl.when(pl.int_range(0, pl.len()) >= 12)
            .then(pl.lit(999999.0))
            .otherwise(pl.col("amount"))
            .alias("amount"),
            pl.when(pl.int_range(0, pl.len()) >= 12)
            .then(pl.lit("ZZ"))
            .otherwise(pl.col("country"))
            .alias("country"),
            (1 - pl.col("is_fraud")).alias("is_fraud"),
        ]
    )
    after = engine.transform_batch(mutated).select(engine.num_cols).to_numpy()

    # Prefix 0..11 must be bit-for-bit identical (zero future leakage AND zero label leakage)
    np.testing.assert_allclose(orig[:12], after[:12], atol=0.0, rtol=0.0)


def test_out_of_order_timestamps_sorted_before_causality() -> None:
    base = datetime(2025, 9, 1, 10, 0, 0)
    df_ordered = pl.DataFrame(
        {
            "ts": [base + timedelta(minutes=10 * i) for i in range(10)],
            "val": [float(i) for i in range(10)],
        }
    )
    df_shuffled = df_ordered.reverse()
    profile = DatasetProfile(
        profile_id="simple",
        name="Simple",
        timestamp_col="ts",
        columns=(ColumnSpec("ts", dtype="timestamp"), ColumnSpec("val", dtype="numeric")),
    )
    engine = FeatureEngine(profile)
    a = engine.transform_batch(df_ordered).select(engine.num_cols).to_numpy()
    b = engine.transform_batch(df_shuffled).select(engine.num_cols).to_numpy()
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_parity_tied_timestamps_and_legacy_os_in_ua_only_schema() -> None:
    base = datetime(2025, 10, 1, 10, 0, 0)
    # Includes tied timestamps (t+0, t+0, t+30m, t+30m, t+90m, t+26h) and UA-only schema (no OS column)
    offsets_min = [0, 0, 30, 30, 90, 1560]
    df = pl.DataFrame(
        {
            "ts": [base + timedelta(minutes=m) for m in offsets_min],
            "ip": ["10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.3", "10.0.0.4", "10.0.0.5"],
            "ua": [
                "Mozilla/5.0 (Windows NT 10.0) Chrome/120.0",
                "Mozilla/5.0 (Windows NT 10.0) Chrome/120.0",
                "Mozilla/5.0 (Windows NT 6.1; Win64) Chrome/90.0",
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) Safari/17.0",
                "Mozilla/5.0 (Android 4.4; Mobile) Chrome/80.0",
                "Mozilla/5.0 (Windows NT 10.0) Chrome/120.0",
            ],
        }
    )
    profile = DatasetProfile(
        profile_id="ua_only",
        name="UA Only",
        timestamp_col="ts",
        feature_packs=("temporal", "numeric", "categorical_novelty", "ip", "user_agent"),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("ip", dtype="categorical", role="ip", track_novelty=True, distinct_24h=True),
            ColumnSpec("ua", dtype="categorical", role="user_agent", track_novelty=True),
        ),
    )
    _assert_batch_stream_parity(df, profile)

    out = FeatureEngine(profile).transform_batch(df)
    assert out["is_legacy_or_auto_ua"].to_list() == [0.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_causal_stream_state_caps_categorical_counters() -> None:
    base = datetime(2025, 10, 1, 10, 0, 0)
    profile = DatasetProfile(
        profile_id="ip_cap",
        name="IP Cap",
        timestamp_col="ts",
        feature_packs=("temporal", "categorical_novelty", "ip"),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("ip", dtype="categorical", role="ip", track_novelty=True),
        ),
    )
    st = FeatureEngine(profile).create_stream_state()
    for i in range(1500):
        st.update_and_extract(
            {"ts": base + timedelta(seconds=i), "ip": f"10.{i // 256}.{i % 256}.1"},
            timestamp=base + timedelta(seconds=i),
        )
    assert len(st._counts["ip"]) <= 1024
    assert len(st._dirichlet_counts["ip"]) <= 1024
    assert len(st._counts["ip_subnet_16"]) <= 1024


def test_stream_mutate_false_matches_pending_and_distinct_counts() -> None:
    base = datetime(2025, 3, 30, 0, 30, 0)
    profile = DatasetProfile(
        profile_id="shadow_parity",
        name="Shadow Parity",
        timestamp_col="ts",
        entity_col=None,
        label_col=None,
        feature_packs=("temporal", "geo", "outcome", "categorical_novelty"),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("ip", dtype="categorical", role="ip", track_novelty=True, distinct_24h=True),
            ColumnSpec("country", dtype="categorical", role="country", track_novelty=True, distinct_24h=True),
            ColumnSpec("ok", dtype="binary", role="outcome"),
        ),
    )
    st = FeatureEngine(profile).create_stream_state()
    st.update_and_extract({"ts": base, "ip": "1.2.3.4", "country": "US", "ok": 0}, timestamp=base, mutate=True)
    snap = st.to_state_dict()
    t2 = base + timedelta(minutes=10)
    row2 = {"ts": t2, "ip": "5.6.7.8", "country": "DE", "ok": 1}
    f_shadow, _ = st.update_and_extract(row2, timestamp=t2, mutate=False)
    assert st.to_state_dict() == snap
    f_live, _ = st.update_and_extract(row2, timestamp=t2, mutate=True)
    for k in ("event_count_1h", "event_count_24h", "failed_count_1h", "failed_count_24h", "distinct_ip_24h", "distinct_country_24h"):
        assert f_shadow[k] == f_live[k] == 1.0


def test_stream_state_migrates_legacy_3_element_welford_with_zero_eff_count() -> None:
    base = datetime(2025, 10, 1, 10, 0, 0)
    profile = DatasetProfile(
        profile_id="welford_mig",
        name="Welford Migration",
        timestamp_col="ts",
        feature_packs=("temporal", "numeric"),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("amount", dtype="numeric", role="amount"),
        ),
    )
    st = FeatureEngine(profile).create_stream_state()
    st.update_and_extract({"ts": base, "amount": 100.0}, timestamp=base)
    snap = st.to_state_dict()
    snap["welford"]["amount"] = [5.0, 100.0, 20.0]

    restored = CausalStreamState.from_state_dict(snap, profile=profile)
    assert restored._welford["amount"] == [5.0, 100.0, 20.0, 0.0]


def test_stream_state_converts_tz_aware_timestamps_to_utc() -> None:
    from datetime import UTC, timezone

    tz_plus_2 = timezone(timedelta(hours=2))
    profile = DatasetProfile(
        profile_id="tz_aware",
        name="TZ Aware",
        timestamp_col="ts",
        feature_packs=("temporal", "categorical_novelty"),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("country", dtype="categorical", role="country", track_novelty=True),
        ),
    )
    t1_utc = datetime(2025, 10, 1, 10, 0, 0, tzinfo=UTC)
    t2_utc = datetime(2025, 10, 1, 12, 0, 0, tzinfo=UTC)
    t2_plus2 = t2_utc.astimezone(tz_plus_2)

    st_utc = FeatureEngine(profile).create_stream_state()
    st_aware = FeatureEngine(profile).create_stream_state()

    st_utc.update_and_extract({"ts": t1_utc, "country": "US"}, timestamp=t1_utc)
    st_aware.update_and_extract({"ts": t1_utc, "country": "US"}, timestamp=t1_utc)

    f_utc, _ = st_utc.update_and_extract({"ts": t2_utc, "country": "US"}, timestamp=t2_utc)
    f_aware, _ = st_aware.update_and_extract({"ts": t2_plus2, "country": "US"}, timestamp=t2_plus2)

    assert f_aware["causal_tod_surprisal"] == pytest.approx(f_utc["causal_tod_surprisal"])
    assert f_aware["cat_surprisal_country"] == pytest.approx(f_utc["cat_surprisal_country"])


def test_parity_numeric_without_temporal_pack_no_welford_decay() -> None:
    """When temporal pack is disabled, stream Welford must not decay (matching batch)."""
    base = datetime(2025, 1, 1, 10, 0, 0)
    df = pl.DataFrame(
        {
            "ts": [base + timedelta(days=40 * i) for i in range(12)],
            "amount": [10.0, 20.0, 15.0, 25.0, 12.0, 18.0, 22.0, 14.0, 19.0, 21.0, 16.0, 150.0],
        }
    )
    profile = DatasetProfile(
        profile_id="num_only_no_temp",
        name="Numeric Without Temporal",
        timestamp_col="ts",
        feature_packs=("numeric",),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("amount", dtype="numeric", role="amount"),
        ),
    )
    _assert_batch_stream_parity(df, profile)


def test_stream_dirichlet_eviction_subtracts_decayed_weight() -> None:
    """LRU eviction in Dirichlet counts must subtract the evicted key's decayed weight from totals."""
    import math
    from core.features.engine import DEFAULT_DECAY_HALF_LIFE_SEC

    base = datetime(2025, 10, 1, 10, 0, 0)
    profile = DatasetProfile(
        profile_id="dir_evict",
        name="Dirichlet Eviction",
        timestamp_col="ts",
        feature_packs=("temporal", "categorical_novelty"),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("country", dtype="categorical", role="country", track_novelty=True),
        ),
    )
    engine = FeatureEngine(profile)
    st = CausalStreamState(profile, engine.plan, max_tracked_categories=16)
    ln2 = math.log(2.0)

    for i in range(40):
        ts = base + timedelta(hours=6 * i)
        st.update_and_extract({"ts": ts, "country": f"C{i}"}, timestamp=ts)

    w_map = st._dirichlet_counts["country"]
    total_w, last_ts = st._dirichlet_totals["country"]
    assert len(w_map) == 16
    assert last_ts is not None
    expected_total = sum(
        w_k * math.exp(-ln2 * max(0.0, last_ts - ts_k) / DEFAULT_DECAY_HALF_LIFE_SEC)
        for w_k, ts_k in w_map.values()
    )
    assert total_w == pytest.approx(expected_total, rel=1e-9, abs=1e-9)


def test_stream_out_of_order_skips_tod_and_dirichlet_updates() -> None:
    """Out-of-order events (ts < prev_timestamp) must not corrupt ToD histogram or Dirichlet state."""
    base = datetime(2025, 10, 1, 10, 0, 0)
    profile = DatasetProfile(
        profile_id="ooo_guard",
        name="Out of Order Guard",
        timestamp_col="ts",
        feature_packs=("temporal", "categorical_novelty"),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("country", dtype="categorical", role="country", track_novelty=True),
        ),
    )
    st = FeatureEngine(profile).create_stream_state()
    st.update_and_extract({"ts": base + timedelta(hours=2), "country": "US"}, timestamp=base + timedelta(hours=2))
    tod_hist_before = [list(h) for h in st._tod_hist]
    tod_last_before = list(st._tod_last_ts)
    dir_counts_before = dict(st._dirichlet_counts["country"])
    dir_totals_before = st._dirichlet_totals["country"]

    st.update_and_extract({"ts": base, "country": "DE"}, timestamp=base)

    assert st._tod_hist == tod_hist_before
    assert st._tod_last_ts == tod_last_before
    assert st._dirichlet_counts["country"] == dir_counts_before
    assert st._dirichlet_totals["country"] == dir_totals_before
