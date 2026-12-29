"""Unit tests for DatasetProfile schema, presets, lazy connectors, and AutoProfiler."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from core.connectors import LocalFileConnector, connector_from_spec, open_lazy_frame
from core.presets import get_preset, list_presets
from core.profiler import AutoProfiler
from core.schema import (
    ColumnSpec,
    CustomRuleSpec,
    DatasetProfile,
    RuleCondition,
    SourceSpec,
)


def test_dataset_profile_validation_and_json_roundtrip(tmp_path: Path) -> None:
    rule = CustomRuleSpec(
        rule_id="high_amount_new_country",
        label="Large transaction from unseen country",
        tier="ALERT",
        conditions=(
            RuleCondition("amount", ">=", 5000.0),
            RuleCondition("is_new_country", ">=", 0.5),
        ),
        combinator="all",
    )
    profile = DatasetProfile(
        profile_id="payments_v1",
        name="Payments V1",
        timestamp_col="ts",
        entity_col="acct",
        label_col="is_fraud",
        feature_packs=("temporal", "numeric", "categorical_novelty", "geo"),
        columns=(
            ColumnSpec("ts", dtype="timestamp"),
            ColumnSpec("acct", dtype="entity"),
            ColumnSpec("amount", dtype="numeric", role="amount", log_scale=True),
            ColumnSpec("country", dtype="categorical", role="country", embed=True, track_novelty=True),
            ColumnSpec("is_fraud", dtype="label"),
        ),
        rules=(rule,),
        source=SourceSpec(kind="local", path="data/payments.parquet", format="parquet"),
    )

    assert [c.name for c in profile.feature_columns()] == ["amount", "country"]
    assert profile.active_semantic_packs() == ["geo"]

    out = tmp_path / "profile.json"
    profile.save(str(out))
    reloaded = DatasetProfile.load(str(out))

    assert reloaded == profile
    assert reloaded.schema_hash() == profile.schema_hash()


def test_dataset_profile_leakage_guards() -> None:
    with pytest.raises(ValueError, match="dtype='ignore'"):
        ColumnSpec("Is Attack IP", dtype="binary", role="attack_ip")

    with pytest.raises(ValueError, match="zero data leakage"):
        DatasetProfile(
            profile_id="bad",
            name="Bad",
            timestamp_col="ts",
            label_col="y",
            columns=(
                ColumnSpec("ts", dtype="timestamp"),
                ColumnSpec("y", dtype="binary"),
            ),
        )


def test_builtin_presets_load_and_validate() -> None:
    names = list_presets()
    assert {"rba_dataset", "ecs_auth", "splunk_cim", "transactions"}.issubset(set(names))
    for name in names:
        prof = get_preset(name)
        assert prof.timestamp_col
        assert len(prof.schema_hash()) == 12
        feat_names = {c.name for c in prof.feature_columns()}
        if prof.label_col:
            assert prof.label_col not in feat_names
        for col in prof.columns:
            if col.role == "attack_ip":
                assert col.name not in feat_names


def test_local_file_connector_csv_parquet_jsonl_and_glob(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "ts": ["2025-01-01 08:00:00", "2025-01-01 09:00:00"],
            "acct": ["a1", "a1"],
            "amount": [10.5, 42.0],
        }
    )
    csv_path = tmp_path / "events.csv"
    pq_path = tmp_path / "events.parquet"
    jsonl_path = tmp_path / "events.jsonl"
    df.write_csv(csv_path)
    df.write_parquet(pq_path)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in df.to_dicts())

    for path in (csv_path, pq_path, jsonl_path):
        loaded = open_lazy_frame(str(path)).collect()
        assert loaded.height == 2
        assert loaded["amount"].to_list() == [10.5, 42.0]

    # Glob across multiple parquet shards
    shard1 = tmp_path / "shard_01.parquet"
    shard2 = tmp_path / "shard_02.parquet"
    df.slice(0, 1).write_parquet(shard1)
    df.slice(1, 1).write_parquet(shard2)
    glob_conn = LocalFileConnector(str(tmp_path / "shard_*.parquet"))
    assert glob_conn.describe()["file_count"] == 2
    assert glob_conn.resolve().collect().height == 2

    spec = glob_conn.source_spec()
    assert connector_from_spec(spec).resolve().collect().height == 2


def test_autoprofiler_detects_rba_preset_and_custom_transaction_schema(tmp_path: Path) -> None:
    profiler = AutoProfiler()

    # 1. RBA-shaped DataFrame auto-matches preset and preserves extra custom numeric feature
    base_ts = datetime(2025, 1, 1, 9, 0, 0)
    rba_df = pl.DataFrame(
        {
            "Login Timestamp": [(base_ts + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S.000") for i in range(20)],
            "User ID": [12345] * 20,
            "IP Address": [f"10.0.0.{i % 3 + 1}" for i in range(20)],
            "Country": ["US"] * 20,
            "Region": ["-"] * 20,
            "City": ["Austin"] * 20,
            "ASN": [15169] * 20,
            "User Agent String": ["Mozilla/5.0 Chrome/120.0"] * 20,
            "Browser Name and Version": ["Chrome 120.0"] * 20,
            "OS Name and Version": ["Windows 11"] * 20,
            "Device Type": ["desktop"] * 20,
            "Login Successful": [True] * 20,
            "Is Attack IP": [False] * 20,
            "Is Account Takeover": [False] * 19 + [True],
            "custom_risk_hint": [0.1 * i for i in range(20)],
        }
    )
    rba_prof = profiler.profile_dataframe(rba_df)
    assert rba_prof.metadata.get("auto_matched_preset") == "rba_dataset"
    assert rba_prof.column_by_name("custom_risk_hint") is not None
    assert rba_prof.column_by_name("Is Attack IP").dtype == "ignore"  # type: ignore[union-attr]
    assert rba_prof.label_col == "Is Account Takeover"

    # 2. Custom payment transactions dataset (Parquet via profile_source)
    tx_df = pl.DataFrame(
        {
            "event_time": [base_ts + timedelta(minutes=15 * i) for i in range(40)],
            "account_id": ["acct_1"] * 20 + ["acct_2"] * 20,
            "amount": [12.0 + (i % 5) * 3.0 for i in range(39)] + [9500.0],
            "merchant_cat": ["grocery", "coffee", "fuel", "transit"] * 10,
            "country_code": ["DE"] * 39 + ["BR"],
            "client_ip": [f"192.168.1.{i % 4}" for i in range(40)],
            "is_fraud": [0] * 39 + [1],
            "row_id": list(range(40)),
        }
    )
    tx_path = tmp_path / "tx.parquet"
    tx_df.write_parquet(tx_path)

    tx_prof = profiler.profile_source(str(tx_path))
    assert tx_prof.timestamp_col == "event_time"
    assert tx_prof.entity_col == "account_id"
    assert tx_prof.label_col == "is_fraud"
    assert tx_prof.column_by_name("row_id").dtype == "ignore"  # type: ignore[union-attr]
    assert tx_prof.column_by_name("amount").log_scale is True  # type: ignore[union-attr]
    assert tx_prof.column_by_name("country_code").role == "country"  # type: ignore[union-attr]
    assert tx_prof.column_by_name("client_ip").role == "ip"  # type: ignore[union-attr]
    assert "geo" in tx_prof.active_semantic_packs()
    assert "ip" in tx_prof.active_semantic_packs()
    assert "outcome" not in tx_prof.active_semantic_packs()


def test_autoprofiler_handles_unlabeled_numeric_only_dataset() -> None:
    base_ts = datetime(2025, 3, 1, 0, 0, 0)
    df = pl.DataFrame(
        {
            "ts": [base_ts + timedelta(seconds=60 * i) for i in range(30)],
            "cpu_pct": [20.0 + (i % 7) for i in range(30)],
            "mem_mb": [512.0 + i * 2.0 for i in range(30)],
        }
    )
    prof = AutoProfiler().profile_dataframe(df)
    assert prof.timestamp_col == "ts"
    assert prof.entity_col is None
    assert prof.label_col is None
    assert [c.name for c in prof.numeric_feature_columns()] == ["cpu_pct", "mem_mb"]
    assert prof.embedded_columns() == []
    assert prof.active_semantic_packs() == []


def test_dataset_dir_sanitizes_path_traversal(tmp_path: Path) -> None:
    from core.artifacts import dataset_dir

    resolved = Path(dataset_dir("../../etc/evil", root_dir=str(tmp_path))).resolve()
    assert resolved.is_relative_to((tmp_path / "datasets").resolve())
    assert resolved.name == "etc_evil"


def test_local_file_connector_mixed_format_directory(tmp_path: Path) -> None:
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    pl.DataFrame({"a": [1, 2]}).write_csv(mixed_dir / "part1.csv")
    pl.DataFrame({"a": [3, 4]}).write_parquet(mixed_dir / "part2.parquet")

    combined = LocalFileConnector(str(mixed_dir)).resolve().collect()
    assert combined.columns == ["a"]
    assert sorted(combined["a"].to_list()) == [1, 2, 3, 4]


def test_rule_condition_roundtrips_null_and_non_numeric_values() -> None:
    for val, expected in [(None, None), ("1.5", "1.5"), ("US", "US"), (3, 3.0), ({"k": "v"}, {"k": "v"})]:
        cond = RuleCondition(feature="country", op="==", value=val)
        payload = json.loads(json.dumps(cond.to_dict()))
        restored = RuleCondition.from_dict(payload)
        assert restored.value == expected


def test_preset_match_excludes_label_and_ignore_extra_columns() -> None:
    base_ts = datetime(2025, 1, 1, 9, 0, 0)
    rba_df = pl.DataFrame(
        {
            "Login Timestamp": [(base_ts + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S.000") for i in range(10)],
            "User ID": [1] * 10,
            "IP Address": ["10.0.0.1"] * 10,
            "Country": ["US"] * 10,
            "Login Successful": [True] * 10,
            "Is Account Takeover": [False] * 10,
            "is_fraud": [0] * 9 + [1],
            "row_id": list(range(10)),
            "custom_metric": [float(i) for i in range(10)],
        }
    )
    prof = AutoProfiler().profile_dataframe(rba_df)
    feat_names = {c.name for c in prof.feature_columns()}
    assert "is_fraud" not in feat_names
    assert "row_id" not in feat_names
    assert "custom_metric" in feat_names
    assert prof.column_by_name("is_fraud").dtype == "ignore"  # type: ignore[union-attr]
    assert prof.column_by_name("row_id").dtype == "ignore"  # type: ignore[union-attr]


def test_autoprofiler_does_not_mark_all_zero_numeric_as_binary() -> None:
    base_ts = datetime(2025, 1, 1, 9, 0, 0)
    df = pl.DataFrame(
        {
            "ts": [base_ts + timedelta(minutes=i) for i in range(10)],
            "retry_count": [0] * 10,
            "is_vip": [0, 1] * 5,
        }
    )
    prof = AutoProfiler().profile_dataframe(df, match_presets=False)
    assert prof.column_by_name("retry_count").dtype == "numeric"  # type: ignore[union-attr]
    assert prof.column_by_name("is_vip").dtype == "binary"  # type: ignore[union-attr]
