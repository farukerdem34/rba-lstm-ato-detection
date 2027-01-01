"""Targeted unit and negative tests for extract, sdv_engine, siem.engine, and CLI subcommands."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from cli import extract as cli_extract
from cli import model as cli_model
from core.extract import extract_entity_events, list_candidate_entities, sanitize_entity_slug
from core.presets import ecs_auth_profile
from core.schema import ColumnSpec, DatasetProfile
from core.sdv_engine import (
    _modeling_columns,
    fit_and_sample_normal_events,
    prepare_normal_training_frame,
)
from core.siem.engine import SIEMSimulationEngine, run_siem_simulation
from core.siem.schema import EventRecord, SIEMAlert


# ---------------------------------------------------------------------------
# core/extract.py
# ---------------------------------------------------------------------------
def _make_extract_profile(*, entity_col: str | None = "user") -> DatasetProfile:
    return DatasetProfile(
        profile_id="test_extract",
        name="Test Extract",
        timestamp_col="ts",
        entity_col=entity_col,
        label_col="label",
        columns=[
            ColumnSpec(name="ts", dtype="timestamp"),
            ColumnSpec(name="outcome", role="outcome", dtype="categorical"),
            ColumnSpec(name="label", dtype="label"),
        ]
        + ([ColumnSpec(name="user", dtype="categorical")] if entity_col else []),
    )


def test_extract_label_and_outcome_dtypes_and_negative_paths(tmp_path: Path) -> None:
    prof = _make_extract_profile()
    base = datetime(2025, 1, 1, 0, 0, 0)
    # Float label & float outcome
    df_float = pl.DataFrame(
        {
            "ts": [base + timedelta(minutes=i) for i in range(4)],
            "user": ["u1", "u1", "u2", "u2"],
            "outcome": [1.0, 0.0, float("nan"), 1.0],
            "label": [0.0, 1.0, float("nan"), 0.0],
        }
    )
    p_float = tmp_path / "float.parquet"
    df_float.write_parquet(p_float)
    cand = list_candidate_entities(str(p_float), prof, min_events=2, top_k=5)
    assert cand.height == 2
    assert "outcome_rate" in cand.columns
    assert int(cand.filter(pl.col("entity_id") == "u1")["anomaly_count"][0]) == 1

    # Boolean label & integer outcome
    df_bool = df_float.with_columns(
        pl.Series("label", [False, True, False, False]),
        pl.Series("outcome", [1, 0, 1, 1]),
    )
    p_bool = tmp_path / "bool.parquet"
    df_bool.write_parquet(p_bool)
    cand_bool = list_candidate_entities(str(p_bool), prof, min_events=2, require_positive_label=True)
    assert cand_bool["entity_id"].to_list() == ["u1"]

    # Negative paths
    with pytest.raises(ValueError, match="data source"):
        list_candidate_entities(None, prof)
    with pytest.raises(ValueError, match="entity_id is required"):
        extract_entity_events(str(p_float), prof, entity_id=None, output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="No records found"):
        extract_entity_events(str(p_float), prof, entity_id="missing", output_dir=str(tmp_path))

    # Empty source without entity_col
    no_ent = _make_extract_profile(entity_col=None)
    p_empty = tmp_path / "empty.parquet"
    df_float.head(0).drop("user").write_parquet(p_empty)
    with pytest.raises(ValueError, match="empty"):
        extract_entity_events(str(p_empty), no_ent, output_dir=str(tmp_path))

    assert sanitize_entity_slug("-12345") == "-12345"
    assert sanitize_entity_slug("Alice Smith!") == "alice_smith"


# ---------------------------------------------------------------------------
# core/sdv_engine.py
# ---------------------------------------------------------------------------
def _make_sdv_profile() -> DatasetProfile:
    return DatasetProfile(
        profile_id="test_sdv",
        name="Test SDV",
        timestamp_col="ts",
        entity_col="user",
        label_col="label",
        columns=[
            ColumnSpec(name="ts", dtype="timestamp"),
            ColumnSpec(name="user", dtype="categorical"),
            ColumnSpec(name="amount", role="none", dtype="numeric"),
            ColumnSpec(name="is_mobile", role="none", dtype="binary"),
            ColumnSpec(name="country", role="country", dtype="categorical"),
            ColumnSpec(name="missing_num", role="none", dtype="numeric"),
            ColumnSpec(name="missing_bin", role="none", dtype="binary"),
            ColumnSpec(name="missing_cat", role="none", dtype="categorical"),
            ColumnSpec(name="label", dtype="label"),
        ],
    )


def test_sdv_engine_column_mapping_and_validation_errors() -> None:
    prof = _make_sdv_profile()
    cols, sdtypes = _modeling_columns(prof)
    assert sdtypes["amount"] == "numerical"
    assert sdtypes["is_mobile"] == "boolean"
    assert sdtypes["country"] == "categorical"
    assert "label" not in cols

    base = datetime(2025, 1, 1, 8, 0, 0)
    # Fewer than 20 normal rows rejected
    small_df = pl.DataFrame(
        {
            "ts": [base + timedelta(minutes=i) for i in range(15)],
            "user": ["u1"] * 15,
            "amount": [10.0] * 15,
            "is_mobile": [True] * 15,
            "country": ["US"] * 15,
            "label": [0] * 15,
        }
    )
    with pytest.raises(ValueError, match="At least 20 normal rows"):
        prepare_normal_training_frame(small_df, prof)

    # 25 rows with missing optional feature columns filled cleanly
    df = pl.DataFrame(
        {
            "ts": [base + timedelta(minutes=i) for i in range(25)],
            "user": ["u1"] * 25,
            "amount": [float(i) for i in range(25)],
            "is_mobile": [i % 2 == 0 for i in range(25)],
            "country": ["US"] * 25,
            "label": [0] * 25,
        }
    )
    train_pd = prepare_normal_training_frame(df, prof)
    assert len(train_pd) == 25
    assert set(["missing_num", "missing_bin", "missing_cat"]).issubset(train_pd.columns)
    assert (train_pd["missing_num"] == 0.0).all()
    assert train_pd["missing_bin"].all()
    assert (train_pd["missing_cat"] == "Unknown").all()

    with pytest.raises(ValueError, match="Unsupported SDV synthesizer"):
        fit_and_sample_normal_events(train_pd, prof, num_rows=10, synthesizer="bogus", evaluate=False)


# ---------------------------------------------------------------------------
# core/siem/engine.py
# ---------------------------------------------------------------------------
def _make_alert(tier: str, *, ground_truth: bool | None, source: str = "replay") -> SIEMAlert:
    ev = EventRecord(
        event_id="e1",
        timestamp=datetime(2025, 1, 1, 12, 0, 0),
        entity_id="u1",
        fields={},
        ground_truth_anomaly=ground_truth,
        source=source,
    )
    return SIEMAlert(
        event=ev,
        event_index=0,
        score=0.5,
        scoring_mode="mse",
        percentile=0.9,
        threshold=0.2,
        tier=tier,
        tier_level={"ALLOW": 0, "MFA": 1, "ALERT": 2, "BLOCK": 3}[tier],
        ml_tier=tier,
        escalated=False,
        triggered_rules=[],
        top_reasons=[],
        inference_ms=1.0,
        dataset_id="ecs_auth",
    )


def test_siem_engine_verdicts_inject_and_validation_errors(tmp_path: Path) -> None:
    assert SIEMSimulationEngine._simulate_soc_verdict(_make_alert("ALERT", ground_truth=None)) == "default"
    assert SIEMSimulationEngine._simulate_soc_verdict(_make_alert("ALLOW", ground_truth=True)) == "false_negative"
    assert SIEMSimulationEngine._simulate_soc_verdict(_make_alert("ALERT", ground_truth=False)) == "false_positive"
    assert SIEMSimulationEngine._simulate_soc_verdict(_make_alert("ALLOW", ground_truth=False)) == "default"

    class _DummySource:
        def __init__(self) -> None:
            self.reset_called = False

        def peek_remaining(self) -> int:
            return 0

        def next_event(self):
            return None

        def reset(self) -> None:
            self.reset_called = True

    class _DummyDetector:
        def __init__(self) -> None:
            self.reset_called = False

        def reset_state(self) -> None:
            self.reset_called = True

    src = _DummySource()
    det = _DummyDetector()
    engine = SIEMSimulationEngine(source=src, detector=det)  # type: ignore[arg-type]
    assert engine.is_exhausted is True
    ev = _make_alert("ALLOW", ground_truth=False).event
    assert engine.inject(ev) == 1
    assert engine.inject([ev, ev]) == 2
    assert engine.pending_injections == 3
    assert engine.is_exhausted is False
    engine.reset()
    assert src.reset_called and det.reset_called
    assert engine.pending_injections == 0

    prof = ecs_auth_profile()
    with pytest.raises(ValueError, match="adaptive_window"):
        run_siem_simulation("missing.parquet", prof, adaptive_window=5)
    with pytest.raises(FileNotFoundError, match="Parquet file not found"):
        run_siem_simulation(str(tmp_path / "missing.parquet"), prof)


# ---------------------------------------------------------------------------
# cli/extract.py and cli/model.py
# ---------------------------------------------------------------------------
def test_cli_extract_auto_select_and_no_candidates(tmp_path: Path) -> None:
    prof = _make_extract_profile()
    prof_path = tmp_path / "profile.json"
    prof_path.write_text(json.dumps(prof.to_dict()), encoding="utf-8")

    base = datetime(2025, 1, 1, 0, 0, 0)
    data_path = tmp_path / "events.parquet"
    pl.DataFrame(
        {
            "ts": [base + timedelta(minutes=i) for i in range(5)],
            "user": ["alice", "alice", "alice", "bob", "bob"],
            "outcome": ["success"] * 5,
            "label": [0, 0, 0, 0, 0],
        }
    ).write_parquet(data_path)

    out_dir = tmp_path / "out"
    cli_extract.main(
        ["--source", str(data_path), "--profile", str(prof_path), "--min-events", "2", "--output-dir", str(out_dir)]
    )
    assert (out_dir / "entity_alice.parquet").is_file()

    with pytest.raises(SystemExit, match="No candidate entities"):
        cli_extract.main(
            ["--source", str(data_path), "--profile", str(prof_path), "--min-events", "99", "--output-dir", str(out_dir)]
        )


def test_cli_model_list_prune_and_rollback_error(tmp_path: Path, capsys) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    cli_model.main(["list", "--model-dir", str(model_dir), "--json"])
    assert json.loads(capsys.readouterr().out) == []

    cli_model.main(["list", "--model-dir", str(model_dir)])
    assert "No registered model versions" in capsys.readouterr().out

    cli_model.main(["prune", "--model-dir", str(model_dir), "--keep-last", "2"])
    assert "Nothing to prune" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        cli_model.main(["rollback", "--model-dir", str(model_dir)])
    assert exc.value.code == 1
    assert "Rollback failed:" in capsys.readouterr().err
