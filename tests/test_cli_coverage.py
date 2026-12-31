"""Unit and smoke tests for core/extract.py and CLI subcommand argument parsers."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")

from cli import (  # noqa: E402
    evaluate as cli_evaluate,
    extract as cli_extract,
    main as cli_main,
    model as cli_model,
    pipeline as cli_pipeline,
    preprocess as cli_preprocess,
    profile as cli_profile,
    synthetic as cli_synthetic,
    train as cli_train,
)
from core.extract import (  # noqa: E402
    _resolve_source,
    extract_entity_events,
    list_candidate_entities,
    sanitize_entity_slug,
)
from core.schema import ColumnSpec, DatasetProfile  # noqa: E402


def _make_profile(
    *,
    entity_col: str | None = "user_id",
    label_col: str | None = "is_anomaly",
    outcome_col: str | None = "login_ok",
) -> DatasetProfile:
    columns = [ColumnSpec(name="ts", dtype="timestamp")]
    if entity_col is not None:
        columns.append(ColumnSpec(name=entity_col, dtype="entity"))
    if label_col is not None:
        columns.append(ColumnSpec(name=label_col, dtype="label"))
    if outcome_col is not None:
        columns.append(ColumnSpec(name=outcome_col, dtype="binary", role="outcome"))
    columns.append(ColumnSpec(name="value", dtype="numeric"))
    return DatasetProfile(
        profile_id="test_extract",
        name="Test Extract",
        timestamp_col="ts",
        entity_col=entity_col,
        label_col=label_col,
        columns=columns,
    )


def _write_sample_parquet(path: Path) -> Path:
    base = datetime(2026, 1, 1, 12, 0, 0)
    rows = []
    # Entity "alice": 5 rows, 1 anomaly, out-of-order timestamps
    for offset, is_anom, ok in [(40, 0, 1), (10, 0, 1), (30, 1, 0), (20, 0, 1), (0, 0, 1)]:
        rows.append(
            {
                "ts": (base + timedelta(minutes=offset)).isoformat(),
                "user_id": "alice",
                "is_anomaly": is_anom,
                "login_ok": ok,
                "value": float(offset),
            }
        )
    # Entity "bob": 3 rows, 0 anomalies
    for offset in [5, 15, 25]:
        rows.append(
            {
                "ts": (base + timedelta(minutes=offset)).isoformat(),
                "user_id": "bob",
                "is_anomaly": 0,
                "login_ok": 1,
                "value": float(offset),
            }
        )
    df = pl.DataFrame(rows)
    df.write_parquet(path)
    return path


class TestCoreExtract:
    def test_sanitize_entity_slug(self) -> None:
        assert sanitize_entity_slug("12345") == "12345"
        assert sanitize_entity_slug("-99") == "-99"
        assert sanitize_entity_slug("Alice Smith@Home") == "alice_smith_home"

    def test_resolve_source_requires_source(self) -> None:
        profile = _make_profile()
        with pytest.raises(ValueError, match="must be provided"):
            _resolve_source(None, profile)

    def test_list_candidate_entities_ranks_and_filters(self, tmp_path: Path) -> None:
        src = _write_sample_parquet(tmp_path / "events.parquet")
        profile = _make_profile()

        df = list_candidate_entities(str(src), profile, min_events=2, top_k=10)
        assert df["entity_id"].to_list() == ["alice", "bob"]
        assert df["total_events"].to_list() == [5, 3]
        assert df["anomaly_count"].to_list() == [1, 0]
        assert "outcome_rate" in df.columns

        pos_only = list_candidate_entities(
            str(src), profile, min_events=2, top_k=10, require_positive_label=True
        )
        assert pos_only["entity_id"].to_list() == ["alice"]

        limited = list_candidate_entities(str(src), profile, min_events=2, top_k=1)
        assert limited.height == 1

    def test_list_candidate_entities_single_entity_profile(self, tmp_path: Path) -> None:
        src = _write_sample_parquet(tmp_path / "events.parquet")
        profile = _make_profile(entity_col=None)

        df = list_candidate_entities(str(src), profile)
        assert df.height == 1
        assert df["entity_id"][0] == "default"
        assert df["total_events"][0] == 8
        assert df["anomaly_count"][0] == 1

    def test_extract_entity_events_filters_and_writes(self, tmp_path: Path) -> None:
        src = _write_sample_parquet(tmp_path / "events.parquet")
        profile = _make_profile()

        out_dir = tmp_path / "out"
        df, out_path = extract_entity_events(
            str(src), profile, entity_id="alice", output_dir=str(out_dir)
        )
        assert Path(out_path).is_file()
        assert df.height == 5
        assert set(df["user_id"].to_list()) == {"alice"}

    def test_extract_entity_events_validation_errors(self, tmp_path: Path) -> None:
        src = _write_sample_parquet(tmp_path / "events.parquet")
        profile = _make_profile()

        with pytest.raises(ValueError, match="entity_id is required"):
            extract_entity_events(str(src), profile, entity_id=None, output_dir=str(tmp_path))

        with pytest.raises(ValueError, match="No records found"):
            extract_entity_events(
                str(src), profile, entity_id="nonexistent", output_dir=str(tmp_path)
            )

    def test_extract_entity_events_no_entity_col_and_empty(self, tmp_path: Path) -> None:
        src = _write_sample_parquet(tmp_path / "events.parquet")
        profile = _make_profile(entity_col=None)

        out_path = tmp_path / "custom" / "single.parquet"
        df, saved = extract_entity_events(str(src), profile, output_path=str(out_path))
        assert Path(saved) == out_path
        assert saved.endswith("single.parquet")
        assert df.height == 8

        empty_src = tmp_path / "empty.parquet"
        pl.DataFrame({"ts": pl.Series([], dtype=pl.String)}).write_parquet(empty_src)
        with pytest.raises(ValueError, match="empty"):
            extract_entity_events(str(empty_src), profile, output_dir=str(tmp_path))


class TestCliParsers:
    def _parse(self, module, argv: list[str]) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        module.add_arguments(parser)
        return parser.parse_args(argv)

    def test_extract_parser(self) -> None:
        args = self._parse(cli_extract, ["--source", "data.parquet", "--min-events", "50"])
        assert args.source == "data.parquet"
        assert args.min_events == 50
        assert args.top_k == 10
        assert args.require_positive_label is False

    def test_preprocess_parser(self) -> None:
        args = self._parse(cli_preprocess, ["--input-parquet", "entity.parquet", "--seq-len", "12"])
        assert args.input_parquet == "entity.parquet"
        assert args.seq_len == 12
        assert args.train_ratio == 0.8
        assert args.test_buffer == 30
        alias_args = self._parse(cli_preprocess, ["--parquet", "entity.parquet"])
        assert alias_args.input_parquet == "entity.parquet"

    def test_train_parser(self) -> None:
        args = self._parse(cli_train, ["--epochs", "10", "--rnn-type", "gru", "--no-lr-scheduler"])
        assert args.epochs == 10
        assert args.rnn_type == "gru"
        assert args.lr_scheduler is False
        assert args.seed == 42

    def test_evaluate_parser(self) -> None:
        args = self._parse(
            cli_evaluate,
            ["--scoring-mode", "mahalanobis", "--decision-mode", "percentile", "--no-plot"],
        )
        assert args.scoring_mode == "mahalanobis"
        assert args.decision_mode == "percentile"
        assert args.plot is False

    @pytest.mark.parametrize(
        ("argv", "expected_action"),
        [
            (["register", "--source", "a.csv"], "register"),
            (["datasets"], "datasets"),
            (["entities", "--dataset-id", "ds1"], "entities"),
            (["status", "--dataset-id", "ds1"], "status"),
            (["run", "--dataset-id", "ds1", "--stages", "preprocess", "train"], "run"),
        ],
    )
    def test_pipeline_parser(self, argv: list[str], expected_action: str) -> None:
        args = self._parse(cli_pipeline, argv)
        assert args.pipeline_action == expected_action

    @pytest.mark.parametrize(
        ("argv", "expected_action"),
        [
            (["presets"], "presets"),
            (["presets", "--show", "rba_dataset"], "presets"),
            (["inspect", "--source", "a.parquet", "--sample-rows", "500"], "inspect"),
        ],
    )
    def test_profile_parser(self, argv: list[str], expected_action: str) -> None:
        args = self._parse(cli_profile, argv)
        assert args.profile_action == expected_action

    @pytest.mark.parametrize(
        ("argv", "expected_action"),
        [
            (["list", "--json"], "list"),
            (["rollback", "--version", "v1", "--force"], "rollback"),
            (["prune", "--keep-last", "3"], "prune"),
        ],
    )
    def test_model_parser(self, argv: list[str], expected_action: str) -> None:
        args = self._parse(cli_model, argv)
        assert args.model_action == expected_action

    def test_synthetic_parser(self) -> None:
        args = self._parse(
            cli_synthetic,
            ["--profile", "rba_dataset", "--num-events", "150", "--no-evaluate"],
        )
        assert args.profile == "rba_dataset"
        assert args.num_events == 150
        assert args.synthesizer == "heuristic"
        assert args.no_evaluate is True

    def test_main_build_parser_registers_all_subcommands(self) -> None:
        parser = cli_main.build_parser(load_commands=False)
        parsed = parser.parse_args(["extract"])
        assert parsed.command == "extract"

    def test_main_invalid_subcommand_before_valid_name_exits_2(self) -> None:
        with pytest.raises(SystemExit) as exc:
            cli_main.main(["invalid", "train"])
        assert exc.value.code == 2

    def test_main_centralized_exit_codes_and_debug(self, monkeypatch, capsys) -> None:
        import cli.model as model_mod

        def _domain_err(_args) -> None:
            raise ValueError("bad domain state")

        def _interrupt(_args) -> None:
            raise KeyboardInterrupt()

        monkeypatch.setattr(model_mod, "run", _domain_err)
        with pytest.raises(SystemExit) as exc1:
            cli_main.main(["model", "list"])
        assert exc1.value.code == 1
        assert "bad domain state" in capsys.readouterr().err

        with pytest.raises(ValueError, match="bad domain state"):
            cli_main.main(["--debug", "model", "list"])

        monkeypatch.setattr(model_mod, "run", _interrupt)
        with pytest.raises(SystemExit) as exc2:
            cli_main.main(["model", "list"])
        assert exc2.value.code == 130
