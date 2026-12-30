"""Unified Adaptive PipelineManager orchestrating datasets, profiles, entities, and ML stages."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import polars as pl

logger = logging.getLogger(__name__)


def _safe_load_json(path: str) -> dict[str, Any] | None:
    """Load a JSON object from path, returning None on I/O, parse, or type errors."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Corrupt or unreadable JSON at %s (%s).", path, exc)
        return None

from core.artifacts import (
    DEFAULT_ARTIFACTS_ROOT,
    EntityWorkspace,
    dataset_profile_path,
    discover_dataset_ids,
    discover_entity_slugs,
    entity_workspace,
    has_model_artifacts,
    has_processed_artifacts,
    has_siem_artifacts,
)
from core.autotune import suggest_preprocess_params
from core.connectors import LocalFileConnector, SourceConnector
from core.evaluate import compute_test_errors, run_full_evaluation, save_anomaly_plot
from core.extract import extract_entity_events, list_candidate_entities
from core.preprocess import run_preprocessing
from core.presets import get_preset
from core.profiler import AutoProfiler
from core.registry import compute_meta_hash
from core.schema import DatasetProfile, SourceSpec, atomic_write_json, slugify_name
from core.train import train_model


class PipelineManager:
    """Manages registered datasets, DatasetProfiles, per-entity workspaces, and stage execution."""

    def __init__(self, root_dir: str = DEFAULT_ARTIFACTS_ROOT) -> None:
        self.root_dir = root_dir

    # ------------------------------------------------------------------
    # Dataset & profile registry
    # ------------------------------------------------------------------

    def register_dataset(
        self,
        source: str | SourceSpec | SourceConnector | None = None,
        *,
        profile: DatasetProfile | None = None,
        preset: str | None = None,
        dataset_id: str | None = None,
        name: str | None = None,
        timestamp_col: str | None = None,
        entity_col: str | None = None,
        label_col: str | None = None,
        sample_rows: int = 5000,
    ) -> DatasetProfile:
        """Register a dataset by auto-profiling a source, applying a preset, or saving an explicit profile."""
        source_spec: SourceSpec | None = None
        if isinstance(source, str):
            source_spec = LocalFileConnector(source).source_spec()
        elif isinstance(source, SourceSpec):
            source_spec = source
        elif source is not None:
            source_spec = source.source_spec()

        if profile is not None:
            resolved = profile
            if dataset_id is not None:
                resolved = replace(resolved, profile_id=slugify_name(dataset_id))
            if name is not None:
                resolved = replace(resolved, name=name)
            if source_spec is not None:
                resolved = replace(resolved, source=source_spec)
        elif preset is not None:
            resolved = get_preset(
                preset,
                source=source_spec,
                profile_id=slugify_name(dataset_id) if dataset_id else None,
            )
            if name is not None:
                resolved = replace(resolved, name=name)
        else:
            if source is None:
                raise ValueError("Provide either 'source', 'preset', or 'profile' to register_dataset.")
            resolved = AutoProfiler().profile_source(
                source,
                sample_rows=sample_rows,
                profile_id=slugify_name(dataset_id) if dataset_id else None,
                name=name,
                timestamp_col=timestamp_col,
                entity_col=entity_col,
                label_col=label_col,
            )

        self.save_profile(resolved)
        return resolved

    def save_profile(self, profile: DatasetProfile) -> str:
        path = dataset_profile_path(profile.profile_id, self.root_dir)
        return profile.save(path)

    def load_profile(self, dataset_id: str) -> DatasetProfile:
        path = dataset_profile_path(dataset_id, self.root_dir)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Dataset {dataset_id!r} is not registered (missing {path})."
            )
        return DatasetProfile.load(path)

    def list_datasets(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ds_id in discover_dataset_ids(self.root_dir):
            try:
                prof = self.load_profile(ds_id)
            except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
                logger.warning("Skipping corrupt dataset profile %r (%s).", ds_id, exc)
                continue
            entities = discover_entity_slugs(ds_id, self.root_dir)
            rows.append(
                {
                    "dataset_id": prof.profile_id,
                    "name": prof.name,
                    "timestamp_col": prof.timestamp_col,
                    "entity_col": prof.entity_col,
                    "label_col": prof.label_col,
                    "semantic_packs": prof.active_semantic_packs(),
                    "schema_hash": prof.schema_hash(),
                    "extracted_entities": len(entities),
                }
            )
        return rows

    # ------------------------------------------------------------------
    # Entity discovery & extraction
    # ------------------------------------------------------------------

    def workspace(self, dataset_id: str, entity_id: str | None = None) -> EntityWorkspace:
        return entity_workspace(dataset_id, entity_id or "default", root_dir=self.root_dir)

    def list_entities(
        self,
        dataset_id: str,
        *,
        source: str | SourceSpec | SourceConnector | None = None,
        min_events: int = 20,
        top_k: int | None = 50,
        require_positive_label: bool = False,
    ) -> pl.DataFrame:
        profile = self.load_profile(dataset_id)
        return list_candidate_entities(
            source,
            profile,
            min_events=min_events,
            top_k=top_k,
            require_positive_label=require_positive_label,
        )

    def extract_entity(
        self,
        dataset_id: str,
        entity_id: str | None = None,
        *,
        source: str | SourceSpec | SourceConnector | None = None,
    ) -> tuple[pl.DataFrame, EntityWorkspace]:
        profile = self.load_profile(dataset_id)
        ws = self.workspace(dataset_id, entity_id)
        df, _ = extract_entity_events(
            source,
            profile,
            entity_id=entity_id,
            output_path=ws.events_path,
        )
        return df, ws

    def import_entity_dataframe(
        self,
        dataset_id: str,
        entity_id: str,
        df: pl.DataFrame,
    ) -> EntityWorkspace:
        """Write an in-memory single-entity DataFrame directly into the managed workspace."""
        ws = self.workspace(dataset_id, entity_id)
        os.makedirs(ws.entity_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=ws.entity_dir, prefix=".tmp_", suffix=".parquet")
        os.close(fd)
        try:
            df.write_parquet(tmp_path)
            os.replace(tmp_path, ws.events_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        return ws

    # ------------------------------------------------------------------
    # Staleness inspection & stage orchestration
    # ------------------------------------------------------------------

    def stage_status(self, dataset_id: str, entity_id: str | None = None) -> dict[str, Any]:
        """Inspect existence and schema/meta freshness of every pipeline stage for an entity."""
        profile = self.load_profile(dataset_id)
        ws = self.workspace(dataset_id, entity_id)
        expected_profile_hash = profile.schema_hash()

        extracted_ready = os.path.isfile(ws.events_path)
        processed_ready = has_processed_artifacts(ws.processed_dir)
        model_ready = has_model_artifacts(ws.model_dir)
        siem_ready = has_siem_artifacts(ws.siem_dir)
        eval_metrics_path = os.path.join(ws.eval_dir, "metrics.json")
        eval_ready = os.path.isfile(eval_metrics_path)

        processed_fresh = False
        data_meta_hash: str | None = None
        if processed_ready:
            meta = _safe_load_json(os.path.join(ws.processed_dir, "meta.json"))
            if meta is None:
                processed_ready = False
            else:
                processed_fresh = meta.get("profile_hash") == expected_profile_hash
                data_meta_hash = compute_meta_hash(meta)

        model_fresh = False
        active_model_version: str | None = None
        if model_ready:
            mcfg = _safe_load_json(os.path.join(ws.model_dir, "model_config.json"))
            if mcfg is None:
                model_ready = False
            else:
                active_model_version = mcfg.get("version_id")
                if processed_fresh:
                    model_fresh = (
                        mcfg.get("data_meta_hash") == data_meta_hash
                        and mcfg.get("profile_hash") == expected_profile_hash
                    )

        eval_fresh = False
        if eval_ready:
            eval_meta = _safe_load_json(eval_metrics_path)
            if eval_meta is None:
                eval_ready = False
            else:
                eval_fresh = (
                    model_fresh
                    and eval_meta.get("model_version_id") == active_model_version
                    and eval_meta.get("data_meta_hash") == data_meta_hash
                )

        siem_fresh = False
        if siem_ready:
            smeta = _safe_load_json(os.path.join(ws.siem_dir, "siem_meta.json"))
            if smeta is None:
                siem_ready = False
            else:
                siem_fresh = smeta.get("profile_hash") == expected_profile_hash

        return {
            "dataset_id": dataset_id,
            "entity_id": ws.entity_id,
            "entity_slug": ws.entity_slug,
            "profile_hash": expected_profile_hash,
            "workspace": ws,
            "extracted": {"ready": extracted_ready, "fresh": extracted_ready},
            "processed": {"ready": processed_ready, "fresh": processed_fresh},
            "model": {"ready": model_ready, "fresh": model_fresh},
            "eval": {"ready": eval_ready, "fresh": eval_fresh},
            "siem": {"ready": siem_ready, "fresh": siem_fresh},
        }

    def run_pipeline(
        self,
        dataset_id: str,
        entity_id: str | None = None,
        *,
        stages: Sequence[str] = ("extract", "preprocess", "train", "evaluate"),
        source: str | SourceSpec | SourceConnector | None = None,
        autotune_preprocess: bool = False,
        force: bool = False,
        preprocess_kwargs: dict[str, Any] | None = None,
        train_kwargs: dict[str, Any] | None = None,
        eval_kwargs: dict[str, Any] | None = None,
        save_plot: bool = False,
    ) -> dict[str, Any]:
        """Run selected pipeline stages for an entity, skipping fresh stages unless force=True."""
        valid_stages = {"extract", "preprocess", "train", "evaluate"}
        unknown = [s for s in stages if s not in valid_stages]
        if unknown:
            raise ValueError(f"Unknown pipeline stages: {unknown}. Expected subset of {sorted(valid_stages)}.")

        profile = self.load_profile(dataset_id)
        ws = self.workspace(dataset_id, entity_id)
        status = self.stage_status(dataset_id, entity_id)
        results: dict[str, Any] = {
            "dataset_id": dataset_id,
            "entity_id": ws.entity_id,
            "workspace": ws,
            "executed_stages": [],
            "skipped_stages": [],
        }

        if "extract" in stages:
            if force or not status["extracted"]["fresh"]:
                df, _ = self.extract_entity(dataset_id, entity_id=entity_id, source=source)
                results["extract"] = {"rows": int(df.height), "events_path": ws.events_path}
                results["executed_stages"].append("extract")
                # Downstream stages become stale after fresh extraction
                force = True
            else:
                results["skipped_stages"].append("extract")

        if "preprocess" in stages:
            if not os.path.isfile(ws.events_path):
                raise FileNotFoundError(
                    f"Entity events Parquet not found at {ws.events_path}; run 'extract' stage first."
                )
            if force or not status["processed"]["fresh"]:
                p_kwargs = dict(preprocess_kwargs or {})
                if autotune_preprocess:
                    suggested, note = suggest_preprocess_params(ws.events_path, profile)
                    for k, v in suggested.items():
                        p_kwargs.setdefault(k, v)
                    results["autotune_preprocess_note"] = note
                meta = run_preprocessing(ws.events_path, profile, ws.processed_dir, **p_kwargs)
                results["preprocess"] = meta
                results["executed_stages"].append("preprocess")
                force = True
            else:
                with open(os.path.join(ws.processed_dir, "meta.json"), "r", encoding="utf-8") as f:
                    results["preprocess"] = json.load(f)
                results["skipped_stages"].append("preprocess")

        if "train" in stages:
            if force or not status["model"]["fresh"]:
                t_kwargs = dict(train_kwargs or {})
                train_cfg = train_model(
                    data_dir=ws.processed_dir,
                    output_dir=ws.model_dir,
                    **t_kwargs,
                )
                results["train"] = train_cfg
                results["executed_stages"].append("train")
                force = True
            else:
                with open(os.path.join(ws.model_dir, "model_config.json"), "r", encoding="utf-8") as f:
                    results["train"] = json.load(f)
                results["skipped_stages"].append("train")

        if "evaluate" in stages:
            e_kwargs = dict(eval_kwargs or {})
            scoring_mode = str(e_kwargs.pop("scoring_mode", "mse"))
            batch_size = int(e_kwargs.pop("batch_size", 32))
            sigma = float(e_kwargs.pop("sigma", 3.0))
            eval_bundle = compute_test_errors(
                data_dir=ws.processed_dir,
                model_dir=ws.model_dir,
                batch_size=batch_size,
                scoring_mode=scoring_mode,
            )
            metrics = run_full_evaluation(
                eval_bundle,
                sigma=sigma,
                processed_dir=ws.processed_dir,
                profile=profile,
                **e_kwargs,
            )
            os.makedirs(ws.eval_dir, exist_ok=True)
            serializable_metrics = {
                k: v.tolist() if hasattr(v, "tolist") else v
                for k, v in metrics.items()
            }
            mcfg = results.get("train") or _safe_load_json(
                os.path.join(ws.model_dir, "model_config.json")
            )
            pmeta = results.get("preprocess") or _safe_load_json(
                os.path.join(ws.processed_dir, "meta.json")
            )
            serializable_metrics["model_version_id"] = mcfg.get("version_id") if mcfg else None
            serializable_metrics["data_meta_hash"] = (
                compute_meta_hash(pmeta)
                if pmeta is not None
                else (mcfg.get("data_meta_hash") if mcfg else None)
            )
            atomic_write_json(os.path.join(ws.eval_dir, "metrics.json"), serializable_metrics)
            if save_plot:
                plot_path = os.path.join(ws.eval_dir, "anomaly_scores.png")
                save_anomaly_plot(
                    eval_bundle["test_errors"],
                    metrics,
                    plot_path=plot_path,
                    show=False,
                    scoring_mode=scoring_mode,
                )
                results["plot_path"] = plot_path
            results["evaluate"] = metrics
            results["executed_stages"].append("evaluate")

        return results

    def create_stream_session(
        self,
        dataset_id: str,
        entity_id: str | None = None,
        *,
        seq_len: int = 10,
        warmup_events: int = 30,
        fail_window: int = 5,
        fast_switch_sec: int = 7200,
        force_preprocess: bool = False,
        **detector_kwargs: Any,
    ):
        """Prepare SIEM metadata (if missing or stale) and return (engine, mem_sink, siem_meta)."""
        from core.siem.detector import load_siem_meta
        from core.siem.engine import (
            create_siem_session,
            preprocess_siem_stream,
        )

        profile = self.load_profile(dataset_id)
        ws = self.workspace(dataset_id, entity_id)
        if not os.path.isfile(ws.events_path):
            raise FileNotFoundError(
                f"Entity events Parquet not found at {ws.events_path}; extract entity first."
            )
        status = self.stage_status(dataset_id, entity_id)
        needs_prep = force_preprocess or not status["siem"]["fresh"]
        if not needs_prep:
            cached = load_siem_meta(ws.siem_dir)
            if (
                int(cached.get("seq_len", -1)) != int(seq_len)
                or int(cached.get("warmup_events", -1)) != int(warmup_events)
                or int(cached.get("fail_window", -1)) != int(fail_window)
                or int(cached.get("fast_switch_sec", -1)) != int(fast_switch_sec)
            ):
                needs_prep = True
        if needs_prep:
            siem_meta = preprocess_siem_stream(
                ws.events_path,
                profile,
                output_dir=ws.siem_dir,
                seq_len=seq_len,
                warmup_events=warmup_events,
                fail_window=fail_window,
                fast_switch_sec=fast_switch_sec,
            )
        else:
            siem_meta = cached
        engine, mem_sink = create_siem_session(ws.events_path, profile, siem_meta, **detector_kwargs)
        return engine, mem_sink, siem_meta
