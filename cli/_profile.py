"""Shared CLI profile resolution helper (JSON file, preset name, registered dataset, or auto-profile)."""

from __future__ import annotations

import os

from core.pipeline import PipelineManager
from core.presets import get_preset, list_presets
from core.profiler import AutoProfiler
from core.schema import DatasetProfile


def resolve_cli_profile(
    profile_arg: str | None,
    *,
    source: str | None = None,
    root_dir: str = "artifacts",
    timestamp_col: str | None = None,
    entity_col: str | None = None,
    label_col: str | None = None,
) -> DatasetProfile:
    """Resolve a DatasetProfile from a JSON path, preset name, registered dataset ID, or auto-profiler."""
    if profile_arg:
        if os.path.isfile(profile_arg):
            return DatasetProfile.load(profile_arg)
        if profile_arg.strip().lower() in list_presets():
            return get_preset(profile_arg)
        mgr = PipelineManager(root_dir=root_dir)
        return mgr.load_profile(profile_arg)

    if source:
        return AutoProfiler().profile_source(
            source,
            timestamp_col=timestamp_col,
            entity_col=entity_col,
            label_col=label_col,
        )
    return get_preset("rba_dataset")
