"""Schema-agnostic & profile-aware synthetic sequential dataset generator (heuristic + SDV)."""

from __future__ import annotations

import math
import os
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from core.presets import rba_dataset_profile
from core.schema import DatasetProfile
from core.sdv_engine import (
    SYNTHESIZER_CHOICES,
    fit_and_sample_normal_events,
    prepare_normal_training_frame,
    save_sdv_report,
)
from core.siem.adapters import AnomalyInjectorFactory

GENERIC_SCENARIOS: tuple[str, ...] = (
    "numeric_spike",
    "unseen_category_burst",
    "cadence_shift",
)
AUTH_SCENARIOS: tuple[str, ...] = (
    "impossible_travel",
    "brute_force_burst",
    "bot_legacy_ua",
)
SCENARIO_CHOICES: tuple[str, ...] = (*AUTH_SCENARIOS, *GENERIC_SCENARIOS)


def available_synthetic_scenarios(profile: DatasetProfile) -> list[str]:
    """Return all synthetic anomaly scenarios compatible with the given DatasetProfile."""
    return AnomalyInjectorFactory.available_scenarios(profile)


def _generate_heuristic_normal_rows(
    profile: DatasetProfile,
    num_rows: int,
    *,
    entity_id: str,
    rng: np.random.Generator,
    start_time: datetime,
) -> list[dict[str, Any]]:
    """Synthesize a realistic normal behavioral baseline matching any DatasetProfile."""
    ts = start_time
    home_country = "US"
    home_city = "Austin"
    home_region = "TX"
    home_asn = "15169"
    home_ips = [f"10.24.1.{i}" for i in range(10, 15)]
    normal_uas = [
        ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0", "Chrome 120.0", "Windows 11", "desktop"),
        ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_2) Safari/17.2", "Safari 17.2", "macOS 14", "desktop"),
    ]

    # Pick stable baseline distributions for arbitrary custom numeric & categorical columns
    custom_num_params: dict[str, tuple[float, float]] = {}
    custom_cat_pools: dict[str, list[str]] = {}
    for col in profile.feature_columns():
        if col.dtype == "numeric":
            if col.role == "amount" or col.log_scale:
                custom_num_params[col.name] = (45.0, 12.0)
            else:
                custom_num_params[col.name] = (float(rng.uniform(15.0, 80.0)), 4.0)
        elif col.dtype == "categorical" and col.role == "none":
            pool_sz = 4 if col.embed else 8
            custom_cat_pools[col.name] = [f"{col.slug}_normal_{k}" for k in range(pool_sz)]

    rows: list[dict[str, Any]] = []
    for _ in range(num_rows):
        delta_sec = int(max(120, rng.lognormal(mean=8.1, sigma=0.55)))
        ts = ts + timedelta(seconds=delta_sec)
        # Bias toward entity's regular working hours (08:00-19:00) without moving backwards
        if ts.hour > 19:
            ts = (ts + timedelta(days=1)).replace(hour=int(rng.integers(9, 18)))
        elif ts.hour < 8:
            ts = ts.replace(hour=int(rng.integers(9, 18)))

        ua_str, br_str, os_str, dev_str = normal_uas[int(rng.integers(0, len(normal_uas)))]
        row: dict[str, Any] = {profile.timestamp_col: ts}
        if profile.entity_col:
            row[profile.entity_col] = entity_id

        for col in profile.columns:
            if col.name in (profile.timestamp_col, profile.entity_col):
                continue
            if col.name == profile.label_col:
                row[col.name] = 0
            elif col.role == "attack_ip":
                row[col.name] = False
            elif col.dtype == "ignore":
                continue
            elif col.role == "ip":
                row[col.name] = home_ips[int(rng.integers(0, len(home_ips)))]
            elif col.role == "country":
                row[col.name] = home_country
            elif col.role == "region":
                row[col.name] = home_region
            elif col.role == "city":
                row[col.name] = home_city
            elif col.role == "asn":
                row[col.name] = home_asn
            elif col.role == "user_agent":
                row[col.name] = ua_str
            elif col.role == "browser":
                row[col.name] = br_str
            elif col.role == "os":
                row[col.name] = os_str
            elif col.role == "device":
                row[col.name] = dev_str
            elif col.role == "outcome":
                row[col.name] = bool(rng.random() > 0.03)
            elif col.dtype == "binary":
                row[col.name] = bool(rng.random() > 0.15)
            elif col.dtype == "numeric":
                mu, sd = custom_num_params[col.name]
                val = float(rng.normal(mu, sd))
                if col.log_scale:
                    val = max(1.0, val)
                row[col.name] = round(val, 4)
            else:
                pool = custom_cat_pools.get(col.name, ["normal_a", "normal_b"])
                row[col.name] = pool[int(rng.integers(0, len(pool)))]

        rows.append(row)
    return rows


def _reconstruct_from_sdv_samples(
    sampled_df: pd.DataFrame,
    profile: DatasetProfile,
    *,
    entity_id: str,
    start_time: datetime,
) -> list[dict[str, Any]]:
    ts = start_time
    rows: list[dict[str, Any]] = []
    has_hour = "hour_of_day" in sampled_df.columns
    has_weekend = "is_weekend" in sampled_df.columns
    for _, srow in sampled_df.iterrows():
        delta_sec = max(30.0, math.expm1(float(srow["log_delta_sec"])))
        candidate = ts + timedelta(seconds=delta_sec)
        if has_hour:
            target_h = float(srow["hour_of_day"])
            if math.isfinite(target_h):
                h_clamped = min(23.99, max(0.0, target_h))
                target_hour = int(h_clamped)
                target_minute = min(59, int(round((h_clamped - target_hour) * 60.0)))
                aligned = candidate.replace(
                    hour=target_hour,
                    minute=target_minute,
                    second=candidate.second,
                    microsecond=0,
                )
                if aligned <= ts:
                    aligned += timedelta(days=1)
                candidate = aligned
        if has_weekend:
            target_weekend = bool(srow["is_weekend"])
            while (candidate.isoweekday() >= 6) != target_weekend:
                candidate += timedelta(days=1)
        ts = candidate
        row: dict[str, Any] = {profile.timestamp_col: ts}
        if profile.entity_col:
            row[profile.entity_col] = entity_id
        for col in profile.columns:
            if col.name in (profile.timestamp_col, profile.entity_col):
                continue
            if col.name == profile.label_col:
                row[col.name] = 0
            elif col.role == "attack_ip":
                row[col.name] = False
            elif col.dtype == "ignore":
                continue
            elif col.name in sampled_df.columns:
                val = srow[col.name]
                if col.dtype == "numeric":
                    row[col.name] = float(val)
                elif col.dtype == "binary":
                    row[col.name] = bool(val)
                else:
                    row[col.name] = str(val)
        rows.append(row)
    return rows


def generate_synthetic_entity(
    profile: DatasetProfile | None = None,
    *,
    num_events: int = 300,
    scenario: str | None = None,
    entity_id: str = "synth_entity_01",
    seed: int = 42,
    output_path: str | None = None,
    output_dir: str = "data",
    synthesizer: str = "heuristic",
    reference_parquet: str | None = None,
    sdv_epochs: int = 40,
    evaluate_sdv: bool = True,
    save_parquet: bool = True,
) -> tuple[pl.DataFrame, str, dict[str, Any] | None]:
    """Generate a realistic single-entity Parquet dataset for ANY DatasetProfile."""
    prof = profile or rba_dataset_profile()
    synth_key = synthesizer.lower()
    if synth_key not in SYNTHESIZER_CHOICES:
        raise ValueError(f"Unsupported synthesizer {synthesizer!r}. Choose from {SYNTHESIZER_CHOICES}.")

    avail = available_synthetic_scenarios(prof)
    chosen_scenario = scenario or avail[0]
    if chosen_scenario not in avail:
        raise ValueError(
            f"Scenario {chosen_scenario!r} is not supported for profile {prof.profile_id!r}. "
            f"Available: {avail}."
        )

    rng = np.random.default_rng(seed)
    start_time = datetime(2025, 1, 15, 9, 0, 0)
    probe_injected = AnomalyInjectorFactory.generate(
        chosen_scenario,
        profile=prof,
        entity_id=entity_id,
        last_timestamp=start_time,
    )
    n_anom = len(probe_injected)
    n_normal = max(25, int(num_events) - n_anom)

    sdv_report: dict[str, Any] | None = None
    if synth_key == "heuristic":
        normal_rows = _generate_heuristic_normal_rows(
            prof, n_normal, entity_id=entity_id, rng=rng, start_time=start_time
        )
    else:
        if reference_parquet is not None:
            ref_df = pl.read_parquet(reference_parquet)
        else:
            seed_rows = _generate_heuristic_normal_rows(
                prof, max(120, n_normal), entity_id=entity_id, rng=rng, start_time=start_time
            )
            ref_df = pl.DataFrame(seed_rows)
        train_pd = prepare_normal_training_frame(ref_df, prof)
        sampled_pd, sdv_report = fit_and_sample_normal_events(
            train_pd,
            prof,
            num_rows=n_normal,
            synthesizer=synth_key,
            epochs=sdv_epochs,
            seed=seed,
            evaluate=evaluate_sdv,
        )
        normal_rows = _reconstruct_from_sdv_samples(
            sampled_pd, prof, entity_id=entity_id, start_time=start_time
        )

    # Inject scenario anomaly strictly after the latest normal event
    last_normal = max(normal_rows, key=lambda r: r[prof.timestamp_col])
    last_ts: datetime = last_normal[prof.timestamp_col]
    injected_events = AnomalyInjectorFactory.generate(
        chosen_scenario,
        profile=prof,
        entity_id=entity_id,
        last_timestamp=last_ts,
        baseline_fields=last_normal,
    )

    anom_rows: list[dict[str, Any]] = []
    for ev in injected_events:
        row = dict(ev.fields)
        row[prof.timestamp_col] = ev.timestamp
        if prof.entity_col:
            row[prof.entity_col] = entity_id
        if prof.label_col:
            row[prof.label_col] = 1 if ev.ground_truth_anomaly else 0
        if (atk_col := prof.column_by_role("attack_ip")) is not None:
            row[atk_col.name] = bool(ev.metadata.get("is_attack_ip", False))
        anom_rows.append(row)

    # Ensure every row has identical key schema
    all_rows = normal_rows + anom_rows
    df = pl.DataFrame(all_rows).sort(prof.timestamp_col)

    if not save_parquet:
        return df, "", sdv_report

    if output_path is None:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"synthetic_{prof.profile_id}_{chosen_scenario}_{entity_id}.parquet")
    else:
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

    df.write_parquet(output_path)
    if sdv_report is not None:
        report_path = os.path.splitext(output_path)[0] + "_sdv_report.json"
        save_sdv_report(sdv_report, report_path)
        sdv_report["report_path"] = report_path

    return df, output_path, sdv_report
