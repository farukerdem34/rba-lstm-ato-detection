"""Self-contained multi-user ECS soak benchmark engine (stdlib + numpy/torch/core.siem only)."""

from __future__ import annotations

import gc
import os
import platform
import resource
import sys
import tempfile
import time
import tracemalloc
from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.presets import ecs_auth_profile
from core.schema import DatasetProfile
from core.siem.manager import DetectorManager
from core.siem.schema import EventRecord
from core.siem.state_store import SQLiteStateStore

_COUNTRIES = (
    ("US", "CA", "San Jose", "7922", "10.10"),
    ("US", "NY", "New York", "20115", "10.20"),
    ("GB", "ENG", "London", "2856", "10.30"),
    ("DE", "BE", "Berlin", "3320", "10.40"),
    ("FR", "IDF", "Paris", "3215", "10.50"),
    ("JP", "13", "Tokyo", "4713", "10.60"),
    ("CA", "ON", "Toronto", "577", "10.70"),
    ("AU", "NSW", "Sydney", "1221", "10.80"),
)
_USER_AGENTS = (
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0", "Chrome 124", "Windows 10", "desktop"),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4) Safari/17.4", "Safari 17", "macOS 14", "desktop"),
    ("Mozilla/5.0 (X11; Linux x86_64) Firefox/125.0", "Firefox 125", "Linux", "desktop"),
    ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_4) Mobile/15E148", "Mobile Safari", "iOS 17", "mobile"),
)


def _peak_rss_mb() -> float:
    """Return process high-water RSS in MiB (platform-aware: macOS bytes, Linux KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _env_metadata() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
    }


def _percentile_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _latency_summary(values_ms: list[float], wall_sec: float) -> dict[str, Any]:
    st = _percentile_stats(values_ms)
    n = st["count"]
    return {
        "events_measured": n,
        "total_wall_sec": round(float(wall_sec), 4),
        "throughput_eps": round(float(n / max(wall_sec, 1e-9)), 2) if n else 0.0,
        "mean_ms": st["mean"],
        "p50_ms": st["p50"],
        "p95_ms": st["p95"],
        "p99_ms": st["p99"],
        "max_ms": st["max"],
    }


def _disk_sizes(db_path: str) -> tuple[int, int]:
    p = Path(db_path)
    db_bytes = p.stat().st_size if p.exists() else 0
    wal = Path(f"{db_path}-wal")
    wal_bytes = wal.stat().st_size if wal.exists() else 0
    return int(db_bytes), int(wal_bytes)


class _InstrumentedStateStore:
    """Thin timing & payload-size wrapper around SQLiteStateStore implementing StateStore."""

    def __init__(self, inner: SQLiteStateStore) -> None:
        self._inner = inner
        self.save_latencies_ms: list[float] = []
        self.load_latencies_ms: list[float] = []
        self.payload_sizes_bytes: list[float] = []
        self.save_count: int = 0
        self.load_count: int = 0
        self.load_hits: int = 0
        self.load_misses: int = 0
        if hasattr(inner, "save_many"):
            self.save_many = self._save_many_impl  # type: ignore[assignment]

    def save(self, user_id: str, payload: bytes) -> None:
        t0 = time.perf_counter_ns()
        self._inner.save(user_id, payload)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        self.save_count += 1
        self.save_latencies_ms.append(elapsed_ms)
        self.payload_sizes_bytes.append(float(len(payload)))

    def _save_many_impl(self, items: Iterable[tuple[str, bytes]]) -> int:
        materialized = list(items)
        if not materialized:
            return 0
        t0 = time.perf_counter_ns()
        written = self._inner.save_many(materialized)  # type: ignore[attr-defined]
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        per_item_ms = elapsed_ms / len(materialized)
        self.save_count += int(written)
        for _, payload in materialized:
            self.payload_sizes_bytes.append(float(len(payload)))
            self.save_latencies_ms.append(per_item_ms)
        return int(written)

    def load(self, user_id: str) -> bytes | None:
        t0 = time.perf_counter_ns()
        data = self._inner.load(user_id)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        self.load_count += 1
        self.load_latencies_ms.append(elapsed_ms)
        if data is None:
            self.load_misses += 1
        else:
            self.load_hits += 1
        return data

    def delete(self, user_id: str) -> bool:
        return self._inner.delete(user_id)

    def list_users(self) -> list[str]:
        return self._inner.list_users()

    def close(self) -> None:
        self._inner.close()


def _make_ecs_event(
    *,
    user_id: str,
    persona: tuple[int, int, int],
    timestamp: datetime,
    event_id: str,
    failed: bool = False,
) -> EventRecord:
    geo_idx, ua_idx, ip_octet = persona
    country, region, city, asn, ip_prefix = _COUNTRIES[geo_idx]
    ua_orig, ua_name, ua_os, ua_dev = _USER_AGENTS[ua_idx]
    return EventRecord.from_ecs_dict(
        {
            "@timestamp": timestamp.isoformat() + "Z",
            "user": {"name": user_id},
            "source": {
                "ip": f"{ip_prefix}.{ip_octet}.{1 + (timestamp.hour % 250)}",
                "geo": {"country_iso_code": country, "region_name": region, "city_name": city},
                "as": {"number": asn},
            },
            "user_agent": {
                "original": ua_orig,
                "name": ua_name,
                "os": {"full": ua_os},
                "device": {"name": ua_dev},
            },
            "event": {"id": event_id, "outcome": "failure" if failed else "success"},
        }
    )


def _linear_slope_per_1k(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    x_mean = float(np.mean(x_arr))
    denom = float(np.sum((x_arr - x_mean) ** 2))
    if denom <= 1e-12:
        return 0.0
    slope_per_event = float(np.sum((x_arr - x_mean) * (y_arr - float(np.mean(y_arr)))) / denom)
    return slope_per_event * 1000.0


def run_soak_benchmark(
    profile: DatasetProfile | None = None,
    *,
    num_users: int = 1_000,
    events_per_user: int = 5,
    total_events: int | None = None,
    max_active_users: int = 500,
    distribution: str = "zipf",
    zipf_alpha: float = 1.2,
    hidden_dim: int = 16,
    num_layers: int = 1,
    seq_len: int = 8,
    warmup_events: int = 15,
    rnn_type: str = "lstm",
    seed: int = 42,
    duplicate_rate: float = 0.01,
    out_of_order_rate: float = 0.01,
    feedback_interval: int = 500,
    checkpoint_interval: int = 0,
    parity_sample_size: int = 50,
    track_tracemalloc: bool = True,
    db_path: str | None = None,
    num_windows: int = 10,
) -> dict[str, Any]:
    """Run a deterministic multi-user ECS soak benchmark with LRU eviction, SQLite I/O & restart parity."""
    if num_users < 1:
        raise ValueError(f"num_users must be >= 1, got {num_users}")
    if max_active_users < 1:
        raise ValueError(f"max_active_users must be >= 1, got {max_active_users}")
    if distribution not in ("zipf", "uniform"):
        raise ValueError(f"distribution must be 'zipf' or 'uniform', got {distribution!r}")

    prof = profile or ecs_auth_profile()
    resolved_total = int(total_events) if total_events is not None else int(num_users) * int(events_per_user)
    if resolved_total < 1:
        raise ValueError(f"total_events must be >= 1, got {resolved_total}")

    rng = np.random.default_rng(seed)
    user_ids = [f"soak_user_{i:05d}" for i in range(num_users)]
    personas: list[tuple[int, int, int]] = [
        (
            int(rng.integers(0, len(_COUNTRIES))),
            int(rng.integers(0, len(_USER_AGENTS))),
            int(rng.integers(1, 250)),
        )
        for _ in range(num_users)
    ]

    # Precompute Zipf CDF over shuffled user indices so hot users are spread across IDs.
    user_order = np.arange(num_users)
    rng.shuffle(user_order)
    if distribution == "zipf":
        ranks = np.arange(1, num_users + 1, dtype=np.float64)
        weights = 1.0 / np.power(ranks, float(zipf_alpha))
        cdf = np.cumsum(weights) / np.sum(weights)
    else:
        cdf = None

    detector_kwargs: dict[str, Any] = {
        "profile": prof,
        "seq_len": int(seq_len),
        "warmup_events": int(warmup_events),
        "hidden_dim": int(hidden_dim),
        "num_layers": int(num_layers),
        "rnn_type": str(rnn_type),
        "seed": int(seed),
        "out_of_order_policy": "score_only",
    }

    def _execute(target_db_path: str) -> dict[str, Any]:
        started_tm = False
        if track_tracemalloc and not tracemalloc.is_tracing():
            tracemalloc.start()
            started_tm = True

        gc.collect()
        tm_baseline_mb = tracemalloc.get_traced_memory()[0] / (1024.0 * 1024.0) if track_tracemalloc else 0.0

        raw_store = SQLiteStateStore(target_db_path)
        store = _InstrumentedStateStore(raw_store)
        manager = DetectorManager(
            max_active_users=int(max_active_users),
            detector_kwargs=detector_kwargs,
            state_store=store,
        )

        base_ts = datetime(2025, 1, 1, 0, 0, 0)
        last_ts: dict[str, datetime] = {}
        expected_index: dict[str, int] = {}
        expected_phase: dict[str, str] = {}
        last_valid_index: dict[str, int] = {}
        seen_users: set[str] = set()
        recent_events: deque[tuple[int, str, datetime]] = deque(maxlen=2048)

        all_latencies_ms: list[float] = []
        regime_latencies: dict[str, list[float]] = {
            "warmup_cold_start": [],
            "steady_state_resident": [],
            "eviction_or_reload": [],
        }

        win_size = max(1, resolved_total // max(1, int(num_windows)))
        windows: list[dict[str, Any]] = []
        win_latencies: list[float] = []
        win_start_t = time.perf_counter()

        dup_injected = 0
        dup_detected = 0
        ooo_injected = 0
        ooo_detected = 0
        feedback_calls = 0
        feedback_ok = 0
        flush_runs: list[dict[str, Any]] = []
        ev_seq = 0
        coverage_n = min(num_users, resolved_total)
        first_monitoring_event: int | None = None
        tm_post_import_mb: float | None = None

        t_run_start = time.perf_counter()
        try:
            for step in range(resolved_total):
                # Decide event type (duplicate, out-of-order, or normal)
                r = float(rng.random())
                if duplicate_rate > 0 and recent_events and r < duplicate_rate:
                    u_idx, dup_ev_id, dup_ts = recent_events[int(rng.integers(0, len(recent_events)))]
                    uid = user_ids[u_idx]
                    ev = _make_ecs_event(user_id=uid, persona=personas[u_idx], timestamp=dup_ts, event_id=dup_ev_id)
                    dup_injected += 1
                    is_synth_dup = True
                    is_synth_ooo = False
                else:
                    if step < coverage_n:
                        u_idx = int(user_order[step])
                    elif cdf is not None:
                        u_idx = int(user_order[int(np.searchsorted(cdf, float(rng.random())))])
                    else:
                        u_idx = int(rng.integers(0, num_users))
                    uid = user_ids[u_idx]
                    is_synth_dup = False
                    if out_of_order_rate > 0 and uid in last_ts and float(rng.random()) < out_of_order_rate:
                        ts = last_ts[uid] - timedelta(minutes=30)
                        is_synth_ooo = True
                        ooo_injected += 1
                    else:
                        prev = last_ts.get(uid)
                        ts = (
                            base_ts + timedelta(seconds=step * 3)
                            if prev is None
                            else prev + timedelta(minutes=int(rng.integers(15, 90)))
                        )
                        is_synth_ooo = False
                    ev_id = f"soak-{ev_seq}"
                    ev_seq += 1
                    ev = _make_ecs_event(
                        user_id=uid,
                        persona=personas[u_idx],
                        timestamp=ts,
                        event_id=ev_id,
                        failed=(ev_seq % 17 == 0),
                    )
                    if not is_synth_ooo:
                        recent_events.append((u_idx, ev_id, ts))

                loads_hits_before = store.load_hits
                saves_before = store.save_count
                evicts_before = manager.stats()["evictions_lru"]

                t0 = time.perf_counter_ns()
                alert = manager.score_event(ev)
                elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

                all_latencies_ms.append(elapsed_ms)
                win_latencies.append(elapsed_ms)
                seen_users.add(uid)

                if first_monitoring_event is None and alert.phase == "MONITORING":
                    first_monitoring_event = step + 1
                    if track_tracemalloc:
                        tm_post_import_mb = tracemalloc.get_traced_memory()[0] / (1024.0 * 1024.0)

                if (
                    store.load_hits > loads_hits_before
                    or store.save_count > saves_before
                    or manager._evictions_lru > evicts_before  # noqa: SLF001
                ):
                    regime_latencies["eviction_or_reload"].append(elapsed_ms)
                elif alert.phase == "WARMUP":
                    regime_latencies["warmup_cold_start"].append(elapsed_ms)
                else:
                    regime_latencies["steady_state_resident"].append(elapsed_ms)

                if alert.is_duplicate:
                    dup_detected += 1
                elif alert.is_out_of_order:
                    ooo_detected += 1
                else:
                    if not is_synth_dup and not is_synth_ooo:
                        last_ts[uid] = ev.timestamp
                    expected_index[uid] = alert.event_index + 1
                    expected_phase[uid] = alert.phase
                    last_valid_index[uid] = alert.event_index

                # Periodic analyst feedback
                if feedback_interval > 0 and (step + 1) % feedback_interval == 0 and last_valid_index:
                    fb_uid = next(iter(reversed(last_valid_index))) if len(last_valid_index) == 1 else uid
                    if fb_uid in last_valid_index:
                        tag = "false_positive" if (feedback_calls % 2 == 0) else "false_negative"
                        feedback_calls += 1
                        try:
                            manager.record_feedback(fb_uid, last_valid_index[fb_uid], tag)
                            feedback_ok += 1
                        except (KeyError, ValueError):
                            pass

                # Periodic checkpoint
                if checkpoint_interval > 0 and (step + 1) % checkpoint_interval == 0:
                    tf0 = time.perf_counter()
                    flushed = manager.flush_all()
                    flush_runs.append(
                        {
                            "at_event": step + 1,
                            "users_flushed": int(flushed),
                            "duration_ms": round((time.perf_counter() - tf0) * 1000.0, 2),
                        }
                    )

                if (step + 1) % win_size == 0 or (step + 1) == resolved_total:
                    win_wall = time.perf_counter() - win_start_t
                    w_stats = _latency_summary(win_latencies, win_wall)
                    tm_cur_mb, tm_pk_mb = (
                        (x / (1024.0 * 1024.0) for x in tracemalloc.get_traced_memory())
                        if track_tracemalloc
                        else (0.0, 0.0)
                    )
                    m_stats = manager.stats()
                    windows.append(
                        {
                            "events_processed": step + 1,
                            "active_users": int(m_stats["active_users"]),
                            "unique_users_seen": len(seen_users),
                            "evictions_lru": int(m_stats["evictions_lru"]),
                            "throughput_eps": w_stats["throughput_eps"],
                            "p50_ms": w_stats["p50_ms"],
                            "p95_ms": w_stats["p95_ms"],
                            "p99_ms": w_stats["p99_ms"],
                            "peak_rss_mb": round(_peak_rss_mb(), 2),
                            "tracemalloc_current_mb": round(tm_cur_mb, 2),
                            "tracemalloc_peak_mb": round(tm_pk_mb, 2),
                        }
                    )
                    win_latencies = []
                    win_start_t = time.perf_counter()

            total_wall = time.perf_counter() - t_run_start

            # Capture resident vs evicted sets before final flush & restart
            resident_uids = [u for u in expected_index if u in manager]
            evicted_uids = [u for u in expected_index if u not in manager]

            # Final flush_all checkpoint
            tf_final = time.perf_counter()
            final_flushed = manager.flush_all()
            final_flush_ms = round((time.perf_counter() - tf_final) * 1000.0, 2)
            flush_runs.append(
                {
                    "at_event": resolved_total,
                    "users_flushed": int(final_flushed),
                    "duration_ms": final_flush_ms,
                }
            )

            db_bytes, wal_bytes = _disk_sizes(target_db_path)
            persisted_users = len(store.list_users())
            final_mgr_stats = manager.stats()

            tm_final_mb, tm_peak_mb = (
                (x / (1024.0 * 1024.0) for x in tracemalloc.get_traced_memory())
                if track_tracemalloc
                else (0.0, 0.0)
            )
            peak_rss = _peak_rss_mb()

            # Snapshot instrumented store metrics before releasing references
            store_save_lat = list(store.save_latencies_ms)
            store_load_lat = list(store.load_latencies_ms)
            store_payloads = list(store.payload_sizes_bytes)
            io_counts = {
                "save_count": store.save_count,
                "load_count": store.load_count,
                "load_hits": store.load_hits,
                "load_misses": store.load_misses,
            }

            # Close cleanly before restart parity test
            store.close()
            del manager, store, raw_store

            # Restart parity verification on a fresh DetectorManager + SQLiteStateStore
            half = max(1, int(parity_sample_size) // 2)
            sample_res = resident_uids[:half]
            sample_ev = evicted_uids[: max(0, int(parity_sample_size) - len(sample_res))]
            if len(sample_res) + len(sample_ev) < int(parity_sample_size):
                extra_res = resident_uids[len(sample_res) : int(parity_sample_size) - len(sample_ev)]
                sample_res.extend(extra_res)
            sample_uids = sample_res + sample_ev
            uid_to_idx = {u: idx for idx, u in enumerate(user_ids)}

            parity_failures: list[dict[str, Any]] = []
            store2 = SQLiteStateStore(target_db_path)
            try:
                mgr2 = DetectorManager(
                    max_active_users=max(1, min(int(max_active_users), max(1, len(sample_uids)))),
                    detector_kwargs=detector_kwargs,
                    state_store=store2,
                )
                for p_uid in sample_uids:
                    u_idx = uid_to_idx[p_uid]
                    follow_ts = last_ts[p_uid] + timedelta(minutes=45)
                    ev_p = _make_ecs_event(
                        user_id=p_uid,
                        persona=personas[u_idx],
                        timestamp=follow_ts,
                        event_id=f"parity-{p_uid}",
                    )
                    al = mgr2.score_event(ev_p)
                    exp_idx = expected_index[p_uid]
                    if al.event_index != exp_idx:
                        parity_failures.append(
                            {
                                "user_id": p_uid,
                                "reason": "event_index_mismatch",
                                "expected": exp_idx,
                                "actual": al.event_index,
                            }
                        )
                    # Phase may advance from WARMUP -> MONITORING right on warmup_events - 1
                    exp_ph = expected_phase[p_uid]
                    if exp_ph == "MONITORING" and al.phase != "MONITORING":
                        parity_failures.append(
                            {
                                "user_id": p_uid,
                                "reason": "phase_regression",
                                "expected": exp_ph,
                                "actual": al.phase,
                            }
                        )
            finally:
                store2.close()

            # Compute post-saturation memory slope (excluding one-time PyTorch lazy-import window)
            sat_threshold = min(int(max_active_users), len(seen_users))
            sat_windows = [w for w in windows if w["active_users"] >= sat_threshold]
            if first_monitoring_event is not None:
                # Skip the window in which the first MONITORING transition triggered PyTorch lazy imports.
                post_import_sat = [
                    w for w in sat_windows if w["events_processed"] > first_monitoring_event + win_size
                ]
                if len(post_import_sat) >= 2:
                    sat_windows = post_import_sat
            xs = [float(w["events_processed"]) for w in sat_windows]
            ys_key = "tracemalloc_current_mb" if track_tracemalloc else "peak_rss_mb"
            ys = [float(w[ys_key]) for w in sat_windows]
            slope_mb_per_1k = _linear_slope_per_1k(xs, ys)
            active_final = max(1, int(final_mgr_stats["active_users"]))
            tm_ref_mb = tm_post_import_mb if tm_post_import_mb is not None else tm_baseline_mb
            tm_delta_mb = max(0.0, tm_final_mb - tm_ref_mb)
            ram_per_user_kb = (
                (tm_delta_mb * 1024.0 / active_final)
                if track_tracemalloc and tm_delta_mb > 0
                else (peak_rss * 1024.0 / active_final)
            )
            bounded = (len(sat_windows) < 2) or (slope_mb_per_1k <= 5.0)

            save_stats = _percentile_stats(store_save_lat)
            load_stats = _percentile_stats(store_load_lat)
            payload_stats = _percentile_stats(store_payloads)

            return {
                "env": _env_metadata(),
                "profile_id": prof.profile_id,
                "config": {
                    "num_users": int(num_users),
                    "events_per_user": int(events_per_user),
                    "total_events": int(resolved_total),
                    "max_active_users": int(max_active_users),
                    "distribution": str(distribution),
                    "zipf_alpha": float(zipf_alpha),
                    "hidden_dim": int(hidden_dim),
                    "num_layers": int(num_layers),
                    "seq_len": int(seq_len),
                    "warmup_events": int(warmup_events),
                    "rnn_type": str(rnn_type),
                    "seed": int(seed),
                    "duplicate_rate": float(duplicate_rate),
                    "out_of_order_rate": float(out_of_order_rate),
                    "feedback_interval": int(feedback_interval),
                    "checkpoint_interval": int(checkpoint_interval),
                    "parity_sample_size": int(parity_sample_size),
                    "track_tracemalloc": bool(track_tracemalloc),
                },
                "throughput_and_latency": {
                    "overall": _latency_summary(all_latencies_ms, total_wall),
                    "by_regime": {
                        k: _latency_summary(v, sum(v) / 1000.0) for k, v in regime_latencies.items()
                    },
                    "windows": windows,
                },
                "memory": {
                    "peak_rss_mb": round(peak_rss, 2),
                    "tracemalloc_baseline_mb": round(tm_baseline_mb, 2),
                    "tracemalloc_post_import_mb": round(tm_post_import_mb, 2) if tm_post_import_mb is not None else None,
                    "tracemalloc_final_mb": round(tm_final_mb, 2),
                    "tracemalloc_peak_mb": round(tm_peak_mb, 2),
                    "ram_per_active_user_kb": round(ram_per_user_kb, 2),
                    "post_saturation_windows": len(sat_windows),
                    "post_saturation_slope_mb_per_1k_events": round(slope_mb_per_1k, 4),
                    "bounded_after_saturation": bool(bounded),
                },
                "sqlite_io": {
                    "save_count": int(io_counts["save_count"]),
                    "load_count": int(io_counts["load_count"]),
                    "load_hits": int(io_counts["load_hits"]),
                    "load_misses": int(io_counts["load_misses"]),
                    "save_latency_ms": save_stats,
                    "load_latency_ms": load_stats,
                    "payload_bytes": payload_stats,
                    "flush_all_runs": flush_runs,
                    "final_db_bytes": int(db_bytes),
                    "final_wal_bytes": int(wal_bytes),
                    "total_disk_bytes": int(db_bytes + wal_bytes),
                    "persisted_users": int(persisted_users),
                    "bytes_per_persisted_user": round(
                        (db_bytes + wal_bytes) / max(1, persisted_users), 1
                    ),
                    "evictions_lru": int(final_mgr_stats["evictions_lru"]),
                    "evictions_ttl": int(final_mgr_stats["evictions_ttl"]),
                },
                "workload_counters": {
                    "unique_users_seen": len(seen_users),
                    "duplicates_injected": int(dup_injected),
                    "duplicates_detected": int(dup_detected),
                    "out_of_order_injected": int(ooo_injected),
                    "out_of_order_detected": int(ooo_detected),
                    "feedback_calls": int(feedback_calls),
                    "feedback_succeeded": int(feedback_ok),
                },
                "restart_parity": {
                    "sampled_users": len(sample_uids),
                    "sampled_resident": len(sample_res),
                    "sampled_evicted": len(sample_ev),
                    "failures": parity_failures,
                    "passed": len(parity_failures) == 0,
                },
            }
        finally:
            if started_tm and tracemalloc.is_tracing():
                tracemalloc.stop()

    if db_path is not None:
        return _execute(str(db_path))
    with tempfile.TemporaryDirectory(prefix="rba_lstm_soak_") as tmp_dir:
        return _execute(os.path.join(tmp_dir, "soak.db"))
