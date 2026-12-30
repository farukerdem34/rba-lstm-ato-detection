"""Multi-user router: one isolated StreamingDetector per ``user_id`` with LRU + idle-TTL memory bounds.

Locking model (two levels, never nested in the dangerous order):
- ``_registry_lock`` guards the OrderedDict and counters; it is held only for O(1) bookkeeping.
- each user entry has its own ``lock`` serialising that user's scoring / feedback, so a slow
  gradient step for user A never blocks user B.
Evicted entries are removed from the registry under the global lock, then ``on_evict`` runs
outside it (after acquiring the victim's own lock so an in-flight event finishes first).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.siem.detector import StreamingDetector
from core.siem.drift import PopulationSketchTracker
from core.siem.schema import EventRecord, SIEMAlert
from core.siem.state_store import StateStore

logger = logging.getLogger(__name__)


@dataclass
class _Entry:
    detector: StreamingDetector
    last_seen: datetime | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    evicted: bool = False
    dirty: bool = False


class DetectorManager:
    """Route EventRecords to per-entity StreamingDetectors (cold-started on first sight)."""

    def __init__(
        self,
        *,
        max_active_users: int = 10_000,
        idle_ttl_sec: float | None = None,
        detector_kwargs: dict[str, Any] | None = None,
        detector_factory: Callable[[str], StreamingDetector] | None = None,
        on_evict: Callable[[str, StreamingDetector], None] | None = None,
        state_store: StateStore | None = None,
        enable_population_sketch: bool = True,
        population_spray_threshold: int = 5,
        population_asn_threshold: int = 5,
        max_evict_gen: int | None = None,
        population_state_path: str | Path | None = None,
    ) -> None:
        if int(max_active_users) < 1:
            raise ValueError(f"max_active_users must be >= 1, got {max_active_users}")
        if idle_ttl_sec is not None and float(idle_ttl_sec) <= 0:
            raise ValueError(f"idle_ttl_sec must be > 0 or None, got {idle_ttl_sec}")
        self.max_active_users = int(max_active_users)
        self.idle_ttl_sec = None if idle_ttl_sec is None else float(idle_ttl_sec)
        self.detector_kwargs: dict[str, Any] = dict(detector_kwargs or {})
        self._factory = detector_factory or self._default_factory
        self._on_evict = on_evict
        self.state_store = state_store
        # user_id -> Event set once its evicted state is durably saved (evict-vs-reload barrier)
        self._evicting: dict[str, threading.Event] = {}
        # user_id -> eviction generation; bounded LRU map so churned users don't leak memory
        self._evict_gen: OrderedDict[str, int] = OrderedDict()
        self._max_evict_gen = (
            max(1, int(max_evict_gen))
            if max_evict_gen is not None
            else max(64, self.max_active_users * 4)
        )

        self._registry_lock = threading.Lock()
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._total_events = 0
        self._evictions_lru = 0
        self._evictions_ttl = 0
        self.enable_population_sketch = bool(enable_population_sketch)
        self.population_spray_threshold = max(2, int(population_spray_threshold))
        self.population_asn_threshold = max(2, int(population_asn_threshold))
        self._population_state_path: Path | None = self._resolve_population_state_path(population_state_path)
        self._population_dirty = False
        self.population_tracker: PopulationSketchTracker | None = (
            self._load_population_tracker() if self.enable_population_sketch else None
        )

    def _resolve_population_state_path(self, explicit_path: str | Path | None) -> Path | None:
        if explicit_path is not None:
            return Path(explicit_path)
        db_path = getattr(self.state_store, "db_path", None)
        if db_path and str(db_path) != ":memory:":
            return Path(f"{db_path}.population.json")
        return None

    def _load_population_tracker(self) -> PopulationSketchTracker:
        path = self._population_state_path
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return PopulationSketchTracker.from_dict(data)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to load population sketch state from %s; starting fresh", path)
        return PopulationSketchTracker()

    def flush_population_tracker(self) -> bool:
        """Atomically persist population sketch summary state alongside the state store."""
        if self.population_tracker is None or self._population_state_path is None:
            return False
        if not self._population_dirty:
            return False
        path = self._population_state_path
        tmp_path = path.with_suffix(f"{path.suffix}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self.population_tracker.to_dict(), separators=(",", ":"))
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
            self._population_dirty = False
            return True
        except Exception:  # noqa: BLE001
            logger.exception("Failed to persist population sketch state to %s", path)
            return False

    def _default_factory(self, user_id: str) -> StreamingDetector:
        return StreamingDetector.from_cold_start(**self.detector_kwargs)

    def _create_detector(self, user_id: str, *, preloaded_payload: bytes | None = None) -> StreamingDetector:
        if preloaded_payload is not None:
            return StreamingDetector.from_state(preloaded_payload)
        if self.state_store is not None:
            payload = self.state_store.load(user_id)
            if payload is not None:
                return StreamingDetector.from_state(payload)
        return self._factory(user_id)

    # ------------------------------------------------------------------ internals
    def _acquire_entry(self, user_id: str, *, preloaded_payload: bytes | None = None) -> _Entry:
        """Return the registered entry for ``user_id`` (creating it), marking it most-recently-used."""
        while True:
            with self._registry_lock:
                entry = self._entries.get(user_id)
                if entry is not None:
                    self._entries.move_to_end(user_id)
                    return entry
                pending = self._evicting.get(user_id)
                gen = self._evict_gen.get(user_id, 0)
            if pending is not None:
                pending.wait()  # never reload state that is still being written by an eviction
                continue
            # Load / factory may be slow (disk I/O) -> build outside the global lock.
            candidate = _Entry(detector=self._create_detector(user_id, preloaded_payload=preloaded_payload))
            victims: list[tuple[str, _Entry]] = []
            pending_after: threading.Event | None = None
            with self._registry_lock:
                entry = self._entries.get(user_id)
                if entry is not None:
                    self._entries.move_to_end(user_id)
                elif user_id in self._evicting:
                    pending_after = self._evicting[user_id]
                elif self._evict_gen.get(user_id, 0) != gen:
                    preloaded_payload = None
                    continue  # user was evicted (and re-saved) while we loaded -> our copy is stale
                else:
                    entry = candidate
                    self._entries[user_id] = entry
                    while len(self._entries) > self.max_active_users:
                        victims.append(self._pop_for_eviction_locked())
                        self._evictions_lru += 1
            if pending_after is not None:
                pending_after.wait()
                preloaded_payload = None
                continue
            self._finalize_evictions(victims)
            return entry

    def _pop_for_eviction_locked(self, user_id: str | None = None) -> tuple[str, _Entry]:
        """Remove an entry (LRU head if ``user_id`` is None) and raise its reload barrier. Registry lock held."""
        if user_id is None:
            uid, entry = self._entries.popitem(last=False)
        else:
            uid, entry = user_id, self._entries.pop(user_id)
        self._evicting.setdefault(uid, threading.Event())
        self._evict_gen[uid] = self._evict_gen.get(uid, 0) + 1
        self._evict_gen.move_to_end(uid)
        if len(self._evict_gen) > self._max_evict_gen:
            for old_uid in list(self._evict_gen):
                if len(self._evict_gen) <= self._max_evict_gen:
                    break
                if old_uid not in self._evicting:
                    self._evict_gen.pop(old_uid, None)
        return uid, entry

    def _finalize_evictions(self, victims: list[tuple[str, _Entry]]) -> None:
        for uid, entry in victims:
            try:
                with entry.lock:  # wait for any in-flight event of the victim
                    entry.evicted = True
                    if self.state_store is not None:
                        self.state_store.save(uid, entry.detector.save_state())
                    if self._on_evict is not None:
                        self._on_evict(uid, entry.detector)
            finally:
                with self._registry_lock:
                    barrier = self._evicting.pop(uid, None)
                if barrier is not None:
                    barrier.set()

    # ------------------------------------------------------------------ public API
    def score_event(self, event: EventRecord) -> SIEMAlert:
        user_id = str(event.entity_id)
        ip = next(
            (event.fields[k] for k in ("IP Address", "ip", "source.ip") if event.fields.get(k) is not None),
            None,
        )
        asn = next(
            (event.fields[k] for k in ("ASN", "asn", "source.as.number") if event.fields.get(k) is not None),
            None,
        )
        ip_str = None if ip is None else str(ip)
        asn_str = None if asn is None else str(asn)
        ts_sec = (
            event.timestamp.replace(tzinfo=UTC).timestamp()
            if event.timestamp.tzinfo is None
            else event.timestamp.astimezone(UTC).timestamp()
        )
        ip_stats = (
            self.population_tracker.query_ip(ip_str, timestamp_sec=ts_sec)
            if self.population_tracker is not None
            else None
        )
        asn_stats = (
            self.population_tracker.query_asn(asn_str, timestamp_sec=ts_sec)
            if self.population_tracker is not None
            else None
        )

        while True:
            entry = self._acquire_entry(user_id)
            with entry.lock:
                if entry.evicted:  # lost a race with eviction; route to a fresh entry
                    continue
                alert = entry.detector.score_event(event)
                entry.dirty = True
                if entry.last_seen is None or event.timestamp > entry.last_seen:
                    entry.last_seen = event.timestamp
            if ip_stats is not None and ip_stats["distinct_failed_users"] >= self.population_spray_threshold:
                new_rules = list(alert.triggered_rules)
                if "population_password_spray" not in new_rules:
                    new_rules.append("population_password_spray")
                new_reasons = [*alert.top_reasons, {"feature": "ip", "reason": "population_password_spray"}]
                alert = replace(
                    alert,
                    tier="ALERT" if alert.tier_level < 2 else alert.tier,
                    tier_level=max(alert.tier_level, 2),
                    escalated=True,
                    triggered_rules=new_rules,
                    top_reasons=new_reasons,
                    normalized_score=max(float(alert.normalized_score or 0.0), 72.0),
                )
            if asn_stats is not None and asn_stats["distinct_users"] >= self.population_asn_threshold:
                if alert.tier_level >= 1:
                    alert = replace(
                        alert,
                        top_reasons=[*alert.top_reasons, {"feature": "asn", "reason": "org_wide_asn_shift"}],
                    )
            if self.population_tracker is not None and not alert.is_duplicate:
                if "event.outcome" in event.fields and "Login Successful" not in event.fields:
                    failed = str(event.fields.get("event.outcome", "")).lower() in ("failure", "failed", "deny", "denied", "error")
                else:
                    login_ok = event.fields.get("Login Successful", True)
                    failed = not bool(login_ok) if isinstance(login_ok, bool) else str(login_ok).lower() in ("false", "0", "no")
                self.population_tracker.update(ip=ip_str, asn=asn_str, user_id=user_id, failed=failed, timestamp_sec=ts_sec)
                self._population_dirty = True
            with self._registry_lock:
                self._total_events += 1
            return alert

    def configure_all(self, **kwargs: Any) -> int:
        """Thread-safely update default detector kwargs and reconfigure all active detectors."""
        with self._registry_lock:
            self.detector_kwargs.update(kwargs)
            entries = list(self._entries.values())
        updated = 0
        for entry in entries:
            with entry.lock:
                if entry.evicted:
                    continue
                entry.detector.configure(**kwargs)
                updated += 1
        return updated

    def record_feedback(self, user_id: str, event_index: int, tag: str) -> dict[str, Any]:
        uid = str(user_id)
        for _ in range(5):
            with self._registry_lock:
                entry = self._entries.get(uid)
                pending = self._evicting.get(uid)
            if entry is None:
                if self.state_store is None:
                    raise KeyError(f"Unknown or evicted user_id {user_id!r}.")
                if pending is not None:
                    # Wait for in-flight eviction to finish before checking/reloading from SQLite.
                    pending.wait()
                with self._registry_lock:
                    entry = self._entries.get(uid)
                if entry is None:
                    payload = self.state_store.load(uid)
                    if payload is None:
                        raise KeyError(f"Unknown or evicted user_id {user_id!r}.")
                    entry = self._acquire_entry(uid, preloaded_payload=payload)
            with entry.lock:
                if entry.evicted:
                    if self.state_store is None:
                        raise KeyError(f"Unknown or evicted user_id {user_id!r}.")
                    continue
                result = entry.detector.record_feedback(event_index, tag)
                if self.state_store is not None:
                    self.state_store.save(uid, entry.detector.save_state())
                    entry.dirty = False
                else:
                    entry.dirty = True
                return result
        raise KeyError(f"Unknown or evicted user_id {user_id!r} (eviction race retry limit exceeded).")

    def get_detector(self, user_id: str) -> StreamingDetector | None:
        with self._registry_lock:
            entry = self._entries.get(str(user_id))
        return None if entry is None else entry.detector

    def evict_user(self, user_id: str) -> bool:
        uid = str(user_id)
        with self._registry_lock:
            if uid not in self._entries:
                return False
            victim = self._pop_for_eviction_locked(uid)
        self._finalize_evictions([victim])
        return True

    def flush_user(self, user_id: str) -> bool:
        """Checkpoint one active user to the state store (no eviction). Returns False if not active."""
        if self.state_store is None:
            raise RuntimeError("flush_user requires a state_store.")
        with self._registry_lock:
            entry = self._entries.get(str(user_id))
        if entry is None:
            return False
        with entry.lock:
            if entry.evicted:
                return False  # eviction already persisted it
            self.state_store.save(str(user_id), entry.detector.save_state())
            entry.dirty = False
        return True

    def flush_all(self, *, batch_size: int = 128) -> int:
        """Checkpoint every dirty active user (graceful shutdown / periodic checkpoint). Returns users written."""
        if self.state_store is None:
            raise RuntimeError("flush_all requires a state_store.")
        with self._registry_lock:
            snapshot = list(self._entries.items())
        save_many = getattr(self.state_store, "save_many", None)
        if callable(save_many):
            total_written = 0
            chunk_cap = max(1, int(batch_size))
            batch: list[tuple[str, bytes]] = []
            batch_entries: list[_Entry] = []
            for uid, entry in snapshot:
                with entry.lock:
                    if entry.evicted or not entry.dirty:
                        continue
                    batch.append((uid, entry.detector.save_state()))
                    batch_entries.append(entry)
                    entry.dirty = False
                if len(batch) >= chunk_cap:
                    try:
                        total_written += int(save_many(batch))
                    except Exception:
                        for e in batch_entries:
                            with e.lock:
                                e.dirty = True
                        raise
                    batch.clear()
                    batch_entries.clear()
            if batch:
                try:
                    total_written += int(save_many(batch))
                except Exception:
                    for e in batch_entries:
                        with e.lock:
                            e.dirty = True
                    raise
            self.flush_population_tracker()
            return total_written
        written = 0
        for uid, entry in snapshot:
            with entry.lock:
                if entry.evicted or not entry.dirty:
                    continue
            if self.flush_user(uid):
                written += 1
        self.flush_population_tracker()
        return written

    def prune_idle(self, now: datetime | None = None) -> list[str]:
        """Evict users idle longer than ``idle_ttl_sec``.

        ``now`` defaults to the newest event timestamp seen (event clock, not wall clock), so
        historical replays and tests stay deterministic.
        """
        if self.idle_ttl_sec is None:
            return []
        with self._registry_lock:
            snapshot = list(self._entries.items())
        # Read each entry's last_seen under its own lock (never nesting under _registry_lock).
        timestamps: list[tuple[str, _Entry, datetime]] = []
        for uid, entry in snapshot:
            with entry.lock:
                if entry.evicted or entry.last_seen is None:
                    continue
                timestamps.append((uid, entry, entry.last_seen))
        if not timestamps:
            return []
        ref = now if now is not None else max(ts for _, _, ts in timestamps)
        candidates = [
            (uid, entry)
            for uid, entry, ts in timestamps
            if (ref - ts).total_seconds() > self.idle_ttl_sec
        ]
        if not candidates:
            return []
        victims: list[tuple[str, _Entry]] = []
        with self._registry_lock:
            for uid, entry in candidates:
                cur = self._entries.get(uid)
                if cur is entry:
                    victims.append(self._pop_for_eviction_locked(uid))
            self._evictions_ttl += len(victims)
        self._finalize_evictions(victims)
        return [uid for uid, _ in victims]

    def stats(self) -> dict[str, Any]:
        with self._registry_lock:
            detectors = [e.detector for e in self._entries.values()]
            out = {
                "active_users": len(detectors),
                "total_events": self._total_events,
                "evictions_lru": self._evictions_lru,
                "evictions_ttl": self._evictions_ttl,
            }
        phases = [d.current_phase for d in detectors]
        out["warmup_users"] = phases.count("WARMUP")
        out["monitoring_users"] = phases.count("MONITORING")
        return out

    def __len__(self) -> int:
        with self._registry_lock:
            return len(self._entries)

    def __contains__(self, user_id: object) -> bool:
        with self._registry_lock:
            return str(user_id) in self._entries
