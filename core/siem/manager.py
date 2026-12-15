"""Multi-user router: one isolated StreamingDetector per ``user_id`` with LRU + idle-TTL memory bounds.

Locking model (two levels, never nested in the dangerous order):
- ``_registry_lock`` guards the OrderedDict and counters; it is held only for O(1) bookkeeping.
- each user entry has its own ``lock`` serialising that user's scoring / feedback, so a slow
  gradient step for user A never blocks user B.
Evicted entries are removed from the registry under the global lock, then ``on_evict`` runs
outside it (after acquiring the victim's own lock so an in-flight event finishes first).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from core.siem.engine import StreamingDetector
from core.siem.schema import LoginEvent, SIEMAlert


@dataclass
class _Entry:
    detector: StreamingDetector
    last_seen: datetime | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    evicted: bool = False


class DetectorManager:
    """Route LoginEvents to per-user StreamingDetectors (cold-started on first sight)."""

    def __init__(
        self,
        *,
        max_active_users: int = 10_000,
        idle_ttl_sec: float | None = None,
        detector_kwargs: dict[str, Any] | None = None,
        detector_factory: Callable[[str], StreamingDetector] | None = None,
        on_evict: Callable[[str, StreamingDetector], None] | None = None,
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

        self._registry_lock = threading.Lock()
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._total_events = 0
        self._evictions_lru = 0
        self._evictions_ttl = 0

    def _default_factory(self, user_id: str) -> StreamingDetector:
        return StreamingDetector.from_cold_start(**self.detector_kwargs)

    # ------------------------------------------------------------------ internals
    def _acquire_entry(self, user_id: str) -> _Entry:
        """Return the registered entry for ``user_id`` (creating it), marking it most-recently-used."""
        with self._registry_lock:
            entry = self._entries.get(user_id)
            if entry is not None:
                self._entries.move_to_end(user_id)
                return entry
        # Factory may be slow (P0.4: load from disk) -> build outside the global lock.
        candidate = _Entry(detector=self._factory(user_id))
        victims: list[tuple[str, _Entry]] = []
        with self._registry_lock:
            entry = self._entries.get(user_id)
            if entry is None:
                entry = candidate
                self._entries[user_id] = entry
                while len(self._entries) > self.max_active_users:
                    victims.append(self._entries.popitem(last=False))
                    self._evictions_lru += 1
            else:
                self._entries.move_to_end(user_id)
        self._finalize_evictions(victims)
        return entry

    def _finalize_evictions(self, victims: list[tuple[str, _Entry]]) -> None:
        for uid, entry in victims:
            with entry.lock:  # wait for any in-flight event of the victim
                entry.evicted = True
                if self._on_evict is not None:
                    self._on_evict(uid, entry.detector)

    # ------------------------------------------------------------------ public API
    def score_event(self, event: LoginEvent) -> SIEMAlert:
        user_id = str(event.user_id)
        while True:
            entry = self._acquire_entry(user_id)
            with entry.lock:
                if entry.evicted:  # lost a race with eviction; route to a fresh entry
                    continue
                alert = entry.detector.score_event(event)
                if entry.last_seen is None or event.timestamp > entry.last_seen:
                    entry.last_seen = event.timestamp
            with self._registry_lock:
                self._total_events += 1
            return alert

    def record_feedback(self, user_id: str, event_index: int, tag: str) -> dict[str, Any]:
        with self._registry_lock:
            entry = self._entries.get(str(user_id))
        if entry is None:
            raise KeyError(f"Unknown or evicted user_id {user_id!r}.")
        with entry.lock:
            if entry.evicted:
                raise KeyError(f"Unknown or evicted user_id {user_id!r}.")
            return entry.detector.record_feedback(event_index, tag)

    def get_detector(self, user_id: str) -> StreamingDetector | None:
        with self._registry_lock:
            entry = self._entries.get(str(user_id))
        return None if entry is None else entry.detector

    def evict_user(self, user_id: str) -> bool:
        with self._registry_lock:
            entry = self._entries.pop(str(user_id), None)
        if entry is None:
            return False
        self._finalize_evictions([(str(user_id), entry)])
        return True

    def prune_idle(self, now: datetime | None = None) -> list[str]:
        """Evict users idle longer than ``idle_ttl_sec``.

        ``now`` defaults to the newest event timestamp seen (event clock, not wall clock), so
        historical replays and tests stay deterministic.
        """
        if self.idle_ttl_sec is None:
            return []
        victims: list[tuple[str, _Entry]] = []
        with self._registry_lock:
            seen = [e.last_seen for e in self._entries.values() if e.last_seen is not None]
            ref = now if now is not None else (max(seen) if seen else None)
            if ref is None:
                return []
            for uid, entry in list(self._entries.items()):
                if entry.last_seen is not None and (ref - entry.last_seen).total_seconds() > self.idle_ttl_sec:
                    victims.append((uid, self._entries.pop(uid)))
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
