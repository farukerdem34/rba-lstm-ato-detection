"""Adaptive streaming drift, persistence, outlier derating, time-decayed stats, and population sketches."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any


def compute_outlier_derate_weight(
    z: float,
    z0: float = 1.0,
    tau: float = 0.75,
    z_cut: float = 3.0,
) -> float:
    """Return a smooth continuous weight in [0.0, 1.0] for online training updates.

    - ``z <= z0`` -> ``1.0`` (normal event, full weight)
    - ``z >= z_cut`` -> ``0.0`` (extreme outlier, zero weight)
    - ``z0 < z < z_cut`` -> smooth exponential decay rescaled to [0, 1].
    """
    if z <= z0:
        return 1.0
    if z >= z_cut or z_cut <= z0:
        return 0.0
    tau_safe = max(1e-6, float(tau))
    raw_z = math.exp(-(((z - z0) / tau_safe) ** 2))
    raw_cut = math.exp(-(((z_cut - z0) / tau_safe) ** 2))
    denom = 1.0 - raw_cut
    if denom <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, (raw_z - raw_cut) / denom))


class TimeDecayedStats:
    """Delta-t exponential moving mean and variance with CV floor and weighted updates."""

    def __init__(
        self,
        *,
        decay_half_life_sec: float = 14.0 * 86_400.0,
        gamma_min: float = 0.85,
        gamma_max: float = 0.995,
        c_min: float = 0.15,
        eps: float = 1e-6,
    ) -> None:
        self.decay_half_life_sec = max(1.0, float(decay_half_life_sec))
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.c_min = float(c_min)
        self.eps = float(eps)

        self.mean: float = 0.0
        self.var: float = 0.0
        self.weight_sum: float = 0.0
        self.count: int = 0
        self.last_ts: float | None = None

    def _compute_gamma(self, timestamp_sec: float) -> float:
        if self.last_ts is None:
            return self.gamma_max
        dt = max(0.0, float(timestamp_sec) - self.last_ts)
        raw = 0.5 ** (dt / self.decay_half_life_sec)
        return max(self.gamma_min, min(self.gamma_max, raw))

    def update(self, value: float, timestamp_sec: float, weight: float = 1.0) -> None:
        w = max(0.0, float(weight))
        if w <= 0.0:
            return
        val = float(value)
        ts = float(timestamp_sec)
        if self.count == 0 or self.weight_sum <= 0.0:
            self.mean = val
            self.var = 0.0
            self.weight_sum = w
            self.count = 1
            self.last_ts = ts
            return

        gamma = self._compute_gamma(ts)
        decayed_w = gamma * self.weight_sum
        new_w_sum = decayed_w + w
        old_mean = self.mean
        new_mean = old_mean + (w / new_w_sum) * (val - old_mean)
        # Decayed second moment update
        new_var = (gamma * self.weight_sum * self.var + w * (val - old_mean) * (val - new_mean)) / new_w_sum
        self.mean = new_mean
        self.var = max(0.0, new_var)
        self.weight_sum = new_w_sum
        self.count += 1
        self.last_ts = ts

    @property
    def std(self) -> float:
        floor = max(self.eps, self.c_min * abs(self.mean))
        return max(floor, math.sqrt(max(0.0, self.var)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "decay_half_life_sec": self.decay_half_life_sec,
            "gamma_min": self.gamma_min,
            "gamma_max": self.gamma_max,
            "c_min": self.c_min,
            "eps": self.eps,
            "mean": self.mean,
            "var": self.var,
            "weight_sum": self.weight_sum,
            "count": self.count,
            "last_ts": self.last_ts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TimeDecayedStats:
        obj = cls(
            decay_half_life_sec=float(data.get("decay_half_life_sec", 14.0 * 86_400.0)),
            gamma_min=float(data.get("gamma_min", 0.85)),
            gamma_max=float(data.get("gamma_max", 0.995)),
            c_min=float(data.get("c_min", 0.15)),
            eps=float(data.get("eps", 1e-6)),
        )
        obj.mean = float(data.get("mean", 0.0))
        obj.var = float(data.get("var", 0.0))
        obj.weight_sum = float(data.get("weight_sum", 0.0))
        obj.count = int(data.get("count", 0))
        last_ts = data.get("last_ts")
        obj.last_ts = None if last_ts is None else float(last_ts)
        return obj


@dataclass
class ChangePointResult:
    shift_detected: bool = False
    in_probation: bool = False
    probation_committed: bool = False
    should_undo: bool = False
    undo_reason: str | None = None
    level_z: float = 0.0
    scale_ratio: float = 1.0


class UndoableChangePointDetector:
    """Ring-buffer change-point detector with upper-tail trimming and probation rollback.

    Fed only non-BLOCK, non-rule-escalated MONITORING scores so genuine regime
    shifts (e.g. new ISP / travel) can be learned without Drift Catch-22, while
    attack-induced shifts are rolled back via probation.
    """

    def __init__(
        self,
        *,
        window_size: int = 12,
        probation_events: int = 15,
        z_threshold: float = 2.5,
        scale_threshold: float = 2.0,
        trim_fraction: float = 0.05,
    ) -> None:
        self.window_size = max(4, int(window_size))
        self.probation_events = max(1, int(probation_events))
        self.z_threshold = float(z_threshold)
        self.scale_threshold = float(scale_threshold)
        self.trim_fraction = float(trim_fraction)

        self.buffer: deque[float] = deque(maxlen=2 * self.window_size)
        self.in_probation: bool = False
        self.probation_remaining: int = 0
        self.pre_shift_mean: float = 0.0
        self.shift_mean: float = 0.0
        self.snapshot: Any = None

    def _trimmed_stats(self, values: list[float]) -> tuple[float, float]:
        if not values:
            return 0.0, 1e-6
        s = sorted(values)
        k = int(math.floor(len(s) * self.trim_fraction))
        if k > 0 and len(s) - k >= 2:
            s = s[: len(s) - k]
        n = len(s)
        mean = sum(s) / n
        var = sum((x - mean) ** 2 for x in s) / max(1, n - 1)
        return mean, max(1e-6, math.sqrt(var))

    def update(self, score: float) -> ChangePointResult:
        val = float(score)
        self.buffer.append(val)

        if self.in_probation:
            self.probation_remaining -= 1
            # Check for reversion back to pre-shift baseline
            if len(self.buffer) >= self.window_size:
                recent = list(self.buffer)[-self.window_size :]
                recent_mean, _ = self._trimmed_stats(recent)
                dist_pre = abs(recent_mean - self.pre_shift_mean)
                dist_shift = abs(recent_mean - self.shift_mean)
                if dist_pre < 0.5 * dist_shift and abs(self.shift_mean - self.pre_shift_mean) > 1e-6:
                    return ChangePointResult(
                        in_probation=True,
                        should_undo=True,
                        undo_reason="reversion",
                    )

            if self.probation_remaining <= 0:
                self.in_probation = False
                self.snapshot = None
                return ChangePointResult(
                    in_probation=False,
                    probation_committed=True,
                )
            return ChangePointResult(in_probation=True)

        if len(self.buffer) < 2 * self.window_size:
            return ChangePointResult()

        arr = list(self.buffer)
        base = arr[: self.window_size]
        recent = arr[self.window_size :]
        mean_b, std_b = self._trimmed_stats(base)
        mean_r, std_r = self._trimmed_stats(recent)

        se = math.sqrt((std_b**2 + std_r**2) / self.window_size + 1e-12)
        level_z = (mean_r - mean_b) / se
        scale_ratio = max(std_r / max(1e-6, std_b), std_b / max(1e-6, std_r))

        if abs(level_z) >= self.z_threshold or scale_ratio >= self.scale_threshold:
            self.in_probation = True
            self.probation_remaining = self.probation_events
            self.pre_shift_mean = mean_b
            self.shift_mean = mean_r
            return ChangePointResult(
                shift_detected=True,
                in_probation=True,
                level_z=level_z,
                scale_ratio=scale_ratio,
            )

        return ChangePointResult(level_z=level_z, scale_ratio=scale_ratio)

    def attach_snapshot(self, snapshot: Any) -> None:
        self.snapshot = snapshot

    def consume_snapshot(self) -> Any:
        snap = self.snapshot
        self.snapshot = None
        self.in_probation = False
        self.probation_remaining = 0
        self.buffer.clear()
        return snap

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_size": self.window_size,
            "probation_events": self.probation_events,
            "z_threshold": self.z_threshold,
            "scale_threshold": self.scale_threshold,
            "trim_fraction": self.trim_fraction,
            "buffer": list(self.buffer),
            "in_probation": self.in_probation,
            "probation_remaining": self.probation_remaining,
            "pre_shift_mean": self.pre_shift_mean,
            "shift_mean": self.shift_mean,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UndoableChangePointDetector:
        obj = cls(
            window_size=int(data.get("window_size", 12)),
            probation_events=int(data.get("probation_events", 15)),
            z_threshold=float(data.get("z_threshold", 2.5)),
            scale_threshold=float(data.get("scale_threshold", 2.0)),
            trim_fraction=float(data.get("trim_fraction", 0.05)),
        )
        obj.buffer = deque((float(x) for x in data.get("buffer", [])), maxlen=2 * obj.window_size)
        obj.in_probation = bool(data.get("in_probation", False))
        obj.probation_remaining = int(data.get("probation_remaining", 0))
        obj.pre_shift_mean = float(data.get("pre_shift_mean", 0.0))
        obj.shift_mean = float(data.get("shift_mean", 0.0))
        return obj


@dataclass
class PersistenceResult:
    is_persistent: bool = False
    z_persist: float = 0.0
    streak_len: int = 0
    mean_excess_z: float = 0.0
    should_escalate: bool = False
    suppress_train: bool = False


class MultiEventPersistenceTracker:
    """Detect sustained slow-and-low moderate anomalies across a sliding window."""

    def __init__(
        self,
        *,
        window_size: int = 8,
        min_fill_ratio: float = 0.75,
        decay: float = 0.8,
        z_persist_threshold: float = 2.0,
        excess_z_floor: float = 1.0,
        ref_duration: float = 5.0,
        ref_excess: float = 1.2,
    ) -> None:
        self.window_size = max(2, int(window_size))
        self.min_fill_ratio = float(min_fill_ratio)
        self.decay = float(decay)
        self.z_persist_threshold = float(z_persist_threshold)
        self.excess_z_floor = float(excess_z_floor)
        self.ref_duration = max(1.0, float(ref_duration))
        self.ref_excess = max(0.1, float(ref_excess))

        self.z_buffer: deque[float] = deque(maxlen=self.window_size)
        self.streak_len: int = 0
        self.streak_excess_sum: float = 0.0

    def update(self, z_score: float) -> PersistenceResult:
        z = float(z_score)
        self.z_buffer.append(z)

        if z >= self.excess_z_floor:
            self.streak_len += 1
            self.streak_excess_sum += z - self.excess_z_floor
        else:
            self.streak_len = 0
            self.streak_excess_sum = 0.0

        mean_excess = (self.streak_excess_sum / self.streak_len) if self.streak_len > 0 else 0.0

        min_events = max(1, int(math.ceil(self.window_size * self.min_fill_ratio)))
        if len(self.z_buffer) < min_events:
            return PersistenceResult(
                streak_len=self.streak_len,
                mean_excess_z=mean_excess,
            )

        vals = list(self.z_buffer)
        n = len(vals)
        # Geometrically weighted mean (most recent has weight 1.0)
        weights = [self.decay ** (n - 1 - i) for i in range(n)]
        w_sum = sum(weights)
        w_sq_sum = sum(w * w for w in weights)
        z_bar = sum(w * v for w, v in zip(weights, vals)) / w_sum

        # Online lag-1 autocorrelation estimate
        mean_v = sum(vals) / n
        num = sum((vals[i] - mean_v) * (vals[i - 1] - mean_v) for i in range(1, n))
        den = sum((v - mean_v) ** 2 for v in vals)
        rho = max(-0.9, min(0.9, num / den)) if den > 1e-12 else 0.0

        se_eff = math.sqrt((w_sq_sum / (w_sum**2)) * ((1.0 + rho) / max(0.05, 1.0 - rho)))
        z_persist = z_bar / max(1e-6, se_eff)

        # 2D [duration, mean_excess_z] Gaussian streak score
        streak_score = (self.streak_len / self.ref_duration) ** 2 + (mean_excess / self.ref_excess) ** 2
        is_persistent = (z_persist >= self.z_persist_threshold and self.streak_len >= 3) or (
            streak_score >= 1.0 and self.streak_len >= 3
        )

        return PersistenceResult(
            is_persistent=is_persistent,
            z_persist=z_persist,
            streak_len=self.streak_len,
            mean_excess_z=mean_excess,
            should_escalate=is_persistent,
            suppress_train=is_persistent,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_size": self.window_size,
            "min_fill_ratio": self.min_fill_ratio,
            "decay": self.decay,
            "z_persist_threshold": self.z_persist_threshold,
            "excess_z_floor": self.excess_z_floor,
            "ref_duration": self.ref_duration,
            "ref_excess": self.ref_excess,
            "z_buffer": list(self.z_buffer),
            "streak_len": self.streak_len,
            "streak_excess_sum": self.streak_excess_sum,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultiEventPersistenceTracker:
        obj = cls(
            window_size=int(data.get("window_size", 8)),
            min_fill_ratio=float(data.get("min_fill_ratio", 0.75)),
            decay=float(data.get("decay", 0.8)),
            z_persist_threshold=float(data.get("z_persist_threshold", 2.0)),
            excess_z_floor=float(data.get("excess_z_floor", 1.0)),
            ref_duration=float(data.get("ref_duration", 5.0)),
            ref_excess=float(data.get("ref_excess", 1.2)),
        )
        obj.z_buffer = deque((float(x) for x in data.get("z_buffer", [])), maxlen=obj.window_size)
        obj.streak_len = int(data.get("streak_len", 0))
        obj.streak_excess_sum = float(data.get("streak_excess_sum", 0.0))
        return obj


class _CountMinSketch:
    """Fixed-memory 4 x 2048 Count-Min Sketch with periodic halving decay."""

    def __init__(self, depth: int = 4, width: int = 2048, decay_interval: int = 50_000) -> None:
        self.depth = int(depth)
        self.width = int(width)
        self.decay_interval = max(0, int(decay_interval))
        self._updates: int = 0
        self.tables: list[list[int]] = [[0] * self.width for _ in range(self.depth)]

    def _hash(self, key: str, row: int) -> int:
        digest = hashlib.blake2b(f"{row}:{key}".encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.width

    def decay(self) -> None:
        for row in self.tables:
            for i in range(self.width):
                row[i] >>= 1

    def add(self, key: str, count: int = 1) -> None:
        for r in range(self.depth):
            idx = self._hash(key, r)
            self.tables[r][idx] += count
        self._updates += 1
        if self.decay_interval > 0 and self._updates >= self.decay_interval:
            self.decay()
            self._updates = 0

    def query(self, key: str) -> int:
        return min(self.tables[r][self._hash(key, r)] for r in range(self.depth))

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "width": self.width,
            "decay_interval": self.decay_interval,
            "updates": self._updates,
            "tables": [list(row) for row in self.tables],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _CountMinSketch:
        depth = int(data.get("depth", 4))
        width = int(data.get("width", 2048))
        decay_interval = int(data.get("decay_interval", 50_000))
        obj = cls(depth=depth, width=width, decay_interval=decay_interval)
        obj._updates = int(data.get("updates", 0))
        raw_tables = data.get("tables")
        if isinstance(raw_tables, list) and len(raw_tables) == depth:
            obj.tables = [
                [int(v) for v in row[:width]] + [0] * max(0, width - len(row))
                for row in raw_tables
            ]
        return obj


class PopulationSketchTracker:
    """Fixed-memory population tracker for IP password-spraying and org-wide ASN shifts.

    Always query causally *before* calling ``update`` for the current event.
    """

    def __init__(
        self,
        *,
        cms_depth: int = 4,
        cms_width: int = 2048,
        decay_interval: int = 50_000,
        max_tracked_keys: int = 4096,
        max_users_per_key: int = 256,
        window_sec: float = 3600.0,
    ) -> None:
        self.cms_depth = int(cms_depth)
        self.cms_width = int(cms_width)
        self.decay_interval = max(0, int(decay_interval))
        self.max_tracked_keys = int(max_tracked_keys)
        self.max_users_per_key = int(max_users_per_key)
        self.window_sec = max(1.0, float(window_sec))
        self._lock = threading.Lock()

        self._ip_cms = _CountMinSketch(self.cms_depth, self.cms_width, self.decay_interval)
        self._asn_cms = _CountMinSketch(self.cms_depth, self.cms_width, self.decay_interval)
        self._ip_users: OrderedDict[str, dict[str, float]] = OrderedDict()
        self._ip_failed_users: OrderedDict[str, dict[str, float]] = OrderedDict()
        self._asn_users: OrderedDict[str, dict[str, float]] = OrderedDict()

    def _prune_expired(self, store: OrderedDict[str, dict[str, float]], key: str, now_sec: float) -> dict[str, float]:
        users = store.get(key)
        if not users:
            return {}
        cutoff = now_sec - self.window_sec
        expired = [u for u, ts in users.items() if ts < cutoff]
        for u in expired:
            del users[u]
        if not users:
            del store[key]
            return {}
        return users

    def _add_distinct(
        self,
        store: OrderedDict[str, dict[str, float]],
        key: str,
        user_id: str,
        now_sec: float,
    ) -> None:
        if key in store:
            store.move_to_end(key)
            users = self._prune_expired(store, key, now_sec)
            if not users:
                users = {}
                store[key] = users
        else:
            users = {}
            store[key] = users
            while len(store) > self.max_tracked_keys:
                store.popitem(last=False)
        if user_id in users or len(users) < self.max_users_per_key:
            users[user_id] = now_sec

    def query_ip(self, ip: str | None, *, timestamp_sec: float | None = None) -> dict[str, int]:
        if not ip:
            return {"total_count": 0, "distinct_users": 0, "distinct_failed_users": 0}
        now_sec = time.time() if timestamp_sec is None else float(timestamp_sec)
        with self._lock:
            return {
                "total_count": self._ip_cms.query(ip),
                "distinct_users": len(self._prune_expired(self._ip_users, ip, now_sec)),
                "distinct_failed_users": len(self._prune_expired(self._ip_failed_users, ip, now_sec)),
            }

    def query_asn(self, asn: str | None, *, timestamp_sec: float | None = None) -> dict[str, int]:
        if not asn:
            return {"total_count": 0, "distinct_users": 0}
        now_sec = time.time() if timestamp_sec is None else float(timestamp_sec)
        with self._lock:
            return {
                "total_count": self._asn_cms.query(asn),
                "distinct_users": len(self._prune_expired(self._asn_users, asn, now_sec)),
            }

    def update(
        self,
        *,
        ip: str | None,
        asn: str | None,
        user_id: str,
        failed: bool = False,
        timestamp_sec: float | None = None,
    ) -> None:
        uid = str(user_id)
        now_sec = time.time() if timestamp_sec is None else float(timestamp_sec)
        with self._lock:
            if ip:
                self._ip_cms.add(ip)
                self._add_distinct(self._ip_users, ip, uid, now_sec)
                if failed:
                    self._add_distinct(self._ip_failed_users, ip, uid, now_sec)
            if asn:
                self._asn_cms.add(asn)
                self._add_distinct(self._asn_users, asn, uid, now_sec)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cms_depth": self.cms_depth,
                "cms_width": self.cms_width,
                "decay_interval": self.decay_interval,
                "max_tracked_keys": self.max_tracked_keys,
                "max_users_per_key": self.max_users_per_key,
                "window_sec": self.window_sec,
                "ip_cms": self._ip_cms.to_dict(),
                "asn_cms": self._asn_cms.to_dict(),
                "ip_users": {k: dict(v) for k, v in self._ip_users.items()},
                "ip_failed_users": {k: dict(v) for k, v in self._ip_failed_users.items()},
                "asn_users": {k: dict(v) for k, v in self._asn_users.items()},
            }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PopulationSketchTracker:
        obj = cls(
            cms_depth=int(data.get("cms_depth", 4)),
            cms_width=int(data.get("cms_width", 2048)),
            decay_interval=int(data.get("decay_interval", 50_000)),
            max_tracked_keys=int(data.get("max_tracked_keys", 4096)),
            max_users_per_key=int(data.get("max_users_per_key", 256)),
            window_sec=float(data.get("window_sec", 3600.0)),
        )
        if isinstance(data.get("ip_cms"), dict):
            obj._ip_cms = _CountMinSketch.from_dict(data["ip_cms"])
        if isinstance(data.get("asn_cms"), dict):
            obj._asn_cms = _CountMinSketch.from_dict(data["asn_cms"])
        for field_name, attr in (
            ("ip_users", "_ip_users"),
            ("ip_failed_users", "_ip_failed_users"),
            ("asn_users", "_asn_users"),
        ):
            raw = data.get(field_name)
            if isinstance(raw, dict):
                store: OrderedDict[str, dict[str, float]] = OrderedDict()
                for k, users in raw.items():
                    if isinstance(users, dict):
                        store[str(k)] = {str(u): float(ts) for u, ts in users.items()}
                setattr(obj, attr, store)
        return obj
