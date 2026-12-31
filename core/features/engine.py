"""Composable causal feature engine with guaranteed batch-stream numerical parity."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import polars as pl

from core.features.parsing import (
    AUTO_UA_RE,
    LEGACY_OS_RE,
    clean_categorical_value,
    extract_browser_family,
    extract_ip_subnet,
    extract_os_family,
    is_private_ip_value,
    normalize_binary_series,
    normalize_binary_value,
    parse_timestamp_column,
    parse_timestamp_value,
)
from core.schema import ColumnSpec, DatasetProfile

_CANONICAL_ROLE_KEYS: frozenset[str] = frozenset(
    {"ip", "country", "region", "city", "asn", "outcome", "user_agent", "browser", "os", "device"}
)


def _compute_causal_hour_zscore(hours: np.ndarray) -> np.ndarray:
    """Strictly causal (t' < t) circular hour deviation Z-score in [0, 6]."""
    n = len(hours)
    z = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return z

    angles = 2.0 * np.pi * hours.astype(np.float64) / 24.0
    sin_h = np.sin(angles)
    cos_h = np.cos(angles)

    cum_sin = np.concatenate(([0.0], np.cumsum(sin_h[:-1])))
    cum_cos = np.concatenate(([0.0], np.cumsum(cos_h[:-1])))
    counts = np.arange(n, dtype=np.float64)

    valid = counts >= 2.0
    mean_sin = np.zeros(n, dtype=np.float64)
    mean_cos = np.zeros(n, dtype=np.float64)
    mean_sin[valid] = cum_sin[valid] / counts[valid]
    mean_cos[valid] = cum_cos[valid] / counts[valid]

    mean_angle = np.arctan2(mean_sin[valid], mean_cos[valid]) % (2.0 * np.pi)
    mean_hour = mean_angle * (24.0 / (2.0 * np.pi))

    diff = np.abs(hours[valid] - mean_hour)
    circ_diff = np.minimum(diff, 24.0 - diff)

    r_len = np.clip(np.hypot(mean_sin[valid], mean_cos[valid]), 1e-6, 1.0)
    circ_std_rad = np.sqrt(-2.0 * np.log(r_len))
    circ_std_hours = np.maximum(circ_std_rad * (24.0 / (2.0 * np.pi)), 1.0)

    z[valid] = np.clip(circ_diff / circ_std_hours, 0.0, 6.0)
    return z


MINIMUM_COEFFICIENT_OF_VARIATION = 1e-4
DEFAULT_DECAY_HALF_LIFE_SEC = 30.0 * 86400.0
DIRICHLET_ALPHA0 = 0.5
DIRICHLET_SURPRISAL_CAP = 10.0
TOD_KAPPA = 4.0
TOD_SURPRISAL_CAP = 8.0
_TOD_BIN_ANGLES = [2.0 * math.pi * b / 24.0 for b in range(24)]
_TOD_KERNEL_NORM = sum(math.exp(TOD_KAPPA * math.cos(a)) for a in _TOD_BIN_ANGLES)


def _tod_surprisal_from_hist(hist: list[float], frac_hour: float) -> float:
    """Compute Von Mises kernel density surprisal from a 24-bin histogram."""
    theta = 2.0 * math.pi * frac_hour / 24.0
    total_w = sum(hist)
    if total_w <= 0.0:
        return min(TOD_SURPRISAL_CAP, -math.log(1.0 / 24.0))
    weighted_sum = 0.0
    for b, w_b in enumerate(hist):
        if w_b > 0.0:
            weighted_sum += w_b * math.exp(TOD_KAPPA * math.cos(theta - _TOD_BIN_ANGLES[b]))
    p = ((weighted_sum / _TOD_KERNEL_NORM) + (1.0 / 24.0)) / (total_w + 1.0)
    return min(TOD_SURPRISAL_CAP, -math.log(max(p, 1e-12)))


def _compute_causal_tod_surprisal(
    frac_hours: np.ndarray,
    is_weekends: np.ndarray,
    timestamps: np.ndarray,
    half_life_sec: float = DEFAULT_DECAY_HALF_LIFE_SEC,
) -> np.ndarray:
    """Strictly causal (t' < t) 2x24 exponentially decayed Von Mises ToD surprisal."""
    n = len(frac_hours)
    out = np.zeros(n, dtype=np.float64)
    hists: list[list[float]] = [[0.0] * 24, [0.0] * 24]
    last_ts: list[float | None] = [None, None]
    ln2 = math.log(2.0)

    for i in range(n):
        fh = float(frac_hours[i])
        g = int(is_weekends[i])
        ts = float(timestamps[i])
        if last_ts[g] is not None and half_life_sec > 0.0:
            decay = math.exp(-ln2 * max(0.0, ts - last_ts[g]) / half_life_sec)
            hists[g] = [w * decay for w in hists[g]]
        out[i] = _tod_surprisal_from_hist(hists[g], fh)
        b = int(fh) % 24
        hists[g][b] += 1.0
        last_ts[g] = ts
    return out


def _compute_causal_dirichlet_surprisal(
    values: list[str],
    timestamps: np.ndarray,
    half_life_sec: float = DEFAULT_DECAY_HALF_LIFE_SEC,
    alpha0: float = DIRICHLET_ALPHA0,
) -> np.ndarray:
    """Strictly causal (t' < t) time-decayed Dirichlet-Multinomial categorical surprisal."""
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    w_map: dict[str, tuple[float, float]] = {}
    total_w = 0.0
    last_ts_w: float | None = None
    ln2 = math.log(2.0)

    for i in range(n):
        val = values[i]
        ts = float(timestamps[i])
        if last_ts_w is not None and half_life_sec > 0.0:
            total_w *= math.exp(-ln2 * max(0.0, ts - last_ts_w) / half_life_sec)
        if val in w_map:
            w_k_prev, last_ts_k = w_map[val]
            w_k = w_k_prev * math.exp(-ln2 * max(0.0, ts - last_ts_k) / half_life_sec) if half_life_sec > 0.0 else w_k_prev
        else:
            w_k = 0.0

        k_t = len(w_map)
        p = (w_k + alpha0) / (total_w + alpha0 * (k_t + 1))
        out[i] = min(DIRICHLET_SURPRISAL_CAP, -math.log(max(p, 1e-12)))

        w_map[val] = (w_k + 1.0, ts)
        total_w += 1.0
        last_ts_w = ts
    return out


def _compute_causal_welford_zscore(
    values: np.ndarray,
    timestamps: np.ndarray | None = None,
    decay_half_life_sec: float | None = DEFAULT_DECAY_HALF_LIFE_SEC,
) -> np.ndarray:
    """Strictly causal (t' < t) time-decayed Welford z-score in [0, 6] with CV floor."""
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    w = 0.0
    mean = 0.0
    m2 = 0.0
    eff_count = 0
    last_ts: float | None = None
    use_decay = timestamps is not None and decay_half_life_sec is not None and decay_half_life_sec > 0.0
    ln2 = math.log(2.0)

    for i in range(n):
        v = float(values[i])
        if use_decay:
            ts = float(timestamps[i])
            if last_ts is not None:
                dt = max(0.0, ts - last_ts)
                decay = math.exp(-ln2 * dt / decay_half_life_sec)
                w *= decay
                m2 *= decay
            last_ts = ts

        if eff_count >= 2 and w > 0.0:
            var = max(0.0, m2 / w)
            sigma_floor = max(1e-3, MINIMUM_COEFFICIENT_OF_VARIATION * abs(mean))
            std = max(math.sqrt(var), sigma_floor)
            out[i] = min(6.0, max(0.0, abs(v - mean) / std))

        eff_count += 1
        w_new = w + 1.0
        delta = v - mean
        mean += delta / w_new
        delta2 = v - mean
        m2 += delta * delta2
        w = w_new
    return out


@dataclass(frozen=True)
class FeaturePlan:
    """Deterministic feature layout derived from a DatasetProfile."""

    col_keys: dict[str, str]
    num_cols: tuple[str, ...]
    cat_cols: tuple[str, ...]
    has_temporal: bool
    has_numeric: bool
    has_cat_novelty: bool
    has_ip: bool
    has_geo: bool
    has_outcome: bool
    has_ua: bool
    ip_col: ColumnSpec | None
    country_col: ColumnSpec | None
    outcome_col: ColumnSpec | None
    ua_col: ColumnSpec | None
    browser_col: ColumnSpec | None
    os_col: ColumnSpec | None
    numeric_cols: tuple[ColumnSpec, ...]
    binary_cols: tuple[ColumnSpec, ...]
    novelty_cols: tuple[ColumnSpec, ...]
    change_cols: tuple[ColumnSpec, ...]
    distinct_24h_cols: tuple[ColumnSpec, ...]
    embed_cols: tuple[ColumnSpec, ...]


def build_feature_plan(profile: DatasetProfile) -> FeaturePlan:
    """Resolve canonical keys and ordered (num_cols, cat_cols) from a DatasetProfile."""
    role_counts = Counter(
        c.role for c in profile.feature_columns() if c.role in _CANONICAL_ROLE_KEYS
    )
    used_keys: set[str] = set()
    col_keys: dict[str, str] = {}
    for col in profile.feature_columns():
        if col.role in _CANONICAL_ROLE_KEYS and role_counts[col.role] == 1:
            candidate = col.role
        else:
            candidate = col.slug
        key = candidate
        suffix = 2
        while key in used_keys:
            key = f"{candidate}_{suffix}"
            suffix += 1
        used_keys.add(key)
        col_keys[col.name] = key

    packs = set(profile.feature_packs)
    active_sem = set(profile.active_semantic_packs())
    has_temporal = "temporal" in packs
    has_numeric = "numeric" in packs
    has_cat_novelty = "categorical_novelty" in packs
    has_ip = "ip" in active_sem
    has_geo = "geo" in active_sem
    has_outcome = "outcome" in active_sem
    has_ua = "user_agent" in active_sem

    ip_col = profile.column_by_role("ip") if has_ip else None
    country_col = profile.column_by_role("country") if has_geo else None
    outcome_col = profile.column_by_role("outcome") if has_outcome else None
    ua_col = profile.column_by_role("user_agent") if has_ua else None
    browser_col = profile.column_by_role("browser") if has_ua else None
    os_col = profile.column_by_role("os") if has_ua else None

    numeric_cols = tuple(c for c in profile.feature_columns() if c.dtype == "numeric")
    binary_cols = tuple(c for c in profile.feature_columns() if c.dtype == "binary")
    novelty_cols = tuple(profile.novelty_columns()) if has_cat_novelty else ()
    change_cols = tuple(profile.change_columns()) if has_cat_novelty else ()
    distinct_24h_cols = tuple(profile.distinct_24h_columns()) if has_cat_novelty else ()
    embed_cols = tuple(profile.embedded_columns())

    num_cols: list[str] = []
    seen_num: set[str] = set()

    def _add_num(name: str) -> None:
        if name not in seen_num:
            seen_num.add(name)
            num_cols.append(name)

    # 1. Temporal pack
    if has_temporal:
        for feat in (
            "hour_sin",
            "hour_cos",
            "weekday_sin",
            "weekday_cos",
            "is_weekend",
            "causal_hour_zscore",
            "causal_tod_surprisal",
            "log_time_delta",
            "log_event_count_1h",
            "log_event_count_24h",
        ):
            _add_num(feat)

    # 2. Numeric & binary pack
    if has_numeric:
        for col in binary_cols:
            _add_num(col_keys[col.name])
        for col in numeric_cols:
            key = col_keys[col.name]
            base_name = f"log_{key}" if col.log_scale else key
            _add_num(base_name)
            _add_num(f"delta_{key}")
            _add_num(f"causal_z_{key}")

    # 3. Semantic packs
    if has_ip:
        _add_num("is_private_ip")
        _add_num("is_new_ip_subnet_16")
        _add_num("hist_freq_ip_subnet_16")
    if has_geo:
        _add_num("fast_country_switch")
    if has_outcome:
        _add_num("prev_failed")
        _add_num("recent_fail_rate")
        _add_num("log_failed_count_1h")
        _add_num("log_failed_count_24h")
    if has_ua:
        _add_num("is_legacy_or_auto_ua")
        _add_num("is_new_browser_family")
        _add_num("hist_freq_browser_family")
        _add_num("is_new_os_family")
        _add_num("hist_freq_os_family")

    # 4. Categorical change, velocity, and novelty features
    if has_cat_novelty:
        for col in change_cols:
            _add_num(f"{col_keys[col.name]}_changed")
        for col in distinct_24h_cols:
            _add_num(f"log_distinct_{col_keys[col.name]}_24h")
        for col in novelty_cols:
            key = col_keys[col.name]
            _add_num(f"is_new_{key}")
            _add_num(f"hist_freq_{key}")
            _add_num(f"cat_surprisal_{key}")

    # 5. Categorical embedding columns
    cat_cols: list[str] = [col.name for col in embed_cols]
    if has_ua:
        if "browser_family" not in cat_cols:
            cat_cols.append("browser_family")
        if "os_family" not in cat_cols:
            cat_cols.append("os_family")

    if not num_cols:
        raise ValueError(
            "FeaturePlan produced 0 numeric features. Enable at least 'temporal', 'numeric', or 'categorical_novelty'."
        )

    return FeaturePlan(
        col_keys=col_keys,
        num_cols=tuple(num_cols),
        cat_cols=tuple(cat_cols),
        has_temporal=has_temporal,
        has_numeric=has_numeric,
        has_cat_novelty=has_cat_novelty,
        has_ip=has_ip,
        has_geo=has_geo,
        has_outcome=has_outcome,
        has_ua=has_ua,
        ip_col=ip_col,
        country_col=country_col,
        outcome_col=outcome_col,
        ua_col=ua_col,
        browser_col=browser_col,
        os_col=os_col,
        numeric_cols=numeric_cols,
        binary_cols=binary_cols,
        novelty_cols=novelty_cols,
        change_cols=change_cols,
        distinct_24h_cols=distinct_24h_cols,
        embed_cols=embed_cols,
    )


class CausalStreamState:
    """Strictly causal (t' < t) O(1) incremental feature state driven by a FeaturePlan."""

    def __init__(
        self,
        profile: DatasetProfile,
        plan: FeaturePlan,
        *,
        fail_window: int = 5,
        fast_switch_sec: int = 7200,
        max_tracked_categories: int = 1024,
    ) -> None:
        self.profile = profile
        self.plan = plan
        self.fail_window = max(1, int(fail_window))
        self.fast_switch_sec = int(fast_switch_sec)
        self.max_tracked_categories = max(16, int(max_tracked_categories))
        self.reset()

    def _inc_bounded(self, counter: Counter[str], key: str, value: int) -> None:
        # shortcut: evicts oldest-inserted/lowest-count key once cap is reached; upgrade to Space-Saving if exact heavy hitters matter
        counter[key] = value
        if len(counter) > self.max_tracked_categories:
            victim = min(counter, key=counter.__getitem__)
            del counter[victim]

    def reset(self) -> None:
        self.total_seen: int = 0
        self.prev_timestamp: datetime | None = None
        self.prev_cat_vals: dict[str, str | None] = {c.name: None for c in self.plan.change_cols}
        if self.plan.country_col is not None:
            self.prev_cat_vals.setdefault(self.plan.country_col.name, None)
        self.prev_outcome: int | None = None
        self.prev_num_vals: dict[str, float | None] = {c.name: None for c in self.plan.numeric_cols}

        # Time-decayed Welford online stats per numeric column: [w, mean, m2, eff_count]
        self._welford: dict[str, list[float]] = {c.name: [0.0, 0.0, 0.0, 0.0] for c in self.plan.numeric_cols}

        # Novelty counters
        novelty_keys = [self.plan.col_keys[c.name] for c in self.plan.novelty_cols]
        if self.plan.has_ip:
            novelty_keys.append("ip_subnet_16")
        if self.plan.has_ua:
            novelty_keys.extend(["browser_family", "os_family"])
        self._counts: dict[str, Counter[str]] = {k: Counter() for k in novelty_keys}
        self._dirichlet_counts: dict[str, dict[str, tuple[float, float]]] = {
            self.plan.col_keys[c.name]: {} for c in self.plan.novelty_cols
        }
        self._dirichlet_totals: dict[str, tuple[float, float | None]] = {
            self.plan.col_keys[c.name]: (0.0, None) for c in self.plan.novelty_cols
        }

        # Rolling failure window & O(1) amortized 1h/24h sliding windows
        self._recent_fails: deque[int] = deque(maxlen=self.fail_window)
        # Committed entries strictly earlier than current timestamp: (ts, is_failed, distinct_tuple)
        self._window_24h: deque[tuple[datetime, int, tuple[str, ...]]] = deque()
        self._window_1h: deque[tuple[datetime, int]] = deque()
        self._failed_24h: int = 0
        self._failed_1h: int = 0
        self._distinct_24h_counts: list[Counter[str]] = [Counter() for _ in self.plan.distinct_24h_cols]
        # Buffer events at the current timestamp so tied timestamps match Polars closed="left" (< ts)
        self._pending_ts: datetime | None = None
        self._pending_events: list[tuple[datetime, int, tuple[str, ...]]] = []

        # Circular hour running sums
        self._cum_sin: float = 0.0
        self._cum_cos: float = 0.0
        self._hour_count: int = 0
        # 2x24 (weekday/weekend) exponentially decayed ToD histogram
        self._tod_hist: list[list[float]] = [[0.0] * 24, [0.0] * 24]
        self._tod_last_ts: list[float | None] = [None, None]

    def to_state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the full causal state (no pickle)."""
        return {
            "profile": self.profile.to_dict(),
            "fail_window": self.fail_window,
            "fast_switch_sec": self.fast_switch_sec,
            "max_tracked_categories": self.max_tracked_categories,
            "total_seen": self.total_seen,
            "prev_timestamp": self.prev_timestamp.isoformat() if self.prev_timestamp else None,
            "prev_cat_vals": dict(self.prev_cat_vals),
            "prev_outcome": self.prev_outcome,
            "prev_num_vals": dict(self.prev_num_vals),
            "welford": {k: list(v) for k, v in self._welford.items()},
            "counts": {k: dict(c) for k, c in self._counts.items()},
            "dirichlet_counts": {
                k: {val: [float(w_k), float(ts_k)] for val, (w_k, ts_k) in v.items()}
                for k, v in self._dirichlet_counts.items()
            },
            "dirichlet_totals": {
                k: [float(w_tot), (float(ts_tot) if ts_tot is not None else None)]
                for k, (w_tot, ts_tot) in self._dirichlet_totals.items()
            },
            "recent_fails": list(self._recent_fails),
            "window_24h": [[ts.isoformat(), int(f), list(vals)] for ts, f, vals in self._window_24h],
            "window_1h": [[ts.isoformat(), int(f)] for ts, f in self._window_1h],
            "pending_ts": self._pending_ts.isoformat() if self._pending_ts else None,
            "pending_events": [[ts.isoformat(), int(f), list(vals)] for ts, f, vals in self._pending_events],
            "cum_sin": self._cum_sin,
            "cum_cos": self._cum_cos,
            "hour_count": self._hour_count,
            "tod_hist": [list(h) for h in self._tod_hist],
            "tod_last_ts": list(self._tod_last_ts),
        }

    @classmethod
    def from_state_dict(
        cls,
        data: dict[str, Any],
        *,
        profile: DatasetProfile | None = None,
        plan: FeaturePlan | None = None,
    ) -> CausalStreamState:
        """Rebuild a CausalStreamState from :meth:`to_state_dict` output."""
        resolved_profile = profile if profile is not None else DatasetProfile.from_dict(data["profile"])
        resolved_plan = plan if plan is not None else build_feature_plan(resolved_profile)
        st = cls(
            resolved_profile,
            resolved_plan,
            fail_window=int(data["fail_window"]),
            fast_switch_sec=int(data["fast_switch_sec"]),
            max_tracked_categories=int(data.get("max_tracked_categories", 1024)),
        )
        st.total_seen = int(data["total_seen"])
        ts = data["prev_timestamp"]
        st.prev_timestamp = datetime.fromisoformat(ts) if ts else None
        st.prev_cat_vals = {k: v for k, v in data["prev_cat_vals"].items()}
        st.prev_outcome = None if data["prev_outcome"] is None else int(data["prev_outcome"])
        st.prev_num_vals = {
            k: (None if v is None else float(v)) for k, v in data["prev_num_vals"].items()
        }
        for k, v in data["welford"].items():
            vals = [float(x) for x in v]
            if len(vals) == 3:
                vals.append(0.0)
            st._welford[k] = vals
        for k, c in data["counts"].items():
            st._counts[k] = Counter({str(val): int(cnt) for val, cnt in c.items()})
        for k, v in data.get("dirichlet_counts", {}).items():
            st._dirichlet_counts[k] = {str(ck): (float(cv[0]), float(cv[1])) for ck, cv in v.items()}
        for k, v in data.get("dirichlet_totals", {}).items():
            st._dirichlet_totals[k] = (float(v[0]), float(v[1]) if v[1] is not None else None)
        st._recent_fails.extend(int(x) for x in data["recent_fails"])
        for t, f, vals in data["window_24h"]:
            ts_entry = datetime.fromisoformat(t)
            fail_entry = int(f)
            vals_entry = tuple(str(x) for x in vals)
            st._window_24h.append((ts_entry, fail_entry, vals_entry))
            st._failed_24h += fail_entry
            for idx, v in enumerate(vals_entry):
                st._distinct_24h_counts[idx][v] += 1
        if "window_1h" in data:
            for t, f in data["window_1h"]:
                fail_entry = int(f)
                st._window_1h.append((datetime.fromisoformat(t), fail_entry))
                st._failed_1h += fail_entry
        elif st.prev_timestamp is not None:
            cutoff_1h = st.prev_timestamp - timedelta(hours=1)
            for ts_entry, fail_entry, _ in st._window_24h:
                if ts_entry >= cutoff_1h:
                    st._window_1h.append((ts_entry, fail_entry))
                    st._failed_1h += fail_entry
        pts = data.get("pending_ts")
        st._pending_ts = datetime.fromisoformat(pts) if pts else None
        st._pending_events = [
            (datetime.fromisoformat(t), int(f), tuple(str(x) for x in vals))
            for t, f, vals in data.get("pending_events", [])
        ]
        st._cum_sin = float(data["cum_sin"])
        st._cum_cos = float(data["cum_cos"])
        st._hour_count = int(data["hour_count"])
        if "tod_hist" in data:
            st._tod_hist = [[float(x) for x in h] for h in data["tod_hist"]]
        if "tod_last_ts" in data:
            st._tod_last_ts = [float(x) if x is not None else None for x in data["tod_last_ts"]]
        return st

    def _compute_hour_zscore(self, hour: int) -> float:
        if self._hour_count < 2:
            return 0.0
        mean_sin = self._cum_sin / self._hour_count
        mean_cos = self._cum_cos / self._hour_count
        mean_angle = math.atan2(mean_sin, mean_cos) % (2.0 * math.pi)
        mean_hour = mean_angle * (24.0 / (2.0 * math.pi))

        diff = abs(float(hour) - mean_hour)
        circ_diff = min(diff, 24.0 - diff)

        r_len = min(1.0, max(1e-6, math.hypot(mean_sin, mean_cos)))
        circ_std_rad = math.sqrt(-2.0 * math.log(r_len))
        circ_std_hours = max(circ_std_rad * (24.0 / (2.0 * math.pi)), 1.0)
        return min(6.0, max(0.0, circ_diff / circ_std_hours))

    def update_and_extract(
        self,
        row: dict[str, Any],
        *,
        timestamp: datetime | None = None,
        mutate: bool = True,
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Extract causal features for one event; when ``mutate=False`` internal state is left untouched."""
        plan = self.plan
        ts = (
            timestamp
            if timestamp is not None
            else parse_timestamp_value(row[self.profile.timestamp_col], self.profile.timestamp_format)
        )
        if ts.tzinfo is not None:
            ts = ts.astimezone(UTC).replace(tzinfo=None)
        hour = ts.hour
        weekday = ts.isoweekday()

        # Clean categorical values once
        cleaned_cats: dict[str, str] = {}
        for col in self.profile.categorical_feature_columns():
            cleaned_cats[col.name] = clean_categorical_value(row.get(col.name), col.null_sentinels)

        ts_ms = math.floor(ts.replace(tzinfo=UTC).timestamp() * 1000.0)
        ts_sec_ms = ts_ms / 1000.0
        is_in_order = self.prev_timestamp is None or ts >= self.prev_timestamp
        if self.prev_timestamp is None:
            time_delta_sec: float | None = None
            prev_ts_sec_ms: float | None = None
        else:
            prev_ts_ms = math.floor(self.prev_timestamp.replace(tzinfo=UTC).timestamp() * 1000.0)
            prev_ts_sec_ms = prev_ts_ms / 1000.0
            time_delta_sec = (ts_ms - prev_ts_ms) / 1000.0

        features: dict[str, float] = {}

        # --- 24h / 1h sliding window (strictly causal O(1) amortized: prev_ts < ts) ---
        if mutate and self._pending_ts is not None and ts > self._pending_ts:
            for p_ts, p_fail, p_vals in self._pending_events:
                self._window_24h.append((p_ts, p_fail, p_vals))
                self._failed_24h += p_fail
                for idx, v in enumerate(p_vals):
                    self._distinct_24h_counts[idx][v] += 1
                self._window_1h.append((p_ts, p_fail))
                self._failed_1h += p_fail
            self._pending_events.clear()
            self._pending_ts = None

        cutoff_24h = ts - timedelta(hours=24)
        cutoff_1h = ts - timedelta(hours=1)
        if mutate:
            while self._window_24h and self._window_24h[0][0] < cutoff_24h:
                _, old_fail, old_vals = self._window_24h.popleft()
                self._failed_24h -= old_fail
                for idx, v in enumerate(old_vals):
                    c = self._distinct_24h_counts[idx]
                    rem = c[v] - 1
                    if rem <= 0:
                        del c[v]
                    else:
                        c[v] = rem
            while self._window_1h and self._window_1h[0][0] < cutoff_1h:
                _, old_fail = self._window_1h.popleft()
                self._failed_1h -= old_fail

            event_count_1h = len(self._window_1h)
            event_count_24h = len(self._window_24h)
            failed_count_1h = self._failed_1h
            failed_count_24h = self._failed_24h
        else:
            pending_in_1h = [
                f for t_ev, f, _ in self._pending_events if cutoff_1h <= t_ev < ts
            ]
            pending_in_24h = [
                (t_ev, f, vals) for t_ev, f, vals in self._pending_events if cutoff_24h <= t_ev < ts
            ]
            w1 = [f for t_ev, f in self._window_1h if cutoff_1h <= t_ev < ts] + pending_in_1h
            w24_entries = [
                (t_ev, f, vals) for t_ev, f, vals in self._window_24h if cutoff_24h <= t_ev < ts
            ] + pending_in_24h
            w24 = [f for _, f, _ in w24_entries]
            event_count_1h = len(w1)
            event_count_24h = len(w24)
            failed_count_1h = sum(w1)
            failed_count_24h = sum(w24)

        # --- 1. Temporal pack ---
        hour_angle = 2.0 * math.pi * hour / 24.0
        weekday_angle = 2.0 * math.pi * weekday / 7.0
        if plan.has_temporal:
            frac_hour = float(hour) + float(ts.minute) / 60.0
            tod_group = 1 if weekday >= 6 else 0
            ts_sec_tod = ts_sec_ms
            hist_g = self._tod_hist[tod_group]
            if self._tod_last_ts[tod_group] is not None and DEFAULT_DECAY_HALF_LIFE_SEC > 0.0:
                decay_tod = math.exp(
                    -math.log(2.0) * max(0.0, ts_sec_tod - self._tod_last_ts[tod_group]) / DEFAULT_DECAY_HALF_LIFE_SEC
                )
                hist_g = [w * decay_tod for w in hist_g]

            features["hour_sin"] = math.sin(hour_angle)
            features["hour_cos"] = math.cos(hour_angle)
            features["weekday_sin"] = math.sin(weekday_angle)
            features["weekday_cos"] = math.cos(weekday_angle)
            features["is_weekend"] = 1.0 if weekday >= 6 else 0.0
            features["causal_hour_zscore"] = self._compute_hour_zscore(hour)
            features["causal_tod_surprisal"] = _tod_surprisal_from_hist(hist_g, frac_hour)
            if mutate and is_in_order:
                b_tod = int(frac_hour) % 24
                hist_g[b_tod] += 1.0
                self._tod_hist[tod_group] = hist_g
                self._tod_last_ts[tod_group] = ts_sec_tod
            features["log_time_delta"] = (
                math.log1p(max(0.0, time_delta_sec)) if time_delta_sec is not None else 0.0
            )
            features["log_event_count_1h"] = math.log1p(event_count_1h)
            features["log_event_count_24h"] = math.log1p(event_count_24h)
            features["event_count_1h"] = float(event_count_1h)
            features["event_count_24h"] = float(event_count_24h)

        # --- 2. Numeric & binary pack ---
        outcome_val = 1
        if plan.outcome_col is not None:
            outcome_val = normalize_binary_value(row.get(plan.outcome_col.name))

        if plan.has_numeric:
            for col in plan.binary_cols:
                key = plan.col_keys[col.name]
                features[key] = float(normalize_binary_value(row.get(col.name)))
            for col in plan.numeric_cols:
                key = plan.col_keys[col.name]
                raw = row.get(col.name)
                try:
                    val = 0.0 if raw is None else float(raw)
                    if not math.isfinite(val):
                        val = 0.0
                except (TypeError, ValueError):
                    val = 0.0
                transformed = math.log1p(max(0.0, val)) if col.log_scale else val
                base_name = f"log_{key}" if col.log_scale else key
                features[base_name] = transformed

                prev_val = self.prev_num_vals[col.name]
                features[f"delta_{key}"] = 0.0 if prev_val is None else (transformed - prev_val)

                w, mean, m2, eff_count = self._welford[col.name]
                if plan.has_temporal and prev_ts_sec_ms is not None and DEFAULT_DECAY_HALF_LIFE_SEC > 0.0:
                    dt_w = max(0.0, ts_sec_ms - prev_ts_sec_ms)
                    decay_w = math.exp(-math.log(2.0) * dt_w / DEFAULT_DECAY_HALF_LIFE_SEC)
                    w_decayed = w * decay_w
                    m2_decayed = m2 * decay_w
                else:
                    w_decayed = w
                    m2_decayed = m2

                if eff_count >= 2.0 and w_decayed > 0.0:
                    sigma_floor = max(1e-3, MINIMUM_COEFFICIENT_OF_VARIATION * abs(mean))
                    std = max(math.sqrt(max(0.0, m2_decayed / w_decayed)), sigma_floor)
                    z = min(6.0, max(0.0, abs(transformed - mean) / std))
                else:
                    z = 0.0
                features[f"causal_z_{key}"] = z

                # Update Welford state AFTER scoring current event (skip out-of-order events)
                if mutate and is_in_order:
                    eff_count += 1.0
                    w_new = w_decayed + 1.0
                    d1 = transformed - mean
                    mean += d1 / w_new
                    d2 = transformed - mean
                    m2_new = m2_decayed + d1 * d2
                    self._welford[col.name] = [w_new, mean, m2_new, eff_count]
                    self.prev_num_vals[col.name] = transformed

        # --- 3. Semantic packs ---
        denom = float(self.total_seen + 1)

        if plan.has_ip and plan.ip_col is not None:
            ip_val = cleaned_cats.get(plan.ip_col.name, "0.0.0.0")
            features["is_private_ip"] = is_private_ip_value(ip_val)
            subnet = extract_ip_subnet(ip_val)
            prev_sub_cnt = self._counts["ip_subnet_16"][subnet]
            features["is_new_ip_subnet_16"] = 1.0 if prev_sub_cnt == 0 else 0.0
            features["hist_freq_ip_subnet_16"] = float(prev_sub_cnt) / denom
            if mutate:
                self._inc_bounded(self._counts["ip_subnet_16"], subnet, prev_sub_cnt + 1)

        if plan.has_geo and plan.country_col is not None:
            cur_country = cleaned_cats.get(plan.country_col.name, "Unknown")
            prev_country = self.prev_cat_vals.get(plan.country_col.name)
            country_changed = 1.0 if (prev_country is not None and cur_country != prev_country) else 0.0
            features["fast_country_switch"] = (
                1.0
                if (
                    country_changed == 1.0
                    and time_delta_sec is not None
                    and 0.0 <= time_delta_sec < self.fast_switch_sec
                )
                else 0.0
            )

        if plan.has_outcome and plan.outcome_col is not None:
            if self.prev_outcome is None:
                prev_failed = 0.0
                if mutate:
                    self._recent_fails.append(0)
                    recent_list = list(self._recent_fails)
                else:
                    recent_list = (list(self._recent_fails) + [0])[-self.fail_window :]
            else:
                prev_failed = 1.0 if self.prev_outcome == 0 else 0.0
                flag = 1 if self.prev_outcome == 0 else 0
                if mutate:
                    self._recent_fails.append(flag)
                    recent_list = list(self._recent_fails)
                else:
                    recent_list = (list(self._recent_fails) + [flag])[-self.fail_window :]
            features["prev_failed"] = prev_failed
            features["recent_fail_rate"] = sum(recent_list) / len(recent_list)
            features["failed_count_1h"] = float(failed_count_1h)
            features["failed_count_24h"] = float(failed_count_24h)
            features["log_failed_count_1h"] = math.log1p(failed_count_1h)
            features["log_failed_count_24h"] = math.log1p(failed_count_24h)

        browser_family = "Unknown"
        os_family = "Unknown"
        if plan.has_ua:
            ua_raw = str(row.get(plan.ua_col.name, "") or "") if plan.ua_col is not None else ""
            browser_raw = (
                str(row.get(plan.browser_col.name, "") or "") if plan.browser_col is not None else None
            )
            os_raw = str(row.get(plan.os_col.name, "") or "") if plan.os_col is not None else None
            browser_family = extract_browser_family(browser_raw, ua_raw)
            os_family = extract_os_family(os_raw, ua_raw)

            features["is_legacy_or_auto_ua"] = (
                1.0
                if (
                    bool(LEGACY_OS_RE.search(os_raw or ""))
                    or bool(LEGACY_OS_RE.search(ua_raw))
                    or bool(AUTO_UA_RE.search(ua_raw))
                )
                else 0.0
            )
            for derived_key, derived_val in (("browser_family", browser_family), ("os_family", os_family)):
                prev_cnt = self._counts[derived_key][derived_val]
                features[f"is_new_{derived_key}"] = 1.0 if prev_cnt == 0 else 0.0
                features[f"hist_freq_{derived_key}"] = float(prev_cnt) / denom
                if mutate:
                    self._inc_bounded(self._counts[derived_key], derived_val, prev_cnt + 1)

        # --- 4. Categorical novelty, change, and distinct-24h ---
        if plan.has_cat_novelty:
            for col in plan.change_cols:
                key = plan.col_keys[col.name]
                cur = cleaned_cats[col.name]
                prev = self.prev_cat_vals[col.name]
                features[f"{key}_changed"] = 1.0 if (prev is not None and cur != prev) else 0.0

            for idx, col in enumerate(plan.distinct_24h_cols):
                key = plan.col_keys[col.name]
                if mutate:
                    cnt = len(self._distinct_24h_counts[idx])
                else:
                    cnt = len({vals[idx] for _, _, vals in w24_entries})
                features[f"distinct_{key}_24h"] = float(cnt)
                features[f"log_distinct_{key}_24h"] = math.log1p(cnt)

            ts_sec_stream = ts_sec_ms
            ln2 = math.log(2.0)
            for col in plan.novelty_cols:
                key = plan.col_keys[col.name]
                val = cleaned_cats[col.name]
                prev_cnt = self._counts[key][val]
                features[f"is_new_{key}"] = 1.0 if prev_cnt == 0 else 0.0
                features[f"hist_freq_{key}"] = float(prev_cnt) / denom

                w_map = self._dirichlet_counts[key]
                total_w, last_ts_w = self._dirichlet_totals[key]
                if last_ts_w is not None and DEFAULT_DECAY_HALF_LIFE_SEC > 0.0:
                    total_w = total_w * math.exp(-ln2 * max(0.0, ts_sec_stream - last_ts_w) / DEFAULT_DECAY_HALF_LIFE_SEC)
                if val in w_map:
                    w_k_prev, last_ts_k = w_map[val]
                    w_k = (
                        w_k_prev * math.exp(-ln2 * max(0.0, ts_sec_stream - last_ts_k) / DEFAULT_DECAY_HALF_LIFE_SEC)
                        if DEFAULT_DECAY_HALF_LIFE_SEC > 0.0
                        else w_k_prev
                    )
                else:
                    w_k = 0.0
                k_t = len(w_map)
                p_dir = (w_k + DIRICHLET_ALPHA0) / (total_w + DIRICHLET_ALPHA0 * (k_t + 1))
                features[f"cat_surprisal_{key}"] = min(DIRICHLET_SURPRISAL_CAP, -math.log(max(p_dir, 1e-12)))

                if mutate:
                    self._inc_bounded(self._counts[key], val, prev_cnt + 1)
                    if is_in_order:
                        w_map[val] = (w_k + 1.0, ts_sec_stream)
                        new_total_w = total_w + 1.0
                        if len(w_map) > self.max_tracked_categories:
                            oldest_key = min(w_map, key=lambda k: w_map[k][1])
                            old_w, old_ts = w_map.pop(oldest_key)
                            if DEFAULT_DECAY_HALF_LIFE_SEC > 0.0:
                                evicted_w = old_w * math.exp(
                                    -ln2 * max(0.0, ts_sec_stream - old_ts) / DEFAULT_DECAY_HALF_LIFE_SEC
                                )
                            else:
                                evicted_w = old_w
                            new_total_w = max(0.0, new_total_w - evicted_w)
                        self._dirichlet_totals[key] = (new_total_w, ts_sec_stream)

        # --- 5. Advance causal state ---
        if mutate:
            distinct_tuple = tuple(cleaned_cats[c.name] for c in plan.distinct_24h_cols)
            is_failed_flag = 1 if (plan.outcome_col is not None and outcome_val == 0) else 0
            if self._pending_ts is None or ts >= self._pending_ts:
                if self._pending_ts is None:
                    self._pending_ts = ts
                self._pending_events.append((ts, is_failed_flag, distinct_tuple))
            self._cum_sin += math.sin(hour_angle)
            self._cum_cos += math.cos(hour_angle)
            self._hour_count += 1
            self.total_seen += 1

            if self.prev_timestamp is None or ts >= self.prev_timestamp:
                self.prev_timestamp = ts
                for col_name in self.prev_cat_vals:
                    self.prev_cat_vals[col_name] = cleaned_cats.get(col_name, "Unknown")
                if plan.outcome_col is not None:
                    self.prev_outcome = outcome_val

        cat_values: dict[str, str] = {col.name: cleaned_cats[col.name] for col in plan.embed_cols}
        if plan.has_ua:
            cat_values["browser_family"] = browser_family
            cat_values["os_family"] = os_family

        return features, cat_values


class FeatureEngine:
    """Profile-driven causal feature engine supporting both Polars batch and O(1) streaming."""

    def __init__(
        self,
        profile: DatasetProfile,
        *,
        fail_window: int = 5,
        fast_switch_sec: int = 7200,
    ) -> None:
        self.profile = profile
        self.fail_window = max(1, int(fail_window))
        self.fast_switch_sec = int(fast_switch_sec)
        self.plan = build_feature_plan(profile)

    @property
    def num_cols(self) -> list[str]:
        return list(self.plan.num_cols)

    @property
    def cat_cols(self) -> list[str]:
        return list(self.plan.cat_cols)

    def create_stream_state(self) -> CausalStreamState:
        return CausalStreamState(
            self.profile,
            self.plan,
            fail_window=self.fail_window,
            fast_switch_sec=self.fast_switch_sec,
        )

    def transform_batch(self, raw_df: pl.DataFrame) -> pl.DataFrame:
        """Apply strictly causal (t' < t) feature engineering to a single-entity Polars DataFrame."""
        import polars as pl  # lazy: research extra

        plan = self.plan
        ts_col = self.profile.timestamp_col

        df = parse_timestamp_column(raw_df, self.profile)
        n = df.height
        if n == 0:
            raise ValueError("Cannot engineer features on an empty DataFrame.")

        # Normalize label column (kept strictly for split/evaluation, never in num_cols/cat_cols)
        if self.profile.label_col and self.profile.label_col in df.columns:
            df = df.with_columns(
                normalize_binary_series(df[self.profile.label_col]).alias(self.profile.label_col)
            )

        # Clean categorical columns
        clean_exprs: list[pl.Expr] = []
        for col in self.profile.categorical_feature_columns():
            if col.name not in df.columns:
                clean_exprs.append(pl.lit("Unknown").alias(col.name))
                continue
            vals = [clean_categorical_value(v, col.null_sentinels) for v in df[col.name].to_list()]
            clean_exprs.append(pl.Series(col.name, vals, dtype=pl.String))
        if clean_exprs:
            df = df.with_columns(clean_exprs)

        # Compute time delta in seconds (matching streaming millisecond floor)
        df = df.with_columns(
            (pl.col(ts_col).diff().dt.total_milliseconds() / 1000.0).alias("_time_delta_sec")
        )
        ts_sec = df[ts_col].dt.epoch("ms").to_numpy().astype(np.float64) / 1000.0

        # 1. Temporal pack
        if plan.has_temporal:
            df = df.with_columns([
                pl.col(ts_col).dt.hour().alias("_hour"),
                pl.col(ts_col).dt.weekday().alias("_weekday"),
                pl.lit(1, dtype=pl.Int32).alias("_one_tmp"),
            ])
            causal_hour_z = _compute_causal_hour_zscore(df["_hour"].to_numpy())
            frac_hours = df["_hour"].to_numpy().astype(np.float64) + df[ts_col].dt.minute().to_numpy().astype(np.float64) / 60.0
            is_weekends = (df["_weekday"].to_numpy() >= 6).astype(np.int64)
            causal_tod_surp = _compute_causal_tod_surprisal(frac_hours, is_weekends, ts_sec)
            df = df.with_columns([
                (2.0 * np.pi * pl.col("_hour") / 24.0).sin().alias("hour_sin"),
                (2.0 * np.pi * pl.col("_hour") / 24.0).cos().alias("hour_cos"),
                (2.0 * np.pi * pl.col("_weekday") / 7.0).sin().alias("weekday_sin"),
                (2.0 * np.pi * pl.col("_weekday") / 7.0).cos().alias("weekday_cos"),
                (pl.col("_weekday") >= 6).cast(pl.Float64).alias("is_weekend"),
                pl.Series("causal_hour_zscore", causal_hour_z, dtype=pl.Float64),
                pl.Series("causal_tod_surprisal", causal_tod_surp, dtype=pl.Float64),
                pl.col("_time_delta_sec").fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log_time_delta"),
                pl.col("_one_tmp")
                .sum()
                .rolling(index_column=ts_col, period="1h", closed="left")
                .fill_null(0)
                .cast(pl.Int32)
                .alias("event_count_1h"),
                pl.col("_one_tmp")
                .sum()
                .rolling(index_column=ts_col, period="24h", closed="left")
                .fill_null(0)
                .cast(pl.Int32)
                .alias("event_count_24h"),
            ]).with_columns([
                pl.col("event_count_1h").cast(pl.Float64).log1p().alias("log_event_count_1h"),
                pl.col("event_count_24h").cast(pl.Float64).log1p().alias("log_event_count_24h"),
            ]).drop(["_hour", "_weekday", "_one_tmp"])

        # 2. Numeric & binary pack
        if plan.has_numeric:
            num_exprs: list[pl.Series] = []
            for col in plan.binary_cols:
                key = plan.col_keys[col.name]
                if col.name in df.columns:
                    s = normalize_binary_series(df[col.name]).cast(pl.Float64)
                else:
                    s = pl.Series(key, np.zeros(n, dtype=np.float64), dtype=pl.Float64)
                num_exprs.append(s.alias(key))
            for col in plan.numeric_cols:
                key = plan.col_keys[col.name]
                if col.name in df.columns:
                    raw_arr = (
                        df[col.name]
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0)
                        .fill_nan(0.0)
                        .to_numpy()
                        .astype(np.float64, copy=True)
                    )
                    raw_arr[~np.isfinite(raw_arr)] = 0.0
                else:
                    raw_arr = np.zeros(n, dtype=np.float64)
                vals = np.log1p(np.maximum(0.0, raw_arr)) if col.log_scale else raw_arr
                base_name = f"log_{key}" if col.log_scale else key
                deltas = np.zeros(n, dtype=np.float64)
                if n > 1:
                    deltas[1:] = vals[1:] - vals[:-1]
                zscores = _compute_causal_welford_zscore(
                    vals,
                    timestamps=ts_sec if self.plan.has_temporal else None,
                )
                num_exprs.append(pl.Series(base_name, vals, dtype=pl.Float64))
                num_exprs.append(pl.Series(f"delta_{key}", deltas, dtype=pl.Float64))
                num_exprs.append(pl.Series(f"causal_z_{key}", zscores, dtype=pl.Float64))
            if num_exprs:
                df = df.with_columns(num_exprs)

        # 3. Semantic packs
        if plan.has_ip and plan.ip_col is not None:
            ip_list = df[plan.ip_col.name].to_list()
            priv = [is_private_ip_value(v) for v in ip_list]
            subnets = [extract_ip_subnet(v) for v in ip_list]
            df = df.with_columns([
                pl.Series("is_private_ip", priv, dtype=pl.Float64),
                pl.Series("_ip_subnet_16", subnets, dtype=pl.String),
            ]).with_columns([
                (pl.col("_ip_subnet_16").cum_count().over("_ip_subnet_16") == 1)
                .cast(pl.Float64)
                .alias("is_new_ip_subnet_16"),
                ((pl.col("_ip_subnet_16").cum_count().over("_ip_subnet_16") - 1) / (pl.int_range(0, pl.len()) + 1))
                .cast(pl.Float64)
                .alias("hist_freq_ip_subnet_16"),
            ]).drop("_ip_subnet_16")

        if plan.has_geo and plan.country_col is not None:
            cc = plan.country_col.name
            cty_changed = (pl.col(cc) != pl.col(cc).shift(1)).fill_null(False)
            fast_sw = (
                cty_changed
                & pl.col("_time_delta_sec").is_not_null()
                & (pl.col("_time_delta_sec") >= 0.0)
                & (pl.col("_time_delta_sec") < self.fast_switch_sec)
            ).cast(pl.Float64)
            df = df.with_columns(fast_sw.alias("fast_country_switch"))

        if plan.has_outcome and plan.outcome_col is not None:
            oc = plan.outcome_col.name
            out_s = (
                normalize_binary_series(df[oc])
                if oc in df.columns
                else pl.Series(oc, np.ones(n, dtype=np.int8), dtype=pl.Int8)
            )
            df = df.with_columns([
                out_s.alias("_outcome_bin"),
                (1 - out_s).cast(pl.Int32).alias("_is_failed_tmp"),
            ]).with_columns([
                (pl.col("_outcome_bin").shift(1) == 0).fill_null(False).cast(pl.Float64).alias("prev_failed"),
                (1 - pl.col("_outcome_bin").shift(1).fill_null(1))
                .cast(pl.Float64)
                .rolling_mean(window_size=self.fail_window, min_samples=1)
                .alias("recent_fail_rate"),
                pl.col("_is_failed_tmp")
                .sum()
                .rolling(index_column=ts_col, period="1h", closed="left")
                .fill_null(0)
                .cast(pl.Int32)
                .alias("failed_count_1h"),
                pl.col("_is_failed_tmp")
                .sum()
                .rolling(index_column=ts_col, period="24h", closed="left")
                .fill_null(0)
                .cast(pl.Int32)
                .alias("failed_count_24h"),
            ]).with_columns([
                pl.col("failed_count_1h").cast(pl.Float64).log1p().alias("log_failed_count_1h"),
                pl.col("failed_count_24h").cast(pl.Float64).log1p().alias("log_failed_count_24h"),
            ]).drop(["_outcome_bin", "_is_failed_tmp"])

        if plan.has_ua:
            ua_list = (
                [str(v or "") for v in df[plan.ua_col.name].to_list()]
                if plan.ua_col is not None and plan.ua_col.name in df.columns
                else [""] * n
            )
            br_list = (
                [str(v or "") for v in df[plan.browser_col.name].to_list()]
                if plan.browser_col is not None and plan.browser_col.name in df.columns
                else [None] * n
            )
            os_list = (
                [str(v or "") for v in df[plan.os_col.name].to_list()]
                if plan.os_col is not None and plan.os_col.name in df.columns
                else [None] * n
            )
            browsers = [extract_browser_family(b, u) for b, u in zip(br_list, ua_list)]
            oses = [extract_os_family(o, u) for o, u in zip(os_list, ua_list)]
            legacy_flags = [
                1.0
                if (
                    bool(LEGACY_OS_RE.search(o or ""))
                    or bool(LEGACY_OS_RE.search(u))
                    or bool(AUTO_UA_RE.search(u))
                )
                else 0.0
                for o, u in zip(os_list, ua_list)
            ]
            df = df.with_columns([
                pl.Series("browser_family", browsers, dtype=pl.String),
                pl.Series("os_family", oses, dtype=pl.String),
                pl.Series("is_legacy_or_auto_ua", legacy_flags, dtype=pl.Float64),
            ]).with_columns([
                (pl.col("browser_family").cum_count().over("browser_family") == 1)
                .cast(pl.Float64)
                .alias("is_new_browser_family"),
                ((pl.col("browser_family").cum_count().over("browser_family") - 1) / (pl.int_range(0, pl.len()) + 1))
                .cast(pl.Float64)
                .alias("hist_freq_browser_family"),
                (pl.col("os_family").cum_count().over("os_family") == 1)
                .cast(pl.Float64)
                .alias("is_new_os_family"),
                ((pl.col("os_family").cum_count().over("os_family") - 1) / (pl.int_range(0, pl.len()) + 1))
                .cast(pl.Float64)
                .alias("hist_freq_os_family"),
            ])

        # 4. Categorical change, distinct-24h, and novelty
        if plan.has_cat_novelty:
            cat_exprs: list[pl.Expr] = []
            for col in plan.change_cols:
                key = plan.col_keys[col.name]
                cat_exprs.append(
                    (pl.col(col.name) != pl.col(col.name).shift(1))
                    .fill_null(False)
                    .cast(pl.Float64)
                    .alias(f"{key}_changed")
                )
            for col in plan.distinct_24h_cols:
                key = plan.col_keys[col.name]
                cat_exprs.append(
                    pl.col(col.name)
                    .n_unique()
                    .rolling(index_column=ts_col, period="24h", closed="left")
                    .fill_null(0)
                    .cast(pl.Int32)
                    .alias(f"distinct_{key}_24h")
                )
            for col in plan.novelty_cols:
                key = plan.col_keys[col.name]
                cat_exprs.append(
                    (pl.col(col.name).cum_count().over(col.name) == 1)
                    .cast(pl.Float64)
                    .alias(f"is_new_{key}")
                )
                cat_exprs.append(
                    ((pl.col(col.name).cum_count().over(col.name) - 1) / (pl.int_range(0, pl.len()) + 1))
                    .cast(pl.Float64)
                    .alias(f"hist_freq_{key}")
                )
                surprisal_arr = _compute_causal_dirichlet_surprisal(
                    df[col.name].to_list(),
                    ts_sec,
                )
                cat_exprs.append(pl.Series(f"cat_surprisal_{key}", surprisal_arr, dtype=pl.Float64))
            if cat_exprs:
                df = df.with_columns(cat_exprs)

            log_distinct_exprs = [
                pl.col(f"distinct_{plan.col_keys[col.name]}_24h")
                .cast(pl.Float64)
                .log1p()
                .alias(f"log_distinct_{plan.col_keys[col.name]}_24h")
                for col in plan.distinct_24h_cols
            ]
            if log_distinct_exprs:
                df = df.with_columns(log_distinct_exprs)

        return df
