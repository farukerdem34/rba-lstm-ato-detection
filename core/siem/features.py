"""Stateful O(1) incremental causal feature extractor with batch-parity against core/preprocess.py."""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from datetime import datetime, timedelta

from core.constants import _AUTO_UA_REGEX, _LEGACY_OS_REGEX
from core.siem.schema import LoginEvent

_LEGACY_OS_RE = re.compile(_LEGACY_OS_REGEX)
_AUTO_UA_RE = re.compile(_AUTO_UA_REGEX)
_NON_DIGIT_PREFIX_RE = re.compile(r"^([^\d]+)")
_IP_SUBNET_16_RE = re.compile(r"^(\d+\.\d+)")

_NOVELTY_KEYS: tuple[tuple[str, str], ...] = (
    ("IP Address", "ip_address"),
    ("ip_subnet_16", "ip_subnet_16"),
    ("ASN", "asn"),
    ("Country", "country"),
    ("City", "city"),
    ("User Agent String", "user_agent_string"),
    ("browser_family", "browser_family"),
    ("os_family", "os_family"),
    ("Device Type", "device_type"),
)


def _extract_prefix(text: str, pattern: re.Pattern[str], default: str, *, strip: bool = True) -> str:
    match = pattern.search(text or "")
    if not match:
        return default
    val = match.group(1)
    return val.strip() if strip else val


class StreamFeatureState:
    """Strictly causal (t' < t) incremental feature state for a single user's login stream.

    Designed to produce numerically identical features to ``core.preprocess.build_features()``
    while operating incrementally per incoming ``LoginEvent``.
    """

    def __init__(self, *, fail_window: int = 5, fast_switch_sec: int = 7200) -> None:
        self.fail_window = max(1, int(fail_window))
        self.fast_switch_sec = int(fast_switch_sec)
        self.reset()

    def reset(self) -> None:
        self.total_seen: int = 0
        self.prev_timestamp: datetime | None = None
        self.prev_country: str | None = None
        self.prev_asn: str | None = None
        self.prev_device: str | None = None
        self.prev_login_successful: bool | None = None

        self._counts: dict[str, Counter[str]] = {col: Counter() for col, _ in _NOVELTY_KEYS}
        self._recent_fails: deque[int] = deque(maxlen=self.fail_window)
        self._window_24h: deque[tuple[datetime, int, str, str]] = deque()

        self._cum_sin: float = 0.0
        self._cum_cos: float = 0.0
        self._hour_count: int = 0

    def to_state_dict(self) -> dict:
        """Return a JSON-serialisable snapshot of the full causal state (no pickle)."""
        return {
            "fail_window": self.fail_window,
            "fast_switch_sec": self.fast_switch_sec,
            "total_seen": self.total_seen,
            "prev_timestamp": self.prev_timestamp.isoformat() if self.prev_timestamp else None,
            "prev_country": self.prev_country,
            "prev_asn": self.prev_asn,
            "prev_device": self.prev_device,
            "prev_login_successful": self.prev_login_successful,
            "counts": {col: dict(c) for col, c in self._counts.items()},
            "recent_fails": list(self._recent_fails),
            "window_24h": [[ts.isoformat(), f, ip, c] for ts, f, ip, c in self._window_24h],
            "cum_sin": self._cum_sin,
            "cum_cos": self._cum_cos,
            "hour_count": self._hour_count,
        }

    @classmethod
    def from_state_dict(cls, data: dict) -> "StreamFeatureState":
        """Rebuild a StreamFeatureState from :meth:`to_state_dict` output."""
        st = cls(fail_window=int(data["fail_window"]), fast_switch_sec=int(data["fast_switch_sec"]))
        st.total_seen = int(data["total_seen"])
        ts = data["prev_timestamp"]
        st.prev_timestamp = datetime.fromisoformat(ts) if ts else None
        st.prev_country = data["prev_country"]
        st.prev_asn = data["prev_asn"]
        st.prev_device = data["prev_device"]
        st.prev_login_successful = data["prev_login_successful"]
        for col, c in data["counts"].items():
            st._counts[col] = Counter(c)
        st._recent_fails.extend(int(x) for x in data["recent_fails"])
        st._window_24h.extend((datetime.fromisoformat(t), int(f), ip, c) for t, f, ip, c in data["window_24h"])
        st._cum_sin = float(data["cum_sin"])
        st._cum_cos = float(data["cum_cos"])
        st._hour_count = int(data["hour_count"])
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

    def update_and_extract(self, event: LoginEvent) -> tuple[dict[str, float], dict[str, str]]:
        """Update internal causal state with ``event`` and return (numeric_features, cat_values)."""
        ts = event.timestamp
        hour = ts.hour
        weekday = ts.isoweekday()  # Polars dt.weekday() uses ISO 1=Mon .. 7=Sun

        is_private_ip = 1.0 if event.ip_address.startswith("10.") else 0.0
        login_ok = 1.0 if event.login_successful else 0.0

        if self.prev_timestamp is None:
            time_delta_sec: float | None = None
            country_changed = 0.0
            asn_changed = 0.0
            device_changed = 0.0
            prev_login_failed = 0.0
            self._recent_fails.append(0)
        else:
            delta_ms = int((ts - self.prev_timestamp) // timedelta(milliseconds=1))
            time_delta_sec = delta_ms / 1000.0
            country_changed = 1.0 if event.country != self.prev_country else 0.0
            asn_changed = 1.0 if event.asn != self.prev_asn else 0.0
            device_changed = 1.0 if event.device_type != self.prev_device else 0.0
            prev_login_failed = 1.0 if (self.prev_login_successful is False) else 0.0
            self._recent_fails.append(1 if (self.prev_login_successful is False) else 0)

        log_time_delta = math.log1p(max(0.0, time_delta_sec)) if time_delta_sec is not None else 0.0
        fast_country_switch = (
            1.0
            if (
                country_changed == 1.0
                and time_delta_sec is not None
                and 0.0 <= time_delta_sec < self.fast_switch_sec
            )
            else 0.0
        )
        recent_fail_rate = sum(self._recent_fails) / len(self._recent_fails)

        browser_family = _extract_prefix(event.browser, _NON_DIGIT_PREFIX_RE, "Unknown", strip=True)
        os_family = _extract_prefix(event.os_name, _NON_DIGIT_PREFIX_RE, "Unknown", strip=True)
        ip_subnet_16 = _extract_prefix(event.ip_address, _IP_SUBNET_16_RE, "0.0", strip=False)

        hour_angle = 2.0 * math.pi * hour / 24.0
        weekday_angle = 2.0 * math.pi * weekday / 7.0
        causal_hour_zscore = self._compute_hour_zscore(hour)

        is_weekend = 1.0 if weekday >= 6 else 0.0
        is_legacy_or_auto_ua = (
            1.0
            if (bool(_LEGACY_OS_RE.search(event.os_name or "")) or bool(_AUTO_UA_RE.search(event.user_agent or "")))
            else 0.0
        )

        # Strictly causal (t' < t) 1h / 24h velocity features (matching Polars closed="left")
        cutoff_24h = ts - timedelta(hours=24)
        cutoff_1h = ts - timedelta(hours=1)
        while self._window_24h and self._window_24h[0][0] < cutoff_24h:
            self._window_24h.popleft()

        login_count_1h = 0
        login_count_24h = 0
        failed_count_1h = 0
        failed_count_24h = 0
        ips_24h: set[str] = set()
        countries_24h: set[str] = set()

        for prev_ts, is_failed, prev_ip, prev_cty in self._window_24h:
            if prev_ts < ts:
                login_count_24h += 1
                failed_count_24h += is_failed
                ips_24h.add(prev_ip)
                countries_24h.add(prev_cty)
                if prev_ts >= cutoff_1h:
                    login_count_1h += 1
                    failed_count_1h += is_failed

        features: dict[str, float] = {
            "is_private_ip": is_private_ip,
            "Login Successful": login_ok,
            "hour_sin": math.sin(hour_angle),
            "hour_cos": math.cos(hour_angle),
            "weekday_sin": math.sin(weekday_angle),
            "weekday_cos": math.cos(weekday_angle),
            "is_weekend": is_weekend,
            "causal_hour_zscore": causal_hour_zscore,
            "log_time_delta": log_time_delta,
            "country_changed": country_changed,
            "asn_changed": asn_changed,
            "device_changed": device_changed,
            "prev_login_failed": prev_login_failed,
            "fast_country_switch": fast_country_switch,
            "recent_fail_rate_5": recent_fail_rate,
            "is_legacy_or_auto_ua": is_legacy_or_auto_ua,
            "login_count_1h": float(login_count_1h),
            "login_count_24h": float(login_count_24h),
            "failed_count_1h": float(failed_count_1h),
            "failed_count_24h": float(failed_count_24h),
            "distinct_ip_24h": float(len(ips_24h)),
            "distinct_country_24h": float(len(countries_24h)),
            "log_login_count_1h": math.log1p(login_count_1h),
            "log_login_count_24h": math.log1p(login_count_24h),
            "log_failed_count_1h": math.log1p(failed_count_1h),
            "log_failed_count_24h": math.log1p(failed_count_24h),
            "log_distinct_ip_24h": math.log1p(len(ips_24h)),
            "log_distinct_country_24h": math.log1p(len(countries_24h)),
        }

        entity_values: dict[str, str] = {
            "IP Address": event.ip_address,
            "ip_subnet_16": ip_subnet_16,
            "ASN": event.asn,
            "Country": event.country,
            "City": event.city,
            "User Agent String": event.user_agent,
            "browser_family": browser_family,
            "os_family": os_family,
            "Device Type": event.device_type,
        }

        denom = float(self.total_seen + 1)
        for col_name, clean_name in _NOVELTY_KEYS:
            val = entity_values[col_name]
            prev_count = self._counts[col_name][val]
            features[f"is_new_{clean_name}"] = 1.0 if prev_count == 0 else 0.0
            features[f"hist_freq_{clean_name}"] = float(prev_count) / denom
            self._counts[col_name][val] = prev_count + 1

        # Advance state for future events
        self._window_24h.append((ts, 0 if event.login_successful else 1, event.ip_address, event.country))
        self._cum_sin += math.sin(hour_angle)
        self._cum_cos += math.cos(hour_angle)
        self._hour_count += 1
        self.total_seen += 1
        if self.prev_timestamp is None or ts >= self.prev_timestamp:
            self.prev_timestamp = ts
            self.prev_country = event.country
            self.prev_asn = event.asn
            self.prev_device = event.device_type
            self.prev_login_successful = event.login_successful

        cat_values: dict[str, str] = {
            "Country": event.country,
            "ASN": event.asn,
            "Device Type": event.device_type,
            "browser_family": browser_family,
            "os_family": os_family,
        }
        return features, cat_values
