"""Shared zero-dependency feature constants (no Polars/NumPy imports)."""

from __future__ import annotations

_LEGACY_OS_REGEX = r"(?i)(windows\s*(xp|vista|7|nt\s*5\.|nt\s*6\.[01])|android\s*[1-5]\.|ios\s*[1-9]\.)"
_AUTO_UA_REGEX = (
    r"(?i)(curl/|python-requests|python-urllib|wget|headless|phantomjs|"
    r"selenium|playwright|puppeteer|scrapy|go-http-client|httpie|libwww-perl)"
)

BASE_NUM_COLS: tuple[str, ...] = (
    "is_private_ip",
    "Login Successful",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "is_weekend",
    "causal_hour_zscore",
    "log_time_delta",
    "country_changed",
    "asn_changed",
    "device_changed",
    "prev_login_failed",
    "fast_country_switch",
    "recent_fail_rate_5",
    "is_legacy_or_auto_ua",
    "log_login_count_1h",
    "log_login_count_24h",
    "log_failed_count_1h",
    "log_failed_count_24h",
    "log_distinct_ip_24h",
    "log_distinct_country_24h",
)
CAT_COLS: tuple[str, ...] = ("Country", "ASN", "Device Type", "browser_family", "os_family")

# Entity columns tracked for causal novelty features (order mirrors core.preprocess.build_features).
NOVELTY_COLS: tuple[str, ...] = (
    "IP Address",
    "ip_subnet_16",
    "ASN",
    "Country",
    "City",
    "User Agent String",
    "browser_family",
    "os_family",
    "Device Type",
)

# Full ordered numeric model inputs; identical to core.preprocess.get_feature_columns(build_features(df))[0].
SIEM_NUM_COLS: tuple[str, ...] = BASE_NUM_COLS + tuple(
    feat
    for col in NOVELTY_COLS
    for feat in (f"is_new_{col.lower().replace(' ', '_')}", f"hist_freq_{col.lower().replace(' ', '_')}")
)
