"""Shared timestamp, binary/outcome, IP, and text parsing utilities for batch-stream feature parity."""

from __future__ import annotations

import ipaddress
import math
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import polars as pl

from core.schema import DatasetProfile

LEGACY_OS_REGEX = r"(?i)(windows\s*(xp|vista|7|nt\s*5\.|nt\s*6\.[01])|android\s*[1-5]\.|ios\s*[1-9]\.)"
AUTO_UA_REGEX = (
    r"(?i)(curl/|python-requests|python-urllib|wget|headless|phantomjs|"
    r"selenium|playwright|puppeteer|scrapy|go-http-client|httpie|libwww-perl)"
)
NON_DIGIT_PREFIX_REGEX = r"^([^\d]+)"

LEGACY_OS_RE = re.compile(LEGACY_OS_REGEX)
AUTO_UA_RE = re.compile(AUTO_UA_REGEX)
NON_DIGIT_PREFIX_RE = re.compile(NON_DIGIT_PREFIX_REGEX)
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")

_UA_BROWSER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("edge", re.compile(r"(?i)\b(?:edg|edge)\b")),
    ("opera", re.compile(r"(?i)\b(?:opr|opera)\b")),
    ("curl", re.compile(r"(?i)\bcurl\b")),
    ("python-requests", re.compile(r"(?i)\bpython-requests\b")),
    ("wget", re.compile(r"(?i)\bwget\b")),
    ("okhttp", re.compile(r"(?i)\bokhttp\b")),
    ("go-http-client", re.compile(r"(?i)\bgo-http-client\b")),
    ("firefox", re.compile(r"(?i)\bfirefox\b")),
    ("chromium", re.compile(r"(?i)\bchromium\b")),
    ("chrome", re.compile(r"(?i)\bchrome\b")),
    ("safari", re.compile(r"(?i)\bsafari\b")),
)
_UA_OS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("android", re.compile(r"(?i)\bandroid\b")),
    ("ios", re.compile(r"(?i)\b(?:iphone|ipad|ios)\b")),
    ("windows", re.compile(r"(?i)\bwindows\b")),
    ("macos", re.compile(r"(?i)(?:mac\s*os|macintosh)")),
    ("ubuntu", re.compile(r"(?i)\bubuntu\b")),
    ("debian", re.compile(r"(?i)\bdebian\b")),
    ("linux", re.compile(r"(?i)\blinux\b")),
)

_FALSY_STRINGS: frozenset[str] = frozenset(
    {"0", "0.0", "false", "f", "no", "n", "fail", "failed", "failure", "deny", "denied", "blocked", "error", "reject", "rejected", ""}
)
_TRUTHY_STRINGS: frozenset[str] = frozenset(
    {"1", "1.0", "true", "t", "yes", "y", "ok", "pass", "passed", "success", "succeeded", "allow", "allowed", "accept", "accepted"}
)


def _epoch_to_naive_utc(v: float) -> datetime:
    """Convert epoch seconds, ms, us, or ns float to naive UTC datetime."""
    if not math.isfinite(v):
        raise ValueError(f"Non-finite epoch timestamp: {v!r}")
    av = abs(v)
    if av >= 1e17:
        v /= 1e9
    elif av >= 1e14:
        v /= 1e6
    elif av >= 1e11:
        v /= 1e3
    return datetime.fromtimestamp(v, tz=UTC).replace(tzinfo=None)


def parse_timestamp_value(value: Any, fmt: str | None = None) -> datetime:
    """Parse datetime, ISO-8601 string, custom strptime format, or epoch s/ms/us/ns to naive UTC datetime."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean is not a valid timestamp: {value!r}")
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(UTC).replace(tzinfo=None)
        return value
    if isinstance(value, (int, float)):
        return _epoch_to_naive_utc(float(value))

    text = str(value).strip()
    if fmt:
        py_fmt = fmt.replace("%.f", ".%f")
        try:
            dt = datetime.strptime(text, py_fmt)
            return dt.astimezone(UTC).replace(tzinfo=None) if dt.tzinfo else dt
        except ValueError:
            pass

    iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_text)
        if dt.tzinfo is not None:
            dt = dt.astimezone(UTC).replace(tzinfo=None)
        return dt
    except ValueError:
        pass

    for fallback in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fallback)
        except ValueError:
            continue

    try:
        return _epoch_to_naive_utc(float(text))
    except ValueError:
        pass

    raise ValueError(f"Unsupported timestamp format: {value!r}")


def parse_timestamp_column(df: pl.DataFrame, profile: DatasetProfile) -> pl.DataFrame:
    """Ensure profile.timestamp_col is naive UTC pl.Datetime('us') and sort chronologically."""
    import polars as pl  # lazy: research extra

    ts_col = profile.timestamp_col
    if ts_col not in df.columns:
        raise ValueError(f"Timestamp column {ts_col!r} not found in DataFrame columns: {df.columns}")

    dtype = df.schema[ts_col]
    if isinstance(dtype, pl.Datetime):
        expr = pl.col(ts_col)
        if dtype.time_zone is not None:
            expr = expr.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        df = df.with_columns(expr.cast(pl.Datetime("us")).alias(ts_col))
    elif dtype == pl.Date:
        df = df.with_columns(pl.col(ts_col).cast(pl.Datetime("us")).alias(ts_col))
    elif dtype in (pl.String, pl.Utf8):
        parsed: pl.Series | None = None
        candidate_formats = (profile.timestamp_format, None) if profile.timestamp_format else (None,)
        for fmt in candidate_formats:
            try:
                parsed = df.select(pl.col(ts_col).str.to_datetime(fmt, strict=True)).to_series()
                if isinstance(parsed.dtype, pl.Datetime) and parsed.dtype.time_zone is not None:
                    parsed = parsed.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
                parsed = parsed.cast(pl.Datetime("us"))
                break
            except Exception:  # noqa: BLE001
                parsed = None
        if parsed is None:
            values = [parse_timestamp_value(v, profile.timestamp_format) for v in df[ts_col].to_list()]
            parsed = pl.Series(ts_col, values, dtype=pl.Datetime("us"))
        df = df.with_columns(parsed.alias(ts_col))
    else:
        values = [parse_timestamp_value(v, profile.timestamp_format) for v in df[ts_col].to_list()]
        df = df.with_columns(pl.Series(ts_col, values, dtype=pl.Datetime("us")))

    return df.sort(ts_col, maintain_order=True)


def normalize_binary_value(value: Any) -> int:
    """Convert bool, numeric, or outcome/label string to strict 0/1 integer."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        if value != value:  # NaN  # noqa: PLR0124
            return 0
        return 1 if float(value) != 0.0 else 0
    text = str(value).strip().lower()
    if text in _FALSY_STRINGS:
        return 0
    if text in _TRUTHY_STRINGS:
        return 1
    try:
        return 1 if float(text) != 0.0 else 0
    except ValueError:
        return 0


def normalize_binary_series(series: pl.Series) -> pl.Series:
    """Polars series equivalent of normalize_binary_value() returning Int8 in {0, 1}."""
    import polars as pl  # lazy: research extra

    dtype = series.dtype
    if dtype == pl.Boolean:
        return series.fill_null(False).cast(pl.Int8)
    if dtype in (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
    ):
        return (series.fill_null(0).fill_nan(0) != 0).cast(pl.Int8)
    return pl.Series(series.name, [normalize_binary_value(v) for v in series.to_list()], dtype=pl.Int8)


def clean_categorical_value(value: Any, sentinels: tuple[str, ...] = ()) -> str:
    """Normalize nulls and configured sentinel values into 'Unknown'."""
    if value is None:
        return "Unknown"
    text = str(value).strip()
    if text == "" or text in sentinels or text.lower() in ("none", "nan"):
        return "Unknown"
    return text


def extract_prefix(text: str, pattern: re.Pattern[str], default: str, *, strip: bool = True) -> str:
    match = pattern.search(text or "")
    if not match:
        return default
    val = match.group(1)
    return val.strip() if strip else val


def extract_ip_subnet(ip_str: str | None) -> str:
    """Extract /16 prefix for IPv4 (e.g. '192.168') or /32 ISP prefix for IPv6."""
    if not ip_str:
        return "0.0"
    text = str(ip_str).strip()
    if not text:
        return "0.0"
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return "0.0"
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if isinstance(addr, ipaddress.IPv4Address):
        return f"{addr.packed[0]}.{addr.packed[1]}"
    return str(ipaddress.IPv6Network(f"{addr}/32", strict=False))


def extract_browser_family(browser_val: str | None, ua_val: str | None) -> str:
    if browser_val is not None:
        cleaned = clean_categorical_value(browser_val)
        if cleaned != "Unknown":
            return extract_prefix(cleaned, NON_DIGIT_PREFIX_RE, "Unknown", strip=True)
    if ua_val:
        for family, pattern in _UA_BROWSER_PATTERNS:
            if pattern.search(ua_val):
                return family
    return "Unknown"


def extract_os_family(os_val: str | None, ua_val: str | None) -> str:
    if os_val is not None:
        cleaned = clean_categorical_value(os_val)
        if cleaned != "Unknown":
            return extract_prefix(cleaned, NON_DIGIT_PREFIX_RE, "Unknown", strip=True)
    if ua_val:
        for family, pattern in _UA_OS_PATTERNS:
            if pattern.search(ua_val):
                return family
    return "Unknown"


def is_private_ip_value(ip: str) -> float:
    """Return 1.0 for RFC1918, CGNAT, loopback, link-local, or private IPv6/IPv4-mapped addresses."""
    if not isinstance(ip, str):
        return 0.0
    text = ip.strip()
    if not text:
        return 0.0
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return 0.0
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    is_priv = (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_unspecified
        or (isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NET)
    )
    return 1.0 if is_priv else 0.0
