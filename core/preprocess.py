"""Leakage-free causal feature engineering, chronological splitting, and 3D windowing."""

from __future__ import annotations

import json
import os

import numpy as np
import polars as pl
import torch
from sklearn.preprocessing import StandardScaler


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


def get_feature_columns(df: pl.DataFrame) -> tuple[list[str], list[str]]:
    """Return the ordered (num_cols, cat_cols) model feature lists for an engineered DataFrame."""
    num_cols = list(BASE_NUM_COLS) + [
        c for c in df.columns if c.startswith("is_new_") or c.startswith("hist_freq_")
    ]
    return num_cols, list(CAT_COLS)


def _compute_causal_hour_zscore(hours: np.ndarray) -> np.ndarray:
    """Strictly causal (t' < t) circular hour deviation Z-score in [0, 6]."""
    n = len(hours)
    z = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return z

    angles = 2.0 * np.pi * hours.astype(np.float64) / 24.0
    sin_h = np.sin(angles)
    cos_h = np.cos(angles)

    # Prefix sums excluding the current row (t' < t)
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

    # Shortest circular distance in hours (0..12)
    diff = np.abs(hours[valid] - mean_hour)
    circ_diff = np.minimum(diff, 24.0 - diff)

    # Circular std in hours via mean resultant length R, floored at 1.0 hour
    r_len = np.clip(np.hypot(mean_sin[valid], mean_cos[valid]), 1e-6, 1.0)
    circ_std_rad = np.sqrt(-2.0 * np.log(r_len))
    circ_std_hours = np.maximum(circ_std_rad * (24.0 / (2.0 * np.pi)), 1.0)

    z[valid] = np.clip(circ_diff / circ_std_hours, 0.0, 6.0)
    return z


def ensure_datetime_timestamp(df: pl.DataFrame) -> pl.DataFrame:
    """Parse Login Timestamp to Datetime only when stored as String, then sort chronologically."""
    dtype = df.schema.get("Login Timestamp")
    if dtype == pl.String or dtype == pl.Utf8:
        df = df.with_columns(pl.col("Login Timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S%.f"))
    return df.sort("Login Timestamp")


def load_sorted_user_parquet(parquet_path: str) -> pl.DataFrame:
    """Read a single-user Parquet file and return it chronologically sorted by Datetime."""
    return ensure_datetime_timestamp(pl.read_parquet(parquet_path))


def build_features(df: pl.DataFrame, fail_window: int, fast_switch_sec: int) -> pl.DataFrame:
    df = (
        ensure_datetime_timestamp(df)
        .drop([c for c in ["index", "User ID", "Round-Trip Time [ms]"] if c in df.columns])
        .with_columns([
            pl.when(pl.col("Region") == "-").then(pl.lit("Unknown")).otherwise(pl.col("Region")).alias("Region"),
            pl.when(pl.col("City") == "-").then(pl.lit("Unknown")).otherwise(pl.col("City")).alias("City"),
        ])
    )

    df = df.with_columns([
        pl.col("Login Timestamp").dt.hour().alias("hour"),
        pl.col("Login Timestamp").dt.weekday().alias("weekday"),
        pl.col("IP Address").str.starts_with("10.").cast(pl.Int8).alias("is_private_ip"),
        pl.col("Login Successful").fill_null(0).cast(pl.Int8),
        pl.col("Is Account Takeover").fill_null(0).cast(pl.Int8),
    ])

    df = df.with_columns([
        (pl.col("Login Timestamp").diff().dt.total_milliseconds() / 1000.0).alias("time_since_last_login_sec"),
        (pl.col("Country") != pl.col("Country").shift(1)).fill_null(False).cast(pl.Int8).alias("country_changed"),
        (pl.col("ASN") != pl.col("ASN").shift(1)).fill_null(False).cast(pl.Int8).alias("asn_changed"),
        (pl.col("Device Type") != pl.col("Device Type").shift(1)).fill_null(False).cast(pl.Int8).alias("device_changed"),
        (pl.col("Login Successful").shift(1) == 0).fill_null(False).cast(pl.Int8).alias("prev_login_failed"),
    ])

    df = df.with_columns([
        (2 * np.pi * pl.col("hour") / 24.0).sin().alias("hour_sin"),
        (2 * np.pi * pl.col("hour") / 24.0).cos().alias("hour_cos"),
        (2 * np.pi * pl.col("weekday") / 7.0).sin().alias("weekday_sin"),
        (2 * np.pi * pl.col("weekday") / 7.0).cos().alias("weekday_cos"),
        pl.col("time_since_last_login_sec")
          .fill_null(0.0)
          .clip(lower_bound=0)
          .log1p()
          .alias("log_time_delta"),
        ((pl.col("country_changed") == 1) & (pl.col("time_since_last_login_sec") < fast_switch_sec))
          .cast(pl.Int8)
          .alias("fast_country_switch"),
    ])

    df = df.with_columns([
        pl.col("Browser Name and Version").str.extract(r"^([^\d]+)", 1).str.strip_chars().fill_null("Unknown").alias("browser_family"),
        pl.col("OS Name and Version").str.extract(r"^([^\d]+)", 1).str.strip_chars().fill_null("Unknown").alias("os_family"),
        pl.col("IP Address").str.extract(r"^(\d+\.\d+)", 1).fill_null("0.0").alias("ip_subnet_16"),
    ])

    novelty_cols = [
        "IP Address", "ip_subnet_16", "ASN", "Country", "City",
        "User Agent String", "browser_family", "os_family", "Device Type",
    ]
    exprs = []
    for col in novelty_cols:
        clean_name = col.lower().replace(" ", "_")
        exprs.append((pl.col(col).cum_count().over(col) == 1).cast(pl.Int8).alias(f"is_new_{clean_name}"))
        exprs.append(((pl.col(col).cum_count().over(col) - 1) / (pl.int_range(0, pl.len()) + 1)).alias(f"hist_freq_{clean_name}"))

    exprs.append(
        (1 - pl.col("Login Successful").shift(1).fill_null(1))
        .rolling_mean(window_size=fail_window, min_samples=1)
        .alias("recent_fail_rate_5")
    )

    # Security-posture & temporal flags (strictly row-local / causal)
    exprs.append((pl.col("weekday") >= 6).cast(pl.Int8).alias("is_weekend"))
    exprs.append(
        (
            pl.col("OS Name and Version").fill_null("").str.contains(_LEGACY_OS_REGEX)
            | pl.col("User Agent String").fill_null("").str.contains(_AUTO_UA_REGEX)
        )
        .cast(pl.Int8)
        .alias("is_legacy_or_auto_ua")
    )

    df = df.with_columns(exprs)

    # Strictly causal (t' < t) time-window velocity features via closed="left"
    df = df.with_columns(
        (1 - pl.col("Login Successful")).cast(pl.Int32).alias("_is_failed_tmp"),
        pl.lit(1, dtype=pl.Int32).alias("_one_tmp"),
    )
    df = df.with_columns([
        pl.col("_one_tmp")
        .sum()
        .rolling(index_column="Login Timestamp", period="1h", closed="left")
        .fill_null(0)
        .cast(pl.Int32)
        .alias("login_count_1h"),
        pl.col("_one_tmp")
        .sum()
        .rolling(index_column="Login Timestamp", period="24h", closed="left")
        .fill_null(0)
        .cast(pl.Int32)
        .alias("login_count_24h"),
        pl.col("_is_failed_tmp")
        .sum()
        .rolling(index_column="Login Timestamp", period="1h", closed="left")
        .fill_null(0)
        .cast(pl.Int32)
        .alias("failed_count_1h"),
        pl.col("_is_failed_tmp")
        .sum()
        .rolling(index_column="Login Timestamp", period="24h", closed="left")
        .fill_null(0)
        .cast(pl.Int32)
        .alias("failed_count_24h"),
        pl.col("IP Address")
        .n_unique()
        .rolling(index_column="Login Timestamp", period="24h", closed="left")
        .fill_null(0)
        .cast(pl.Int32)
        .alias("distinct_ip_24h"),
        pl.col("Country")
        .n_unique()
        .rolling(index_column="Login Timestamp", period="24h", closed="left")
        .fill_null(0)
        .cast(pl.Int32)
        .alias("distinct_country_24h"),
    ]).drop(["_is_failed_tmp", "_one_tmp"])

    causal_z = _compute_causal_hour_zscore(df["hour"].to_numpy())
    df = df.with_columns([
        pl.Series("causal_hour_zscore", causal_z, dtype=pl.Float64),
        pl.col("login_count_1h").cast(pl.Float64).log1p().alias("log_login_count_1h"),
        pl.col("login_count_24h").cast(pl.Float64).log1p().alias("log_login_count_24h"),
        pl.col("failed_count_1h").cast(pl.Float64).log1p().alias("log_failed_count_1h"),
        pl.col("failed_count_24h").cast(pl.Float64).log1p().alias("log_failed_count_24h"),
        pl.col("distinct_ip_24h").cast(pl.Float64).log1p().alias("log_distinct_ip_24h"),
        pl.col("distinct_country_24h").cast(pl.Float64).log1p().alias("log_distinct_country_24h"),
    ])
    return df


def create_windows(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    y: np.ndarray,
    seq_len: int,
    *,
    allow_pad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(X_num)
    if n < seq_len:
        if not allow_pad or n == 0:
            raise ValueError(f"Veri uzunluğu ({n}) pencere boyutundan ({seq_len}) küçük.")
        pad = seq_len - n
        X_num = np.concatenate([np.repeat(X_num[:1], pad, axis=0), X_num], axis=0)
        X_cat = np.concatenate([np.repeat(X_cat[:1], pad, axis=0), X_cat], axis=0)
        y = np.concatenate([np.repeat(y[:1], pad, axis=0), y], axis=0)
    X_num_win = (
        np.lib.stride_tricks.sliding_window_view(X_num, seq_len, axis=0)
        .swapaxes(1, 2)
        .astype(np.float32, copy=True)
    )
    X_cat_win = (
        np.lib.stride_tricks.sliding_window_view(X_cat, seq_len, axis=0)
        .swapaxes(1, 2)
        .astype(np.int64, copy=True)
    )
    y_win = y[seq_len - 1:]
    return torch.tensor(X_num_win), torch.tensor(X_cat_win), torch.tensor(y_win, dtype=torch.float32)


def compute_split_indices(
    df: pl.DataFrame,
    seq_len: int = 10,
    train_ratio: float = 0.8,
    test_buffer: int = 30,
    *,
    strict: bool = False,
) -> dict[str, int | bool | None]:
    total_rows = len(df)
    if total_rows == 0:
        raise ValueError("Veri seti boş; en az 1 oturum gerekir.")

    ato_rows = df.with_row_index().filter(pl.col("Is Account Takeover") == 1)["index"].to_list()
    ato_idx = int(ato_rows[0]) if ato_rows else None

    # Reserve a normal pre-ATO buffer (or chronological tail when no ATO exists) for Test windows
    effective_buffer = max(test_buffer, seq_len)
    anchor_idx = ato_idx if ato_idx is not None else total_rows
    val_end_idx = anchor_idx - effective_buffer
    train_end_idx = int(val_end_idx * train_ratio) if val_end_idx > 0 else 0

    if (
        val_end_idx >= seq_len * 2
        and train_end_idx >= seq_len
        and (val_end_idx - train_end_idx) >= seq_len
    ):
        return {
            "ato_idx": ato_idx,
            "train_end_idx": train_end_idx,
            "val_end_idx": val_end_idx,
            "total_rows": total_rows,
            "adapted": False,
        }

    if strict:
        if val_end_idx < seq_len * 2:
            if ato_idx is not None:
                raise ValueError(
                    f"ATO öncesi normal oturum sayısı ({ato_idx}) yetersiz: "
                    f"en az {effective_buffer + seq_len * 2} normal oturum gerekir "
                    f"(test_buffer={effective_buffer}, seq_len={seq_len})."
                )
            raise ValueError(
                f"Toplam oturum sayısı ({total_rows}) yetersiz: "
                f"en az {effective_buffer + seq_len * 2} oturum gerekir "
                f"(test_buffer={effective_buffer}, seq_len={seq_len})."
            )
        raise ValueError(
            f"Train ({train_end_idx}) veya Validation ({val_end_idx - train_end_idx}) "
            f"bölümü seq_len ({seq_len}) değerinden küçük."
        )

    # Adaptive chronological fallback for short-history users (including 1-2 logins)
    if anchor_idx >= 3:
        eff_buf = min(effective_buffer, max(1, anchor_idx // 4))
        val_end_idx = anchor_idx - eff_buf
        train_end_idx = max(1, min(val_end_idx - 1, int(round(val_end_idx * train_ratio))))
    elif anchor_idx == 2:
        if ato_idx is not None:
            train_end_idx, val_end_idx = 1, 2
        else:
            train_end_idx, val_end_idx = 1, 1
    elif anchor_idx == 1:
        train_end_idx, val_end_idx = 1, 1
    else:
        train_end_idx, val_end_idx = 0, 0

    return {
        "ato_idx": ato_idx,
        "train_end_idx": train_end_idx,
        "val_end_idx": val_end_idx,
        "total_rows": total_rows,
        "adapted": True,
    }


def run_preprocessing(
    input_parquet: str,
    output_dir: str = "artifacts/processed",
    seq_len: int = 10,
    train_ratio: float = 0.8,
    test_buffer: int = 30,
    fail_window: int = 5,
    fast_switch_sec: int = 7200,
) -> dict:
    if test_buffer < seq_len:
        raise ValueError(f"test_buffer ({test_buffer}) en az seq_len ({seq_len}) kadar olmalıdır.")

    os.makedirs(output_dir, exist_ok=True)

    df = pl.read_parquet(input_parquet)
    df = build_features(df, fail_window, fast_switch_sec)

    splits = compute_split_indices(df, seq_len=seq_len, train_ratio=train_ratio, test_buffer=test_buffer)
    train_end_idx = int(splits["train_end_idx"])
    val_end_idx = int(splits["val_end_idx"])
    adapted = bool(splits.get("adapted", False))

    train_df = df.slice(0, train_end_idx)
    val_df = df.slice(train_end_idx, max(0, val_end_idx - train_end_idx))
    test_df = df.slice(val_end_idx, len(df) - val_end_idx)

    if adapted:
        normal_df = df.filter(pl.col("Is Account Takeover") == 0)
        fallback_normal = normal_df.slice(0, 1) if normal_df.height > 0 else df.slice(0, 1)
        if train_df.is_empty():
            train_df = fallback_normal
        if val_df.is_empty():
            val_df = train_df
        if test_df.is_empty():
            test_df = df.slice(len(df) - 1, 1)

    num_cols, cat_cols = get_feature_columns(df)

    scaler = StandardScaler()
    scaler.fit(train_df[num_cols].to_numpy())

    vocab = {col: {"<UNK>": 0} for col in cat_cols}
    for col in cat_cols:
        for i, val in enumerate(train_df[col].cast(pl.String).unique().sort().to_list(), start=1):
            vocab[col][val] = i

    def transform_split(
        split_df: pl.DataFrame,
        *,
        allow_pad: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        X_num = scaler.transform(split_df[num_cols].to_numpy())
        X_cat = np.zeros((len(split_df), len(cat_cols)), dtype=np.int64)
        for i, col in enumerate(cat_cols):
            vals = split_df[col].cast(pl.String).to_list()
            X_cat[:, i] = [vocab[col].get(v, 0) for v in vals]
        y = split_df["Is Account Takeover"].to_numpy()
        return create_windows(X_num, X_cat, y, seq_len, allow_pad=allow_pad)

    train_tensors = transform_split(train_df, allow_pad=adapted)
    val_tensors = transform_split(val_df, allow_pad=adapted)
    test_tensors = transform_split(test_df, allow_pad=adapted)

    torch.save({"X_num": train_tensors[0], "X_cat": train_tensors[1], "y": train_tensors[2]}, os.path.join(output_dir, "train.pt"))
    torch.save({"X_num": val_tensors[0], "X_cat": val_tensors[1], "y": val_tensors[2]}, os.path.join(output_dir, "val.pt"))
    torch.save({"X_num": test_tensors[0], "X_cat": test_tensors[1], "y": test_tensors[2]}, os.path.join(output_dir, "test.pt"))

    meta = {
        "input_parquet": input_parquet,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cat_dims": [len(vocab[c]) for c in cat_cols],
        "seq_len": seq_len,
        "train_ratio": train_ratio,
        "test_buffer": test_buffer,
        "fail_window": fail_window,
        "fast_switch_sec": fast_switch_sec,
        "splits": splits,
        "window_counts": {
            "train": len(train_tensors[0]),
            "val": len(val_tensors[0]),
            "test": len(test_tensors[0]),
        },
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "vocab": vocab,
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta
