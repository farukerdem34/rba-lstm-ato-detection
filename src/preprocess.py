import argparse
import json
import os
import pickle
import numpy as np
import polars as pl
import torch
from sklearn.preprocessing import StandardScaler


def parse_args():
    parser = argparse.ArgumentParser(description="Tekil kullanıcı verisi ön işleme ve pencereleme")
    parser.add_argument("--input-parquet", type=str, required=True, help="Girdi Parquet dosya yolu")
    parser.add_argument("--output-dir", type=str, default="artifacts/processed", help="İşlenmiş tensörlerin kaydedileceği klasör")
    parser.add_argument("--seq-len", type=int, default=10, help="Kayan pencere (sequence) uzunluğu")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="ATO öncesi veride Train oranı")
    parser.add_argument("--test-buffer", type=int, default=30, help="ATO olayından önce Test setine alınacak normal satır sayısı")
    parser.add_argument("--fail-window", type=int, default=5, help="Son başarısız giriş oranı pencere boyutu")
    parser.add_argument("--fast-switch-sec", type=int, default=7200, help="Hızlı ülke değişimi eşiği (saniye)")
    return parser.parse_args()


def build_features(df: pl.DataFrame, fail_window: int, fast_switch_sec: int) -> pl.DataFrame:
    df = (
        df.with_columns(pl.col("Login Timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S%.f"))
        .sort("Login Timestamp")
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
        pl.col("Login Successful").cast(pl.Int8),
        pl.col("Is Account Takeover").cast(pl.Int8),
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
          .fill_null(pl.col("time_since_last_login_sec").median())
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
    return df.with_columns(exprs)


def create_windows(X_num, X_cat, y, seq_len):
    n = len(X_num)
    if n < seq_len:
        raise ValueError(f"Veri uzunluğu ({n}) pencere boyutundan ({seq_len}) küçük.")
    X_num_win = np.array([X_num[i:i + seq_len] for i in range(n - seq_len + 1)], dtype=np.float32)
    X_cat_win = np.array([X_cat[i:i + seq_len] for i in range(n - seq_len + 1)], dtype=np.int64)
    y_win = y[seq_len - 1:]
    return torch.tensor(X_num_win), torch.tensor(X_cat_win), torch.tensor(y_win, dtype=torch.float32)


def compute_split_indices(
    df: pl.DataFrame,
    seq_len: int = 10,
    train_ratio: float = 0.8,
    test_buffer: int = 30,
) -> dict[str, int]:
    ato_rows = df.with_row_index().filter(pl.col("Is Account Takeover") == 1)["index"].to_list()
    if not ato_rows:
        raise ValueError("Veri setinde Is Account Takeover == 1 kaydı bulunamadı.")
    ato_idx = int(ato_rows[0])

    # ATO öncesi normal bölgeden Test için güvenli tampon (buffer) ayır
    val_end_idx = max(seq_len * 2, ato_idx - max(test_buffer, seq_len))
    train_end_idx = int(val_end_idx * train_ratio)
    return {
        "ato_idx": ato_idx,
        "train_end_idx": train_end_idx,
        "val_end_idx": val_end_idx,
        "total_rows": len(df),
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
    train_end_idx = splits["train_end_idx"]
    val_end_idx = splits["val_end_idx"]

    train_df = df.slice(0, train_end_idx)
    val_df = df.slice(train_end_idx, val_end_idx - train_end_idx)
    test_df = df.slice(val_end_idx, len(df) - val_end_idx)

    num_cols = [
        "is_private_ip", "Login Successful", "hour_sin", "hour_cos",
        "weekday_sin", "weekday_cos", "log_time_delta", "country_changed",
        "asn_changed", "device_changed", "prev_login_failed",
        "fast_country_switch", "recent_fail_rate_5",
    ] + [c for c in df.columns if c.startswith("is_new_") or c.startswith("hist_freq_")]

    cat_cols = ["Country", "ASN", "Device Type", "browser_family", "os_family"]

    scaler = StandardScaler()
    scaler.fit(train_df[num_cols].to_numpy())

    vocab = {col: {"<UNK>": 0} for col in cat_cols}
    for col in cat_cols:
        for i, val in enumerate(train_df[col].unique().to_list(), start=1):
            vocab[col][str(val)] = i

    def transform_split(split_df: pl.DataFrame):
        X_num = scaler.transform(split_df[num_cols].to_numpy())
        X_cat = np.zeros((len(split_df), len(cat_cols)), dtype=np.int64)
        for i, col in enumerate(cat_cols):
            vals = split_df[col].cast(pl.String).to_list()
            X_cat[:, i] = [vocab[col].get(v, 0) for v in vals]
        y = split_df["Is Account Takeover"].to_numpy()
        return create_windows(X_num, X_cat, y, seq_len)

    train_tensors = transform_split(train_df)
    val_tensors = transform_split(val_df)
    test_tensors = transform_split(test_df)

    torch.save({"X_num": train_tensors[0], "X_cat": train_tensors[1], "y": train_tensors[2]}, os.path.join(output_dir, "train.pt"))
    torch.save({"X_num": val_tensors[0], "X_cat": val_tensors[1], "y": val_tensors[2]}, os.path.join(output_dir, "val.pt"))
    torch.save({"X_num": test_tensors[0], "X_cat": test_tensors[1], "y": test_tensors[2]}, os.path.join(output_dir, "test.pt"))

    with open(os.path.join(output_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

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
        "vocab": vocab,
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta


def main():
    args = parse_args()
    meta = run_preprocessing(
        input_parquet=args.input_parquet,
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        train_ratio=args.train_ratio,
        test_buffer=args.test_buffer,
        fail_window=args.fail_window,
        fast_switch_sec=args.fast_switch_sec,
    )
    wc = meta["window_counts"]
    print(f"Ön işleme tamamlandı -> {args.output_dir}")
    print(f"Train: {wc['train']} | Val: {wc['val']} | Test: {wc['test']} pencere")


if __name__ == "__main__":
    main()

