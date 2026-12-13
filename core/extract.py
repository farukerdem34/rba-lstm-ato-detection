"""Single-user extraction from the raw RBA authentication dataset."""

from __future__ import annotations

import os

import kagglehub
import polars as pl


def resolve_csv_path(
    csv_path: str | None = None,
    dataset: str = "dasgroup/rba-dataset",
    csv_name: str = "rba-dataset.csv",
) -> str:
    if csv_path:
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        return csv_path
    local_default = os.path.join("rba-data", csv_name)
    if os.path.isfile(local_default):
        return local_default
    if os.path.isfile(csv_name):
        return csv_name
    dataset_dir = kagglehub.dataset_download(dataset)
    return os.path.join(dataset_dir, csv_name)


def list_candidate_users(
    csv_path: str,
    min_logins: int = 100,
    top_k: int | None = 10,
) -> pl.DataFrame:
    lf = pl.scan_csv(csv_path, infer_schema_length=10000)
    query = (
        lf.group_by("User ID")
        .agg([
            pl.len().alias("total_logins"),
            pl.col("Is Account Takeover").sum().alias("ato_count"),
            pl.col("Is Attack IP").sum().alias("attack_ip_count"),
            pl.col("Login Successful").mean().alias("success_rate"),
        ])
        .filter((pl.col("total_logins") >= min_logins) & (pl.col("ato_count") > 0))
        .sort("total_logins", descending=True)
    )
    if top_k is not None:
        query = query.limit(top_k)
    return query.collect()


def list_all_user_ids(csv_path: str) -> pl.Series:
    lf = pl.scan_csv(csv_path, infer_schema_length=10000)
    return (
        lf.select(pl.col("User ID").drop_nulls().unique())
        .collect()
        .get_column("User ID")
    )


def select_random_user_id(
    csv_path: str,
    seed: int | None = None,
) -> int:
    user_ids = list_all_user_ids(csv_path)
    if user_ids.is_empty():
        raise ValueError("CSV dosyasında geçerli bir User ID bulunamadı.")
    if seed is not None:
        user_ids = user_ids.sort()
    return int(user_ids.sample(n=1, seed=seed).item())


def extract_user_sessions(
    csv_path: str,
    user_id: int,
    output_dir: str = "data",
) -> tuple[pl.DataFrame, str]:
    os.makedirs(output_dir, exist_ok=True)
    lf = pl.scan_csv(csv_path, infer_schema_length=10000)
    user_df = (
        lf.filter(pl.col("User ID") == user_id)
        .sort("Login Timestamp")
        .collect()
    )
    if user_df.is_empty():
        raise ValueError(f"User ID {user_id} için kayıt bulunamadı.")
    output_path = os.path.join(output_dir, f"user_{user_id}.parquet")
    user_df.write_parquet(output_path)
    return user_df, output_path
