import argparse
import os
import kagglehub
import polars as pl


def parse_args():
    parser = argparse.ArgumentParser(description="RBA veri setinden tekil kullanıcı çıkarımı")
    parser.add_argument("--dataset", type=str, default="dasgroup/rba-dataset", help="Kaggle veri seti adı")
    parser.add_argument("--csv-name", type=str, default="rba-data/rba-dataset.csv", help="CSV dosya adı")
    parser.add_argument("--csv-path", type=str, default=None, help="Yerel RBA CSV dosya yolu (verilirse Kaggle indirmesi atlanır)")
    parser.add_argument("--min-logins", type=int, default=100, help="Minimum oturum sayısı")
    parser.add_argument("--top-k", type=int, default=10, help="Listelenecek en aktif kullanıcı sayısı")
    parser.add_argument("--user-id", type=int, default=None, help="Belirli bir User ID (boşsa en aktif ilk kullanıcı seçilir)")
    parser.add_argument("--output-dir", type=str, default="data", help="Parquet çıktısının kaydedileceği klasör")
    return parser.parse_args()


def resolve_csv_path(
    csv_path: str | None = None,
    dataset: str = "dasgroup/rba-dataset",
    csv_name: str = "rba-dataset.csv",
) -> str:
    if csv_path and os.path.isfile(csv_path):
        return csv_path
    local_default = os.path.join("rba-data", csv_name)
    if os.path.isfile(local_default):
        return local_default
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


def main():
    args = parse_args()
    csv_path = resolve_csv_path(args.csv_path, args.dataset, args.csv_name)

    if args.user_id is None:
        top_users = list_candidate_users(csv_path, min_logins=args.min_logins, top_k=args.top_k)
        print("Aday Kullanıcılar:")
        print(top_users)
        target_user_id = int(top_users[0, 0])
    else:
        target_user_id = args.user_id

    user_df, output_path = extract_user_sessions(csv_path, target_user_id, output_dir=args.output_dir)
    print(f"\nKullanıcı {target_user_id} ({user_df.height} satır) kaydedildi -> {output_path}")


if __name__ == "__main__":
    main()

