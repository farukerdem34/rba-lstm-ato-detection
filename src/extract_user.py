import argparse
import os
import kagglehub
import polars as pl


def parse_args():
    parser = argparse.ArgumentParser(description="RBA veri setinden tekil kullanıcı çıkarımı")
    parser.add_argument("--dataset", type=str, default="dasgroup/rba-dataset", help="Kaggle veri seti adı")
    parser.add_argument("--csv-name", type=str, default="rba-dataset.csv", help="CSV dosya adı")
    parser.add_argument("--min-logins", type=int, default=100, help="Minimum oturum sayısı")
    parser.add_argument("--top-k", type=int, default=10, help="Listelenecek en aktif kullanıcı sayısı")
    parser.add_argument("--user-id", type=int, default=None, help="Belirli bir User ID (boşsa en aktif ilk kullanıcı seçilir)")
    parser.add_argument("--output-dir", type=str, default="data", help="Parquet çıktısının kaydedileceği klasör")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dataset_dir = kagglehub.dataset_download(args.dataset)
    csv_path = os.path.join(dataset_dir, args.csv_name)

    lf = pl.scan_csv(csv_path, infer_schema_length=10000)

    if args.user_id is None:
        top_users = (
            lf.group_by("User ID")
            .agg([
                pl.len().alias("total_logins"),
                pl.col("Is Account Takeover").sum().alias("ato_count"),
                pl.col("Is Attack IP").sum().alias("attack_ip_count"),
                pl.col("Login Successful").mean().alias("success_rate"),
            ])
            .filter((pl.col("total_logins") >= args.min_logins) & (pl.col("ato_count") > 0))
            .sort("total_logins", descending=True)
            .limit(args.top_k)
            .collect()
        )
        print("Aday Kullanıcılar:")
        print(top_users)
        target_user_id = top_users[0, 0]
    else:
        target_user_id = args.user_id

    user_df = (
        lf.filter(pl.col("User ID") == target_user_id)
        .sort("Login Timestamp")
        .collect()
    )

    output_path = os.path.join(args.output_dir, f"user_{target_user_id}.parquet")
    user_df.write_parquet(output_path)
    print(f"\nKullanıcı {target_user_id} ({user_df.height} satır) kaydedildi -> {output_path}")


if __name__ == "__main__":
    main()

