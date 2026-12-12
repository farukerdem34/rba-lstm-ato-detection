"""CLI command for generating a realistic synthetic single-user RBA Parquet dataset."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.synthetic import SCENARIO_CHOICES, generate_synthetic_user


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--user-id", type=int, default=None, help="Sentetik User ID (boşsa seed'den üretilir)")
    parser.add_argument("--num-logins", type=int, default=400, help="Üretilecek toplam oturum sayısı (en az 100)")
    parser.add_argument("--ato-position", type=float, default=0.75, help="ATO olayının zaman çizelgesindeki konumu (0.4 - 0.9)")
    parser.add_argument(
        "--scenario",
        type=str,
        default="impossible_travel",
        choices=SCENARIO_CHOICES,
        help="ATO saldırı senaryosu",
    )
    parser.add_argument("--noise-level", type=float, default=0.05, help="Normal davranış içi hafif değişkenlik oranı (0.0 - 0.25)")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    parser.add_argument("--output-dir", type=str, default="data", help="Parquet çıktısının kaydedileceği klasör")


def run(args: argparse.Namespace) -> None:
    df, output_path = generate_synthetic_user(
        user_id=args.user_id,
        num_logins=args.num_logins,
        ato_position=args.ato_position,
        scenario=args.scenario,
        noise_level=args.noise_level,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(
        f"Sentetik kullanıcı verisi üretildi ({df.height} satır, senaryo={args.scenario}) -> {output_path}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RBA-LSTM için gerçekçi sentetik kullanıcı verisi üretimi")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
