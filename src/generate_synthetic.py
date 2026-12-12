"""Realistic single-user synthetic RBA authentication dataset generator."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta

import numpy as np
import polars as pl

HOME_PROFILES = [
    {
        "country": "TR",
        "region": "Istanbul",
        "city": "Istanbul",
        "asn": 9121,
        "subnet": "88.242",
        "alt_asn": 16135,
        "alt_subnet": "176.234",
        "alt_city": "Ankara",
        "alt_region": "Ankara",
    },
    {
        "country": "DE",
        "region": "Berlin",
        "city": "Berlin",
        "asn": 3320,
        "subnet": "87.152",
        "alt_asn": 3209,
        "alt_subnet": "95.90",
        "alt_city": "Munich",
        "alt_region": "Bavaria",
    },
    {
        "country": "GB",
        "region": "England",
        "city": "London",
        "asn": 2856,
        "subnet": "81.149",
        "alt_asn": 5089,
        "alt_subnet": "82.132",
        "alt_city": "Manchester",
        "alt_region": "England",
    },
]

ATTACKER_PROFILES = [
    {
        "country": "RU",
        "region": "Moscow",
        "city": "Moscow",
        "asn": 49505,
        "subnet": "185.220",
        "device": "desktop",
        "browser": "Firefox 78.0",
        "os": "Linux Ubuntu",
        "ua": "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:78.0) Gecko/20100101 Firefox/78.0",
    },
    {
        "country": "BR",
        "region": "Sao Paulo",
        "city": "Sao Paulo",
        "asn": 28573,
        "subnet": "177.92",
        "device": "mobile",
        "browser": "Chrome Mobile 83.0",
        "os": "Android 10",
        "ua": "Mozilla/5.0 (Linux; Android 10; SM-G973F) AppleWebKit/537.36 Chrome/83.0.4103.106 Mobile Safari/537.36",
    },
    {
        "country": "CN",
        "region": "Beijing",
        "city": "Beijing",
        "asn": 4134,
        "subnet": "114.249",
        "device": "desktop",
        "browser": "Edge 84.0",
        "os": "Windows 10",
        "ua": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/84.0.4147.89 Safari/537.36 Edg/84.0.522.40",
    },
]

NORMAL_DEVICES = [
    {
        "device": "desktop",
        "browser": "Chrome 81.0.4044",
        "os": "Mac OS X 10.15",
        "ua": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_4) AppleWebKit/537.36 Chrome/81.0.4044.138 Safari/537.36",
    },
    {
        "device": "mobile",
        "browser": "Mobile Safari 13.1",
        "os": "iOS 13.4",
        "ua": "Mozilla/5.0 (iPhone; CPU iPhone OS 13_4 like Mac OS X) AppleWebKit/605.1.15 Version/13.1 Mobile/15E148 Safari/604.1",
    },
]

SCENARIO_CHOICES = ("impossible_travel", "credential_stuffing", "new_device_night")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RBA-LSTM için gerçekçi sentetik kullanıcı verisi üretimi")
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
    return parser.parse_args()


def _random_ip(rng: np.random.Generator, subnet: str) -> str:
    return f"{subnet}.{int(rng.integers(1, 255))}.{int(rng.integers(1, 255))}"


def _format_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"


def generate_synthetic_user(
    user_id: int | None = None,
    num_logins: int = 400,
    ato_position: float = 0.75,
    scenario: str = "impossible_travel",
    noise_level: float = 0.05,
    seed: int = 42,
    output_dir: str = "data",
) -> tuple[pl.DataFrame, str]:
    """Generate a realistic single-user chronological RBA Parquet dataset with an ATO event."""
    if num_logins < 100:
        raise ValueError("num_logins en az 100 olmalıdır.")
    if not 0.4 <= ato_position <= 0.9:
        raise ValueError("ato_position 0.4 ile 0.9 arasında olmalıdır.")
    if scenario not in SCENARIO_CHOICES:
        raise ValueError(f"Geçersiz senaryo: {scenario}. Seçenekler: {SCENARIO_CHOICES}")

    rng = np.random.default_rng(seed)
    uid = int(user_id) if user_id is not None else int(9_000_000 + rng.integers(100_000, 999_999))

    home = HOME_PROFILES[int(rng.integers(0, len(HOME_PROFILES)))]
    attacker = ATTACKER_PROFILES[int(rng.integers(0, len(ATTACKER_PROFILES)))]
    primary_dev = NORMAL_DEVICES[0]
    secondary_dev = NORMAL_DEVICES[1]

    ato_idx = int(num_logins * ato_position)
    # Reserve 2–3 preceding failed attempts for credential stuffing / impossible travel
    pre_fail_count = 3 if scenario == "credential_stuffing" else (1 if scenario == "impossible_travel" else 0)
    pre_fail_start = max(1, ato_idx - pre_fail_count)

    current_ts = datetime(2024, 1, 5, 9, 15, 0)
    rows: list[dict] = []

    for i in range(num_logins):
        if i == ato_idx:
            # Advance timestamp according to attack scenario
            if scenario == "impossible_travel":
                delta_sec = float(rng.integers(180, 1200))  # 3–20 min after previous login
                current_ts = current_ts + timedelta(seconds=delta_sec)
            elif scenario == "credential_stuffing":
                delta_sec = float(rng.integers(15, 90))
                current_ts = current_ts + timedelta(seconds=delta_sec)
            else:
                # Off-hour night login
                next_day = current_ts + timedelta(days=1)
                current_ts = next_day.replace(
                    hour=int(rng.integers(2, 5)),
                    minute=int(rng.integers(0, 60)),
                    second=int(rng.integers(0, 60)),
                    microsecond=int(rng.integers(0, 1000)) * 1000,
                )

            rows.append(
                {
                    "index": i,
                    "Login Timestamp": _format_ts(current_ts),
                    "User ID": uid,
                    "Round-Trip Time [ms]": float(np.round(rng.uniform(140.0, 420.0), 1)),
                    "IP Address": _random_ip(rng, attacker["subnet"]),
                    "Country": attacker["country"],
                    "Region": attacker["region"],
                    "City": attacker["city"],
                    "ASN": int(attacker["asn"]),
                    "User Agent String": attacker["ua"],
                    "Browser Name and Version": attacker["browser"],
                    "OS Name and Version": attacker["os"],
                    "Device Type": attacker["device"],
                    "Login Successful": True,
                    "Is Attack IP": True,
                    "Is Account Takeover": True,
                }
            )
            continue

        if pre_fail_start <= i < ato_idx:
            current_ts = current_ts + timedelta(seconds=float(rng.integers(20, 120)))
            rows.append(
                {
                    "index": i,
                    "Login Timestamp": _format_ts(current_ts),
                    "User ID": uid,
                    "Round-Trip Time [ms]": float(np.round(rng.uniform(150.0, 450.0), 1)),
                    "IP Address": _random_ip(rng, attacker["subnet"]),
                    "Country": attacker["country"],
                    "Region": attacker["region"],
                    "City": attacker["city"],
                    "ASN": int(attacker["asn"]),
                    "User Agent String": attacker["ua"],
                    "Browser Name and Version": attacker["browser"],
                    "OS Name and Version": attacker["os"],
                    "Device Type": attacker["device"],
                    "Login Successful": False,
                    "Is Attack IP": True,
                    "Is Account Takeover": False,
                }
            )
            continue

        # Normal user session with realistic circadian rhythm
        if i > 0:
            gap_hours = float(rng.exponential(scale=10.0))
            gap_hours = float(np.clip(gap_hours, 0.5, 42.0))
            candidate_ts = current_ts + timedelta(hours=gap_hours)
            # Nudge night timestamps gently into typical waking hours (08:00 - 22:59)
            if candidate_ts.hour < 8 or candidate_ts.hour > 22:
                candidate_ts = candidate_ts.replace(hour=int(rng.integers(8, 22)))
                if candidate_ts <= current_ts:
                    candidate_ts += timedelta(days=1)
            current_ts = candidate_ts.replace(
                microsecond=int(rng.integers(0, 1000)) * 1000
            )

        use_alt = rng.random() < noise_level
        dev = secondary_dev if rng.random() < 0.25 else primary_dev
        subnet = home["alt_subnet"] if use_alt else home["subnet"]
        asn = home["alt_asn"] if use_alt else home["asn"]
        city = home["alt_city"] if use_alt else home["city"]
        region = home["alt_region"] if use_alt else home["region"]
        login_ok = bool(rng.random() > 0.03)

        rows.append(
            {
                "index": i,
                "Login Timestamp": _format_ts(current_ts),
                "User ID": uid,
                "Round-Trip Time [ms]": float(np.round(rng.uniform(18.0, 65.0), 1)),
                "IP Address": _random_ip(rng, subnet),
                "Country": home["country"],
                "Region": region,
                "City": city,
                "ASN": int(asn),
                "User Agent String": dev["ua"],
                "Browser Name and Version": dev["browser"],
                "OS Name and Version": dev["os"],
                "Device Type": dev["device"],
                "Login Successful": login_ok,
                "Is Attack IP": False,
                "Is Account Takeover": False,
            }
        )

    df = pl.DataFrame(rows).sort("Login Timestamp")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"synthetic_user_{uid}.parquet")
    df.write_parquet(output_path)
    return df, output_path


def main() -> None:
    args = parse_args()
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


if __name__ == "__main__":
    main()
