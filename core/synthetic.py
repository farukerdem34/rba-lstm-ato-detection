"""SDV-powered realistic single-user synthetic RBA authentication dataset generator."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from core.sdv_engine import (
    SYNTHESIZER_CHOICES,
    fit_and_sample_normal_sessions,
    load_sdv_report,
    prepare_normal_training_frame,
    save_sdv_report,
)

HOME_PROFILES = [
    {
        "country": "TR",
        "region": "Istanbul",
        "city": "Istanbul",
        "asn": 9121,
        "subnet": "88.242",
        "mobile_asn": 16135,
        "mobile_subnet": "176.234",
        "alt_asn": 34984,
        "alt_subnet": "95.70",
        "alt_city": "Ankara",
        "alt_region": "Ankara",
        "base_rtt": 24.0,
    },
    {
        "country": "DE",
        "region": "Berlin",
        "city": "Berlin",
        "asn": 3320,
        "subnet": "87.152",
        "mobile_asn": 3209,
        "mobile_subnet": "95.90",
        "alt_asn": 8881,
        "alt_subnet": "92.226",
        "alt_city": "Munich",
        "alt_region": "Bavaria",
        "base_rtt": 21.0,
    },
    {
        "country": "GB",
        "region": "England",
        "city": "London",
        "asn": 2856,
        "subnet": "81.149",
        "mobile_asn": 12576,
        "mobile_subnet": "82.132",
        "alt_asn": 5089,
        "alt_subnet": "86.18",
        "alt_city": "Manchester",
        "alt_region": "England",
        "base_rtt": 20.0,
    },
    {
        "country": "US",
        "region": "California",
        "city": "San Francisco",
        "asn": 7922,
        "subnet": "73.162",
        "mobile_asn": 21928,
        "mobile_subnet": "172.58",
        "alt_asn": 7018,
        "alt_subnet": "107.142",
        "alt_city": "San Jose",
        "alt_region": "California",
        "base_rtt": 26.0,
    },
    {
        "country": "NL",
        "region": "North Holland",
        "city": "Amsterdam",
        "asn": 1136,
        "subnet": "84.81",
        "mobile_asn": 31615,
        "mobile_subnet": "145.131",
        "alt_asn": 33915,
        "alt_subnet": "77.163",
        "alt_city": "Rotterdam",
        "alt_region": "South Holland",
        "base_rtt": 19.0,
    },
    {
        "country": "FR",
        "region": "Ile-de-France",
        "city": "Paris",
        "asn": 3215,
        "subnet": "90.84",
        "mobile_asn": 15557,
        "mobile_subnet": "176.158",
        "alt_asn": 12322,
        "alt_subnet": "82.65",
        "alt_city": "Lyon",
        "alt_region": "Auvergne-Rhone-Alpes",
        "base_rtt": 22.0,
    },
]

NORMAL_DEVICES = [
    {
        "device": "desktop",
        "browser": "Chrome 122.0.6261",
        "os": "Mac OS X 14.3",
        "ua": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_3_1) AppleWebKit/537.36 Chrome/122.0.6261.94 Safari/537.36",
        "weight": 0.58,
    },
    {
        "device": "mobile",
        "browser": "Mobile Safari 17.3",
        "os": "iOS 17.3",
        "ua": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_3 like Mac OS X) AppleWebKit/605.1.15 Version/17.3 Mobile/15E148 Safari/604.1",
        "weight": 0.28,
    },
    {
        "device": "desktop",
        "browser": "Chrome 122.0.6261",
        "os": "Windows 11",
        "ua": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122.0.6261.94 Safari/537.36",
        "weight": 0.10,
    },
    {
        "device": "tablet",
        "browser": "Mobile Safari 17.3",
        "os": "iPadOS 17.3",
        "ua": "Mozilla/5.0 (iPad; CPU OS 17_3 like Mac OS X) AppleWebKit/605.1.15 Version/17.3 Mobile/15E148 Safari/604.1",
        "weight": 0.04,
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
    {
        "country": "RO",
        "region": "Bucharest",
        "city": "Bucharest",
        "asn": 9009,
        "subnet": "89.38",
        "device": "desktop",
        "browser": "HeadlessChrome 120.0",
        "os": "Windows 7",
        "ua": "Mozilla/5.0 (Windows NT 6.1; Win64; x64) AppleWebKit/537.36 HeadlessChrome/120.0.6099.109 Safari/537.36",
        "is_bot": True,
    },
    {
        "country": "NG",
        "region": "Lagos",
        "city": "Lagos",
        "asn": 37148,
        "subnet": "197.210",
        "device": "desktop",
        "browser": "python-requests 2.31",
        "os": "Linux x86_64",
        "ua": "python-requests/2.31.0",
        "is_bot": True,
    },
]

SCENARIO_CHOICES = (
    "impossible_travel",
    "credential_stuffing",
    "new_device_night",
    "bot_takeover",
    "session_hijack",
)


def _random_ip(rng: np.random.Generator, subnet: str) -> str:
    return f"{subnet}.{int(rng.integers(1, 255))}.{int(rng.integers(1, 255))}"


def _format_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"


def _build_persona_seed_corpus(
    rng: np.random.Generator,
    num_rows: int,
    noise_level: float,
) -> pl.DataFrame:
    """Create a realistic multi-modal circadian behavioral seed corpus for standalone SDV fitting."""
    home = HOME_PROFILES[int(rng.integers(0, len(HOME_PROFILES)))]
    dev_weights = np.array([d["weight"] for d in NORMAL_DEVICES], dtype=np.float64)
    dev_weights /= dev_weights.sum()

    current_ts = datetime(2024, 1, 5, 9, 15, 0)
    rows: list[dict[str, Any]] = []

    for i in range(num_rows):
        if i > 0:
            is_burst = rng.random() < 0.14
            if is_burst:
                delta_sec = float(rng.uniform(45.0, 900.0))
                current_ts = current_ts + timedelta(seconds=delta_sec)
            else:
                gap_hours = float(np.clip(rng.gamma(shape=1.6, scale=5.5), 0.75, 36.0))
                candidate = current_ts + timedelta(hours=gap_hours)
                is_wknd = candidate.weekday() >= 5
                # Multi-modal circadian rhythm (morning / afternoon / evening)
                if candidate.hour < 7 or candidate.hour > 23:
                    peaks = [11, 15, 21] if is_wknd else [9, 14, 20]
                    target_h = int(np.clip(rng.normal(rng.choice(peaks), 1.4), 7, 23))
                    candidate = candidate.replace(
                        hour=target_h,
                        minute=int(rng.integers(0, 60)),
                        second=int(rng.integers(0, 60)),
                    )
                    if candidate <= current_ts:
                        candidate += timedelta(days=1)
                current_ts = candidate.replace(microsecond=int(rng.integers(0, 1000)) * 1000)

        is_wknd = current_ts.weekday() >= 5
        # Slightly more mobile sessions on weekends
        w = dev_weights.copy()
        if is_wknd:
            w[1] *= 1.45
            w /= w.sum()
        dev = NORMAL_DEVICES[int(rng.choice(len(NORMAL_DEVICES), p=w))]

        # Correlate network/ASN/RTT with device type & noise_level
        roll = rng.random()
        if dev["device"] == "mobile" and roll < 0.65:
            asn = home["mobile_asn"]
            subnet = home["mobile_subnet"]
            city, region = home["city"], home["region"]
            rtt = float(np.clip(rng.lognormal(np.log(home["base_rtt"] * 2.1), 0.25), 15.0, 220.0))
        elif roll < noise_level:
            asn = home["alt_asn"]
            subnet = home["alt_subnet"]
            city, region = home["alt_city"], home["alt_region"]
            rtt = float(np.clip(rng.lognormal(np.log(home["base_rtt"] * 2.6), 0.30), 18.0, 260.0))
        else:
            asn = home["asn"]
            subnet = home["subnet"]
            city, region = home["city"], home["region"]
            rtt = float(np.clip(rng.lognormal(np.log(home["base_rtt"]), 0.20), 10.0, 120.0))

        # Slightly higher typo failure rate on mobile
        fail_prob = 0.045 if dev["device"] == "mobile" else 0.02
        login_ok = bool(rng.random() > fail_prob)

        rows.append({
            "index": i,
            "Login Timestamp": _format_ts(current_ts),
            "User ID": 0,
            "Round-Trip Time [ms]": round(rtt, 1),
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
        })

    return pl.DataFrame(rows).sort("Login Timestamp")


def _select_attacker_profile(
    rng: np.random.Generator,
    home_countries: set[str],
    scenario: str,
) -> dict[str, Any]:
    if scenario == "bot_takeover":
        candidates = [p for p in ATTACKER_PROFILES if p.get("is_bot") and p["country"] not in home_countries]
        if not candidates:
            candidates = [p for p in ATTACKER_PROFILES if p.get("is_bot")]
    else:
        candidates = [p for p in ATTACKER_PROFILES if not p.get("is_bot") and p["country"] not in home_countries]
        if not candidates:
            candidates = [p for p in ATTACKER_PROFILES if p["country"] not in home_countries] or ATTACKER_PROFILES
    return candidates[int(rng.integers(0, len(candidates)))]


def _reconstruct_normal_rows(
    sampled_df: pd.DataFrame,
    uid: int,
    rng: np.random.Generator,
    start_ts: datetime,
) -> list[dict[str, Any]]:
    """Convert SDV-sampled normal feature rows into chronological 16-column RBA session dicts."""
    current_ts = start_ts
    sticky_ips: dict[str, str] = {}
    rows: list[dict[str, Any]] = []

    for i, row in sampled_df.reset_index(drop=True).iterrows():
        if i > 0:
            delta_sec = float(np.clip(np.expm1(float(row["log_delta_sec"])), 10.0, 86400.0 * 4))
            candidate = current_ts + timedelta(seconds=delta_sec)
            # Gently steer multi-hour gaps toward the SDV-sampled circadian hour_of_day
            if delta_sec >= 3600.0:
                target_hour = int(np.clip(round(float(row["hour_of_day"])), 0, 23))
                adjusted = candidate.replace(hour=target_hour)
                if adjusted <= current_ts:
                    adjusted += timedelta(days=1)
                candidate = adjusted
            current_ts = candidate.replace(microsecond=int(rng.integers(0, 1000)) * 1000)

        subnet = str(row["ip_subnet_16"])
        # 80% IP stickiness within the same /16 subnet, 20% DHCP/mobile rotation
        if subnet not in sticky_ips or rng.random() < 0.20:
            sticky_ips[subnet] = _random_ip(rng, subnet)
        ip_addr = sticky_ips[subnet]

        try:
            asn_int = int(float(row["ASN"]))
        except (ValueError, TypeError):
            asn_int = 0

        rows.append({
            "index": int(i),
            "Login Timestamp": _format_ts(current_ts),
            "User ID": int(uid),
            "Round-Trip Time [ms]": round(float(row["Round-Trip Time [ms]"]), 1),
            "IP Address": ip_addr,
            "Country": str(row["Country"]),
            "Region": str(row["Region"]),
            "City": str(row["City"]),
            "ASN": asn_int,
            "User Agent String": str(row["User Agent String"]),
            "Browser Name and Version": str(row["Browser Name and Version"]),
            "OS Name and Version": str(row["OS Name and Version"]),
            "Device Type": str(row["Device Type"]),
            "Login Successful": bool(row["Login Successful"]),
            "Is Attack IP": False,
            "Is Account Takeover": False,
        })

    return rows


def _inject_ato_sequence(
    normal_rows: list[dict[str, Any]],
    *,
    uid: int,
    ato_position: float,
    scenario: str,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Insert a realistic scenario-specific ATO event (and optional pre-attack probes) chronologically."""
    total_target = len(normal_rows)
    ato_idx = int(total_target * ato_position)

    pre_fail_map = {
        "impossible_travel": 0,
        "credential_stuffing": 4,
        "new_device_night": 0,
        "bot_takeover": 4,
        "session_hijack": 0,
    }
    pre_fail_count = pre_fail_map[scenario]
    insert_at = max(1, min(ato_idx - pre_fail_count, len(normal_rows) - 2))

    home_countries = {r["Country"] for r in normal_rows[:insert_at]}
    attacker = _select_attacker_profile(rng, home_countries, scenario)

    before_rows = normal_rows[:insert_at]
    after_rows = normal_rows[insert_at + pre_fail_count + 1 :]

    prev_ts = datetime.strptime(before_rows[-1]["Login Timestamp"], "%Y-%m-%d %H:%M:%S.%f")
    current_ts = prev_ts
    attack_rows: list[dict[str, Any]] = []

    # Pre-attack failed attempts (credential stuffing / bot takeover / impossible travel probe)
    for _ in range(pre_fail_count):
        step_sec = float(rng.integers(8, 45)) if scenario == "bot_takeover" else float(rng.integers(20, 110))
        current_ts = current_ts + timedelta(seconds=step_sec)
        attack_rows.append({
            "index": 0,
            "Login Timestamp": _format_ts(current_ts),
            "User ID": int(uid),
            "Round-Trip Time [ms]": round(float(rng.uniform(140.0, 420.0)), 1),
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
        })

    # ATO event timestamp according to scenario
    if scenario == "impossible_travel":
        current_ts = current_ts + timedelta(seconds=float(rng.integers(180, 1200)))
    elif scenario in ("credential_stuffing", "bot_takeover"):
        current_ts = current_ts + timedelta(seconds=float(rng.integers(12, 75)))
    elif scenario == "session_hijack":
        current_ts = current_ts + timedelta(seconds=float(rng.integers(120, 480)))
    else:  # new_device_night
        next_day = current_ts + timedelta(days=1)
        current_ts = next_day.replace(
            hour=int(rng.integers(2, 5)),
            minute=int(rng.integers(0, 60)),
            second=int(rng.integers(0, 60)),
            microsecond=int(rng.integers(0, 1000)) * 1000,
        )

    attack_rows.append({
        "index": 0,
        "Login Timestamp": _format_ts(current_ts),
        "User ID": int(uid),
        "Round-Trip Time [ms]": round(float(rng.uniform(135.0, 410.0)), 1),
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
    })

    # Shift post-ATO normal rows forward if needed so strict chronological order is preserved
    if after_rows:
        first_after_ts = datetime.strptime(after_rows[0]["Login Timestamp"], "%Y-%m-%d %H:%M:%S.%f")
        min_after_ts = current_ts + timedelta(hours=float(rng.uniform(2.0, 8.0)))
        if first_after_ts <= min_after_ts:
            shift = min_after_ts - first_after_ts
            shifted_after = []
            for r in after_rows:
                r_copy = dict(r)
                dt = datetime.strptime(r["Login Timestamp"], "%Y-%m-%d %H:%M:%S.%f") + shift
                r_copy["Login Timestamp"] = _format_ts(dt)
                shifted_after.append(r_copy)
            after_rows = shifted_after

    combined = before_rows + attack_rows + after_rows
    for idx, r in enumerate(combined):
        r["index"] = idx
    return combined


def generate_synthetic_user(
    user_id: int | None = None,
    num_logins: int = 400,
    ato_position: float = 0.75,
    scenario: str = "impossible_travel",
    noise_level: float = 0.05,
    seed: int = 42,
    output_dir: str = "data",
    *,
    synthesizer: str = "gaussian_copula",
    reference_parquet: str | None = None,
    epochs: int = 50,
    evaluate: bool = True,
) -> tuple[pl.DataFrame, str]:
    """Generate a realistic single-user chronological RBA Parquet dataset using SDV 2.2.0.

    Supports learning normal behavior from a real reference user Parquet (`reference_parquet`)
    or from a rich multi-modal persona seed corpus, with SDV CAG FixedCombinations constraints
    and official SDV QualityReport / DiagnosticReport sidecar output.
    """
    if num_logins < 100:
        raise ValueError("num_logins en az 100 olmalıdır.")
    if not 0.4 <= ato_position <= 0.9:
        raise ValueError("ato_position 0.4 ile 0.9 arasında olmalıdır.")
    if scenario not in SCENARIO_CHOICES:
        raise ValueError(f"Geçersiz senaryo: {scenario}. Seçenekler: {SCENARIO_CHOICES}")
    synth_key = synthesizer.lower()
    if synth_key not in SYNTHESIZER_CHOICES:
        raise ValueError(f"Geçersiz synthesizer: {synthesizer}. Seçenekler: {SYNTHESIZER_CHOICES}")

    rng = np.random.default_rng(seed)
    uid = int(user_id) if user_id is not None else int(9_000_000 + rng.integers(100_000, 999_999))

    if synth_key == "heuristic":
        seed_df = _build_persona_seed_corpus(rng, num_rows=num_logins, noise_level=noise_level)
        normal_rows = seed_df.to_dicts()
        for r in normal_rows:
            r["User ID"] = int(uid)
        report: dict[str, Any] = {
            "synthesizer": "heuristic",
            "reference_source": "standalone_persona",
            "scenario": scenario,
            "num_logins": int(num_logins),
        }
    else:
        if reference_parquet:
            if not os.path.isfile(reference_parquet):
                raise FileNotFoundError(f"Referans Parquet dosyası bulunamadı: {reference_parquet}")
            ref_df = pl.read_parquet(reference_parquet)
            reference_source = os.path.basename(reference_parquet)
        else:
            ref_df = _build_persona_seed_corpus(
                rng,
                num_rows=max(320, num_logins),
                noise_level=noise_level,
            )
            reference_source = "standalone_persona"

        train_pd = prepare_normal_training_frame(ref_df)
        sampled_normal_pd, report = fit_and_sample_normal_sessions(
            train_pd,
            num_rows=num_logins,
            synthesizer=synth_key,
            epochs=epochs,
            seed=seed,
            evaluate=evaluate,
        )
        report["reference_source"] = reference_source
        report["scenario"] = scenario
        report["num_logins"] = int(num_logins)

        normal_rows = _reconstruct_normal_rows(
            sampled_normal_pd,
            uid=uid,
            rng=rng,
            start_ts=datetime(2024, 1, 5, 9, 15, 0),
        )

    all_rows = _inject_ato_sequence(
        normal_rows,
        uid=uid,
        ato_position=ato_position,
        scenario=scenario,
        rng=rng,
    )

    df = pl.DataFrame(all_rows).sort("Login Timestamp")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"synthetic_user_{uid}.parquet")
    df.write_parquet(output_path)
    save_sdv_report(output_path, report)
    return df, output_path


__all__ = [
    "ATTACKER_PROFILES",
    "HOME_PROFILES",
    "NORMAL_DEVICES",
    "SCENARIO_CHOICES",
    "SYNTHESIZER_CHOICES",
    "generate_synthetic_user",
    "load_sdv_report",
]
