#!/usr/bin/env python
"""Smoke driver for the rba_lstm pipeline: synthetic RBA-schema parquet ->
preprocess -> train -> evaluate. Exercises every stage a PR can touch
without needing Kaggle credentials or the ~1 GB real dataset.

Usage (from repo root):
    .venv/bin/python .claude/skills/run-rba-lstm/driver.py [--workdir artifacts/smoke] [--epochs 5]

Exits 0 only if all artifacts are produced and evaluate reports the ATO block.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

import numpy as np
import polars as pl

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(REPO, "src")

SCHEMA_COLS = [
    "index", "Login Timestamp", "User ID", "IP Address", "Country", "Region",
    "City", "ASN", "Browser Name and Version", "OS Name and Version",
    "Device Type", "User Agent String", "Login Successful",
    "Round-Trip Time [ms]", "Is Attack IP", "Is Account Takeover",
]


def make_synthetic_parquet(path: str, n_normal: int = 580, n_ato: int = 20, seed: int = 42):
    """Normal login history + an ATO burst at the end (new country/IP/ASN/device, failures)."""
    rng = np.random.default_rng(seed)
    n = n_normal + n_ato
    t0 = datetime(2024, 1, 1)
    # monotonic timestamps: normal logins days apart, ATO burst minutes apart (triggers fast_country_switch)
    gaps = rng.integers(3600, 86400, size=n)
    gaps[n_normal:] = rng.integers(60, 1800, size=n_ato)
    times = np.cumsum(gaps)
    rows = []
    for i in range(n):
        ato = i >= n_normal
        ts = t0 + timedelta(seconds=int(times[i]))
        country, city, asn = ("Russia", "Moscow", 48666) if ato else ("Turkey", "Istanbul", 9121)
        ip = f"185.29.{rng.integers(0,255)}.{rng.integers(1,254)}" if ato else f"10.0.{rng.integers(0,5)}.{rng.integers(1,254)}"
        device = "Android Phone" if ato else rng.choice(["Windows Desktop", "iPhone"])
        ok = 0 if (ato and (i - n_normal) % 3 != 2) else 1  # failures during ATO probe, then success
        rows.append({
            "index": i,
            "Login Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S.%f"),
            "User ID": 1001,
            "IP Address": ip,
            "Country": country,
            "Region": "-",
            "City": city,
            "ASN": asn,
            "Browser Name and Version": "Chrome 120.0" if ato else "Firefox 121.0",
            "OS Name and Version": "Android 14" if ato else rng.choice(["Windows 11", "iOS 17"]),
            "Device Type": device,
            "User Agent String": f"UA-{ato}-{device}",
            "Login Successful": int(ok),
            "Round-Trip Time [ms]": float(rng.integers(20, 400)),
            "Is Attack IP": int(ato),
            "Is Account Takeover": int(ato),
        })
    df = pl.DataFrame(rows).select(SCHEMA_COLS)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.write_parquet(path)
    print(f"[driver] synthetic parquet: {path} ({n} rows, ATO from row {n_normal})")


def run(cmd, env=None):
    print(f"[driver] $ {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=REPO, env=env)
    if r.returncode != 0:
        sys.exit(f"[driver] FAILED ({r.returncode}): {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=os.path.join("artifacts", "smoke"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    py = sys.executable
    wd = args.workdir if os.path.isabs(args.workdir) else os.path.join(REPO, args.workdir)
    data_dir, model_dir = os.path.join(wd, "processed"), os.path.join(wd, "model")
    parquet = os.path.join(wd, "user_synthetic.parquet")
    plot = os.path.join(wd, "anomaly_scores.png")

    make_synthetic_parquet(parquet)

    run([py, os.path.join(SRC, "preprocess.py"), "--input-parquet", parquet,
         "--output-dir", data_dir])
    run([py, os.path.join(SRC, "train.py"), "--data-dir", data_dir, "--output-dir", model_dir,
         "--epochs", str(args.epochs), "--device", args.device])
    env = dict(os.environ, MPLBACKEND="Agg")  # headless: never open a plot window
    out = subprocess.run([py, os.path.join(SRC, "evaluate.py"), "--data-dir", data_dir,
                          "--model-dir", model_dir, "--plot-path", plot, "--no-show"],
                         cwd=REPO, env=env, capture_output=True, text=True)
    print(out.stdout, end="")
    if out.returncode != 0:
        print(out.stderr, end="")
        sys.exit(f"[driver] FAILED ({out.returncode}): evaluate.py")

    expected = [os.path.join(data_dir, f) for f in ("train.pt", "val.pt", "test.pt", "meta.json", "scaler.pkl")]
    expected += [os.path.join(model_dir, f) for f in ("best_model.pt", "val_errors.npy", "model_config.json")]
    expected += [plot]
    missing = [p for p in expected if not os.path.exists(p)]
    assert not missing, f"missing artifacts: {missing}"
    assert "ATO TESPİT SONUÇLARI" in out.stdout, "evaluate did not report ATO results"
    assert "Eşiği Geçti mi?         : Evet" in out.stdout, "ATO window not above threshold"
    assert os.path.getsize(plot) > 10_000, "plot looks blank"
    cfg = json.load(open(os.path.join(model_dir, "model_config.json")))
    assert cfg["best_val_loss"] == cfg["best_val_loss"], "NaN val loss"  # not NaN

    print(f"[driver] OK - all stages passed. Artifacts in {wd}")
    print(f"[driver]   plot: {plot}")


if __name__ == "__main__":
    main()
