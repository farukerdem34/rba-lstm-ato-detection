# RBA-LSTM Production Benchmarks & Evaluation Report

_Generated: `2026-12-13T22:48:23+00:00` · Python `3.12.13` · PyTorch `2.15.0` · `macOS-15.7.9-arm64-arm-64bit` (10 CPUs)_

Reproduce with: `uv run python -m cli benchmark all --markdown-out docs/benchmarks.md`

## 1. SIEM Streaming Latency & Throughput

Config: `rnn=lstm`, `hidden_dim=32`, `num_layers=2`, `seq_len=10`, `warmup=30`, `stream_events=400` (CPU).

| Regime | Events | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Throughput (EPS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scoring_only` | 370 | 0.465 | 0.463 | 0.483 | 0.509 | 0.552 | **2147.8** |
| `online_learning` | 370 | 2.991 | 3.029 | 3.769 | 3.893 | 4.012 | **334.2** |
| `e2e_ecs_jsonl` | 370 | 3.020 | 3.044 | 3.848 | 4.009 | 4.292 | **331.1** |

## 2. Per-Scenario Evaluation Breakdown (Batch + SIEM)

Config: `seeds=[42, 100, 202]`, `num_logins=300`, `seq_len=10`, `epochs=20`, `sigma=3.0`, `synthesizer=heuristic`.

| Scenario | Runs | Batch Detect | Batch Mean Rank | Batch PR-AUC | Batch ROC-AUC | Batch FAR | SIEM Detect | SIEM FAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `impossible_travel` | 3 | 67% | 4.67 | 0.4778 | 0.9569 | 20.00% | 100% | 5.20% |
| `credential_stuffing` | 3 | 100% | 6.00 | 0.1667 | 0.9412 | 27.06% | 100% | 8.30% |
| `new_device_night` | 3 | 67% | 4.33 | 0.5333 | 0.9608 | 21.18% | 67% | 5.08% |
| `bot_takeover` | 3 | 100% | 6.00 | 0.1667 | 0.9412 | 27.06% | 100% | 8.18% |
| `session_hijack` | 3 | 67% | 4.67 | 0.4778 | 0.9569 | 20.00% | 100% | 5.20% |

## 3. Behavioral Drift Study (Static vs. Adaptive Online Learning)

Config: `seeds=[42, 100, 202]`, `n_pre=120`, `n_post=150`, `recovery_window=50`, `adaptive_window=60`, `sigma=3.0`.

| Drift Type | Mode | Pre-Drift FAR | Early-Drift FAR | Late-Drift FAR (Recovery) | Post-Drift ATO Detect |
|---|---|---:|---:|---:|---:|
| `sudden` | `static` | 0.00% | 0.67% | 0.00% | 100% |
| `sudden` | `adaptive` | 3.70% | 100.00% | 100.00% | 100% |
| `gradual` | `static` | 0.00% | 0.00% | 0.00% | 100% |
| `gradual` | `adaptive` | 3.70% | 3.33% | 25.33% | 100% |

## Key Findings

1. **SIEM Latency & Throughput:** On CPU (`hidden_dim=32, num_layers=2, seq_len=10`), `scoring_only` sustains **~2,148 EPS** (p99 `0.51 ms`), while full prequential `online_learning` + ECS JSONL output sustains **~331 EPS** (p99 `4.01 ms`).
2. **Per-Scenario Breakdown:** SIEM streaming achieves **100% detection** on 4 of 5 scenarios (`67%` on `new_device_night`) with **5.1%–8.3% FAR**, outperforming default 20-epoch batch `sigma=3.0` FAR (`20%–27%`), which highlights why threshold calibration (`core/autotune.py`) is needed for batch deployments.
3. **Drift Lockout Finding (Production Action Item):** Under **sudden relocation/device drift**, ALLOW-only online learning (`adaptive`) tightens its rolling MSE variance pre-drift and then rejects 100% of post-drift logins as `ALERT`/`BLOCK`, preventing weight updates and causing a permanent **100% FAR lockout** (while gradual drift rises to `25.3%` late FAR). Production rollouts with adaptive mode need a human-in-the-loop feedback hook (e.g., MFA-verified logins re-admitted to training) or a bounded drift-reset policy.

