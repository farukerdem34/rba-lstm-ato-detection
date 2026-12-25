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
3. **Drift Lockout Finding (Production Action Item):** Under **sudden relocation/device drift**, ALLOW-only online learning (`adaptive`) tightens its rolling MSE variance pre-drift and then rejects 100% of post-drift logins as `ALERT`/`BLOCK`, preventing weight updates and causing a permanent **100% FAR lockout** (while gradual drift rises to `25.3%` late FAR). Production rollouts with adaptive mode need a human-in-the-loop feedback hook (e.g., MFA-verified logins re-admitted to training) or a bounded drift-reset policy. *(Update: subsequently addressed via `UndoableChangePointDetector`, `POST /feedback`, and the persistence `z_score` CV/anchor fix — see `docs/siem-streaming.md`.)*

## 4. Multi-User 10K Soak, Memory & SQLite Checkpoint I/O Benchmark

_Measured: `2026-12-23` · Python `3.12.13` · PyTorch `2.15.0` · `macOS-15.7.9-arm64-arm-64bit` (10 CPUs, 16.0 GiB RAM) · Profile: `ecs_auth` (`hidden_dim=16`, `num_layers=1`, `seq_len=8`, `warmup_events=15`, `rnn=lstm`)_

Reproduce with:

```bash
# Regime A: 10K LRU Working-Set (Zipf traffic, 1K resident, SQLite eviction/reload)
uv run rba-lstm benchmark soak \
  --num-users 10000 --total-events 30000 --max-active-users 1000 \
  --distribution zipf --zipf-alpha 1.2 \
  --hidden-dim 16 --num-layers 1 --seq-len 8 --warmup-events 15 \
  --duplicate-rate 0.01 --out-of-order-rate 0.01 \
  --feedback-interval 500 --checkpoint-interval 10000 --parity-sample-size 100

# Regime B1: 10K Full Residency (Warmup phase, true RSS w/ --no-tracemalloc)
uv run rba-lstm benchmark soak \
  --num-users 10000 --events-per-user 2 --max-active-users 10000 \
  --distribution uniform --duplicate-rate 0 --out-of-order-rate 0 \
  --feedback-interval 0 --parity-sample-size 100 --no-tracemalloc

# Regime B2: 1K Full Residency (MONITORING phase, live LSTM + Adam state)
uv run rba-lstm benchmark soak \
  --num-users 1000 --events-per-user 18 --max-active-users 1000 \
  --distribution uniform --duplicate-rate 0 --out-of-order-rate 0 \
  --feedback-interval 0 --parity-sample-size 50 --no-tracemalloc
```

### 4.1 Regime Summary

| Regime | Active / Total Users | Events | Overall EPS | p50 / p95 / p99 (ms) | Peak RSS (MiB) | Disk Total (MiB) | Restart Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **A: LRU Working-Set (Zipf, before fix)** | 1,000 / 10,000 | 30,000 | 126.60 | 3.10 / 6.85 / 83.79 | 1,015.06 | 270.42 | **PASS** (100/100) |
| **A: LRU Working-Set (Zipf, `save_many`)** | 1,000 / 10,000 | 30,000 | 126.27 | 3.17 / 6.73 / 82.88 | 1,112.92* | 353.92 | **PASS** (100/100) |
| **B1: Full Residency (WARMUP)** | 10,000 / 10,000 | 20,000 | 930.41 | 0.25 / 0.30 / 0.53 | 788.94 | 163.88 | **PASS** (100/100) |
| **B2: Full Residency (MONITORING)** | 1,000 / 1,000 | 18,000 | 283.76 | 0.06 / 2.86 / 66.82† | 875.61 | 228.45 | **PASS** (50/50) |

_\*Unchunked `save_many()` buffered all 1,000 serialized payloads in RAM; `DetectorManager.flush_all(batch_size=128)` now chunks transactions to keep checkpoint memory flat._
_\†In Regime B2, `steady_state_resident` (post-warmup) alone sustains **462.94 EPS** (`p50=2.05 ms`, `p95=2.74 ms`, `p99=3.42 ms`); the overall `p99=66.82 ms` reflects one-time warmup-to-monitoring transitions._

### 4.2 SQLite `StateStore` I/O — Before vs. After `save_many()`

In Regime A (`9,924` unique users, `12,029` LRU evictions, `16,052` saves, `13,029` loads, `326/326` duplicates detected, `194/194` out-of-order events detected, `23/60` feedback calls succeeded):

| Metric | Before (per-row autocommit) | After (`save_many` single txn) | Change |
|---|---:|---:|---:|
| Save p50 / p95 / **p99** (ms) | 0.030 / 0.194 / **2.232** | 0.031 / 0.462 / **0.462** | **4.8× faster p99** |
| Load p50 / **p95** / p99 (ms) | 0.006 / **0.341** / 0.973 | 0.006 / **0.039** / 0.349 | **8.7× faster p95** |
| Final `flush_all()` (1,000 users) | 6,447.6 ms | 6,426.9 ms | Dominated by `save_state()` CPU |
| Final `flush_all()` (10,000 WARMUP users) | — | **1,682.2 ms** | `p99 = 0.086 ms/row` |
| Post-saturation slope (MiB / 1k events) | 3.6419 (`bounded=True`) | 3.6421 (`bounded=True`) | Flat |

### 4.3 Key Bottleneck Findings

1. **One-Time PyTorch Lazy Import (`+66.5 MiB`):** On the first user transition from `WARMUP` to `MONITORING` (initializing `torch.optim.Adam`), PyTorch 2.15 lazily imports `torch._dynamo` / `torch.distributed.tensor` (~66.5 MiB one-time process overhead). Fixed baseline RSS before user scaling is **~400–440 MiB**.
2. **Hot-User `save_state()` Payload Skew:** In Zipf Regime A, median serialized payload is **14.8 KiB** (`p95 = 19.1 KiB`), but `p99` jumps to **361 KiB** and **max hits 17.5 MiB** for the hottest user. Two causes:
   - `_event_records` retains up to `max_event_history=2000` full `(seq_len, n_features)` window copies per user (~4.3 KiB/event in `torch.save`).
   - During change-point probation (`in_probation=True`), `cp_snapshot_b64` embeds a base64-encoded full snapshot inside `state_json` (doubling payload size). `StreamingDetector` now clears `self._cp_snapshot_bytes = None` before capturing a new snapshot to prevent any recursive nesting.
3. **Why `flush_all()` is CPU-bound on Hot Users:** With `10,000` lightweight warmup users, `save_many()` flushes in **1.68 s**. With `1,000` Zipf users containing multi-megabyte hot histories, `flush_all()` takes **6.43 s** because `torch.save` zipfile serialization dominates SQLite write time.

### 4.4 v1.0 Single-Node Sizing Recommendations & P2.3 Triggers

| Deployment Tier | Container RAM | Recommended `max_active_users` (`h=16, L=1`) | Expected SQLite Disk (10K users) |
|---|---:|---:|---:|
| Small / Dev | 2 GiB | **1,500 – 2,000** | ~0.25 – 0.40 GiB |
| Standard Single-Node | 4 GiB | **4,000 – 6,000** | ~0.40 – 1.0 GiB |
| Large Single-Node | 8 GiB | **10,000** (headroom for Zipf hot users) | ~1.0 – 2.5 GiB |

**Memory formula (approximate):** `RSS ≈ 440 MiB (base + torch._dynamo) + 35 KiB × warmup_users + 475 KiB × monitoring_users` (plus extra headroom if hot users accumulate `max_event_history=2000` events).

**P2.3 Redis / Kafka Scaling Triggers:**
- Migrate `StateStore` from SQLite to **Redis** when you need **multi-replica horizontal scaling** (shared state across worker pods), sustained fleet throughput exceeds **~125–150 EPS under heavy LRU churn**, or single-file WAL checkpoint contention pushes reload `p99` past your SLO.
- Before scaling long-lived hot users past a few thousand events each, consider lowering `max_event_history` or dropping redundant `(seq_len, n_features)` window copies in `core/siem/_state_codec.py`.

