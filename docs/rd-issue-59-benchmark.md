# R&D Benchmark Report — Issue #59

**Scope:** Opt-in evaluation of categorical reconstruction heads (`use_cat_heads`), encoder-decoder state transfer (`transfer_encoder_state`), K-fold out-of-fold (OOF) Mahalanobis residual calibration (`oof_mahalanobis_folds`), and `TimeDecayedStats` integration in `StreamingDetector` (`use_time_decayed_stats`).

All features are gated behind opt-in flags defaulting to `False` / `0` so production defaults and checkpoint compatibility remain unchanged.

## Experimental Setup

- **Seeds:** `42`, `43`, `44` (3 independent runs, CPU, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`).
- **Batch synthetic dataset:** 120 train windows (normal), 45 validation windows (normal), 80 test windows (79 normal + 1 correlated ATO event with numeric shift and rare categorical jump). `seq_len=6`, 5 numeric features, 2 categorical features (`cat_dims=[6, 4]`), `hidden_dim=12`, `num_layers=1`, `dropout=0.0`, `batch_size=16`, `epochs=12`, `lr=5e-3`, `patience=6`, threshold `sigma=3.0`.
- **Streaming synthetic scenario:** 60 sequential events via `StreamingDetector.from_cold_start` (`seq_len=4`, `warmup_events=18`, `hidden_dim=8`, `num_layers=1`, `decay_half_life_sec=3600.0`), mild IP change at event 32, and 1 injected ATO event at event 48.
- **Metrics:** `ATO Rank`, `PR-AUC`, `ROC-AUC`, `FAR` (standalone `Accuracy` is never reported).
- **Total elapsed runtime:** `2.30s`.

## Batch Results (Mean Across 3 Seeds)

| Variant | ATO Rank (per seed) | PR-AUC | ROC-AUC | FAR (`sigma=3.0`) |
| --- | --- | --- | --- | --- |
| `baseline` (MSE) | 1.00 (`[1, 1, 1]`) | 1.0000 | 1.0000 | 0.1055 |
| `transfer_encoder_state=True` (MSE) | 1.67 (`[3, 1, 1]`) | 0.7778 | 0.9916 | 0.0506 |
| `use_cat_heads=True` (MSE) | 1.33 (`[2, 1, 1]`) | 0.8333 | 0.9958 | 0.0928 |
| `baseline` (Mahalanobis, in-sample) | 1.33 (`[2, 1, 1]`) | 0.8333 | 0.9958 | 0.0802 |
| `oof_mahalanobis_folds=3` (Mahalanobis) | 1.33 (`[2, 1, 1]`) | 0.8333 | 0.9958 | 0.0338 |

## Streaming Results (Mean Across 3 Seeds)

| Variant | ATO Rank (per seed) | PR-AUC | ROC-AUC | FAR |
| --- | --- | --- | --- | --- |
| `streaming_baseline` (`use_time_decayed_stats=False`) | 1.00 (`[1, 1, 1]`) | 1.0000 | 1.0000 | 0.6585 |
| `streaming_tds` (`use_time_decayed_stats=True`, `hl=3600s`) | 1.00 (`[1, 1, 1]`) | 1.0000 | 1.0000 | 0.6585 |

## Findings & Recommendation

1. **`oof_mahalanobis_folds=3`** is the clearest calibration win in this synthetic study: it keeps ranking identical to in-sample Mahalanobis (`ATO Rank=1.33`, `PR-AUC=0.8333`, `ROC-AUC=0.9958`) while cutting **FAR by 58%** (`0.0802` → `0.0338`) by removing in-sample shrinkage bias from validation distances.
2. **`transfer_encoder_state=True`** reduced `FAR` (`0.1055` → `0.0506`) on MSE scoring, but lowered `ATO Rank` (`1.00` → `1.67`) and `PR-AUC` (`1.0000` → `0.7778`) on one seed. Keep opt-in until validated on full real RBA splits.
3. **`use_cat_heads=True`** adds per-feature cross-entropy reconstruction heads without changing default `state_dict` keys when disabled. On this small synthetic task it reduced `FAR` slightly (`0.1055` → `0.0928`) with slightly weaker `ATO Rank` (`1.33`).
4. **`use_time_decayed_stats=True`** integrates `TimeDecayedStats` cleanly into adaptive thresholding and checkpoint round-trips, matching baseline metrics on the 60-event synthetic stream. Longer-horizon drift evaluation is recommended before enabling by default.
5. **Decision:** Keep all flags **opt-in** with unchanged production defaults (`False` / `0`).
