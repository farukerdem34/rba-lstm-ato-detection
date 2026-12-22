# Roadmap

Planned features, known limitations, and version targets for RBA-LSTM.

---

## Version History

### v0.1.0 (Current)

**Released:** Initial public release

- LSTM/GRU Autoencoder for single-entity anomaly detection
- Causal feature engineering with zero data leakage
- Chronological train/val/test splitting
- 4-tier decision engine (ALLOW / MFA / ALERT / BLOCK)
- Real-time SIEM streaming with prequential online learning
- ECS and Splunk HEC output formats
- Streamlit interactive dashboard (bilingual EN/TR)
- SDV-powered synthetic data generation
- ELK integration scripts and quickstart guide

---

## Planned Releases

### v0.2.0 — Model & Scoring Enhancements

**Target:** Q1 2026
**Focus:** Better anomaly scoring, training stability, and interpretability

#### Planned Features

1. **Mahalanobis Distance Scoring**
   - Multi-variate Gaussian fitting on validation reconstruction errors
   - `--scoring-mode mse|mahalanobis` option
   - Accounts for feature correlations (not just scalar MSE)

2. **Training Stability**
   - Gradient clipping (`--grad-clip`)
   - `ReduceLROnPlateau` learning rate scheduler
   - Better convergence on deep LSTM stacks

3. **Per-Feature Explainability**
   - Top-3 feature contribution to anomaly score
   - Human-readable reason templates (EN/TR)
   - Streamlit visualization of feature importance

4. **Time-Window Velocity Features**
   - `login_count_1h`, `login_count_24h`
   - `failed_count_1h`, `failed_count_24h`
   - `distinct_ip_24h`, `distinct_country_24h`
   - Strictly causal (past-looking only)

5. **Percentile Score Normalization**
   - Map raw MSE to [0, 1] percentile rank
   - Comparable across users and models

#### Known Limitations (v0.2.0 Scope)

- Still single-entity only (no multi-user modeling)
- No real-time HTTP API (batch + SIEM streaming only)
- Cold-start users (<30 logins) may overfit

---

### v0.3.0 — Operational Maturity

**Target:** Q2 2026
**Focus:** Production readiness, experiment tracking, and user feedback

#### Planned Features

1. **Experiment Registry**
   - `artifacts/experiments.jsonl` logs every training run
   - Track hyperparameters, metrics, model version
   - Lightweight MLflow alternative (no external dependencies)

2. **Champion/Challenger Promotion Gate**
   - `--promote-only-if-better` flag
   - Compare new model vs. current champion on validation loss
   - Prevents regression from accidental bad training runs

3. **Analyst Feedback Loop**
   - Streamlit UI: mark alerts as "True Positive" / "False Positive"
   - Track false positive rate over time
   - Auto-suggest retraining when FP rate exceeds threshold

4. **Cold-Start Detection & Fallback**
   - Detect users with insufficient history (< 3× seq_len)
   - Fall back to rule-based scoring (no LSTM)
   - Streamlit warning: "Insufficient history — cold-start mode"

5. **GRU Backbone Option**
   - `--rnn-type lstm|gru` in training
   - ~25% fewer parameters, faster on small datasets
   - Reduces overfitting on limited data

6. **Denoising Autoencoder Training**
   - Inject Gaussian noise during training (`--noise-std`)
   - Forces model to learn robust features
   - Reduces identity function memorization

#### Known Limitations (v0.3.0 Scope)

- Still no real-time scoring API
- Feedback loop is manual (no automatic retraining)
- Limited to Kaggle RBA dataset schema (or compatible profiles)

---

### v1.0.0 — Production Deployment

**Target:** Q3-Q4 2026
**Focus:** Multi-entity support, real-time API, and production hardening

#### Planned Features

1. **Multi-Entity Modeling**
   - Shared encoder with per-entity adapters
   - Transfer learning across users
   - Archetype-based baselines (mobile-heavy vs desktop-heavy users)

2. **Real-Time Scoring API (FastAPI)**
   - `POST /score` — Score a single login event
   - `POST /feedback` — Record analyst decisions
   - Lifespan hook for model preloading
   - OpenAPI documentation

3. **Dual-Model Score Fusion**
   - LSTM Autoencoder (reconstruction) + LSTM Predictor (forecasting)
   - Weighted fusion: `fused = (1 - w) * ae_pct + w * pred_pct`
   - Better detection of novel attack patterns

4. **Drift Detection & Auto-Retraining**
   - Monitor reconstruction error distribution over time
   - Detect concept drift (sudden or gradual)
   - Trigger automatic retraining on drift

5. **Advanced SIEM Integration**
   - Bidirectional feedback (SIEM → rba_lstm)
   - Automatic case creation on BLOCK decisions
   - Kibana dashboard templates

6. **Production Hardening**
   - Comprehensive test suite (>90% coverage)
   - Performance benchmarks on cloud hardware (AWS, GCP)
   - Docker image for deployment
   - Kubernetes Helm chart

#### Known Limitations (v1.0.0 Scope)

- Requires significant infrastructure (model registry, feature store)
- Multi-entity modeling needs large training dataset
- Real-time API adds latency (network + inference)

---

## Known Limitations (Current)

### 1. Single-Entity Only

**Issue:** The project models one user at a time. No shared knowledge across users.

**Impact:** Cannot detect coordinated attacks (e.g., credential stuffing across multiple accounts).

**Workaround:** Run separate models per user (computationally expensive).

**Fix:** v1.0.0 multi-entity modeling.

---

### 2. No Real-Time HTTP API

**Issue:** Only batch CLI and SIEM streaming are supported. No way to score a single login event via REST API.

**Impact:** Cannot integrate directly with IAM/IdP for real-time authentication decisions.

**Workaround:** Use SIEM streaming as a proxy (events → SIEM → alerts).

**Fix:** v1.0.0 FastAPI endpoint.

---

### 3. Cold-Start Users

**Issue:** Users with < 30 logins cannot be modeled effectively (LSTM needs sequential history).

**Impact:** New users are either skipped or overfit.

**Workaround:** Use rule-based heuristics for new users (not implemented yet).

**Fix:** v0.3.0 cold-start detection + fallback.

---

### 4. No Concept Drift Handling

**Issue:** Model is static after training. Does not adapt to changing user behavior over time.

**Impact:** Legitimate behavior changes (new job, new device) may trigger false alarms.

**Workaround:** Periodically retrain the model (manual process).

**Fix:** v0.3.0 analyst feedback loop; v1.0.0 auto-retraining.

---

### 5. Limited to Kaggle Dataset Schema

**Issue:** Preprocessing assumes specific column names (`Login Timestamp`, `User ID`, `IP Address`, etc.).

**Impact:** Cannot use arbitrary datasets without manual mapping.

**Workaround:** Use `DatasetProfile` to map columns (see [Dataset Profiles](dataset-profiles.md)).

**Fix:** v0.1.0 already has `AutoProfiler` for automatic schema inference.

---

### 6. No Multi-Class Anomaly Types

**Issue:** Model detects "anomalous" vs "normal" but does not classify the attack type (ATO, credential stuffing, session hijack, etc.).

**Impact:** SOC analysts must manually investigate the attack type.

**Workaround:** Use synthetic scenarios to train separate models per attack type.

**Fix:** Future work (post-v1.0.0).

---

### 7. Scalar MSE Scoring

**Issue:** Reconstruction error is reduced to a single number (mean across all features).

**Impact:** Loses information about which features contributed to the anomaly.

**Workaround:** Use per-feature error inspection (manual, not automated).

**Fix:** v0.2.0 Mahalanobis distance + per-feature explainability.

---

### 8. No Experiment Tracking

**Issue:** Each training run overwrites `artifacts/model/`. No history of past experiments.

**Impact:** Cannot compare models or reproduce previous results.

**Workaround:** Manually copy `artifacts/model/` to a backup directory before retraining.

**Fix:** v0.3.0 experiment registry.

---

## Contributing to the Roadmap

Want to help with any of these features? See [CONTRIBUTION.md](../CONTRIBUTION.md) for guidelines.

**High-priority areas:**
- v0.2.0 Mahalanobis scoring
- v0.2.0 Per-feature explainability
- v0.3.0 Analyst feedback loop
- v1.0.0 Real-time API

**Good first issues:**
- Documentation improvements
- Test coverage
- Benchmark scripts for different hardware

---

## Feature Requests

Have an idea not on this roadmap? [Open an issue](https://github.com/farukerdem34/rba-lstm-ato-detection/issues) with the `enhancement` label.
