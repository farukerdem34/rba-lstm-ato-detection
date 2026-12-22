# Glossary

Quick reference for key terms used throughout the RBA-LSTM documentation and codebase.

## Core Concepts

**Account Takeover (ATO)**
: Unauthorized access to a user's account, typically through stolen credentials. This project detects ATO attempts by identifying anomalous login patterns.

**Anomaly Detection**
: Identifying data points, events, or patterns that deviate significantly from the norm. In this project, used to detect suspicious login behavior.

**Autoencoder**
: A neural network trained to reconstruct its input. Anomalies are detected when the reconstruction error is unusually high, indicating the model hasn't learned that pattern.

**Batch Evaluation**
: Traditional ML workflow where a model is trained on a fixed dataset and evaluated on a separate test set. Contrasts with online/streaming learning.

**Behavioral Biometrics**
: Authentication based on patterns in user behavior (login times, locations, devices) rather than static credentials.

**Causal Features**
: Features engineered using only past information at each timestamp. Prevents data leakage where future information contaminates predictions.

**Chronological Splitting**
: Dividing data into train/validation/test sets by time order (not randomly). Ensures the model is evaluated on its ability to predict the future from the past.

**Data Leakage**
: When information from outside the training period (future data, labels) accidentally influences the model, causing overoptimistic performance estimates.

**Entity**
: A distinct user, account, or system being monitored. This project focuses on single-entity anomaly detection.

**False Alarm Rate (FAR)**
: The percentage of normal events incorrectly flagged as anomalies. Critical for production systems where too many false alarms cause alert fatigue.

**Feature Engineering**
: Creating new input variables from raw data. Example: extracting hour-of-day from a timestamp, or computing rolling averages.

**Label**
: Ground truth indicator (e.g., `Is Account Takeover = 1`). Used for evaluation but never as model input in unsupervised/semi-supervised learning.

**Online Learning**
: Model updates incrementally as new data arrives, adapting to concept drift. Contrasts with batch learning where the model is static after training.

**Prequential Learning**
: Progressive validation method where the model predicts the next event, then learns from it. "Predictive sequential" evaluation.

**Reconstruction Error**
: Difference between input and output of an autoencoder. High error = anomaly. Typically measured as MSE (Mean Squared Error).

**Semi-Supervised Learning**
: Training primarily on unlabeled normal data, with optional labeled anomalies for evaluation. This project's primary approach.

**Sequential Data**
: Data points ordered by time where order matters (e.g., login sequences). LSTM/GRU networks excel at modeling sequential patterns.

**Sigma Threshold**
: Anomaly threshold set as mean + k×standard deviation of validation reconstruction errors. Higher sigma = fewer alerts but more missed anomalies.

**Sliding Window**
: Fixed-size window that moves through sequential data. Example: window of 10 consecutive logins used as one model input.

**Stream Processing**
: Processing data events one at a time in real-time, as opposed to batch processing where data is collected and processed together.

**Unsupervised Learning**
: Learning patterns from data without labeled examples. The model discovers what "normal" looks like without being told what anomalies are.

## Architecture Terms

**Decoder**
: Part of autoencoder that reconstructs input from compressed representation. Learned reconstruction reveals anomalies.

**Encoder**
: Part of autoencoder that compresses input into a lower-dimensional latent representation. Forces the model to learn essential patterns.

**Entity Embeddings**
: Learned dense vector representations for categorical variables (e.g., country, device). Capture semantic relationships between categories.

**GRU (Gated Recurrent Unit)**
: Simplified variant of LSTM with fewer gates. Faster training, similar performance on many tasks.

**Hidden Dimension**
: Size of the LSTM's internal state vector. Larger = more capacity but risk of overfitting. Typical range: 16–128.

**LSTM (Long Short-Term Memory)**
: Recurrent neural network architecture that handles long-range dependencies via gates (forget, input, output). Core model in this project.

**Loss Function**
: Measures how far model predictions are from targets. Autoencoders typically use MSE (Mean Squared Error) for reconstruction.

**Optimizer**
: Algorithm that adjusts model weights to minimize loss. This project uses Adam optimizer.

**Recurrent Neural Network (RNN)**
: Neural network with loops allowing information to persist. Processes sequential data by maintaining hidden state across time steps.

**Temperature Scaling**
: Post-hoc calibration method that adjusts model confidence. Prevents overconfident predictions.

## Feature Engineering Terms

**Binning**
: Converting continuous values into discrete buckets (e.g., hour-of-day into "morning", "afternoon", "night").

**Circular Encoding**
: Encoding periodic values (hour, day-of-week) using sine/cosine to preserve continuity (23:59 is close to 00:00).

**Cumulative Count**
: Running count of occurrences up to current timestamp. Strictly causal (past-looking only).

**Dirichlet-Multinomial**
: Statistical model for categorical data with overdispersion. Used for computing "surprisal" of categorical features.

**Lag Features**
: Values from previous time steps used as inputs. Example: login distance from 2 events ago.

**Log Transform**
: Applying log(x+1) to skewed features to reduce the effect of extreme values.

**Mahalanobis Distance**
: Multi-dimensional distance metric accounting for feature correlations. Identifies outliers in feature space.

**Novelty Score**
: How "new" or "unusual" a categorical value is (e.g., first time seeing this IP).

**One-Hot Encoding**
: Converting categorical variable into binary vector with one bit per category. Memory-inefficient for high-cardinality categories.

**Rolling Window Statistics**
: Statistics (mean, std, count) computed over a sliding window of recent events. Strictly causal in this project.

**Skewness**
: Asymmetry in data distribution. Highly skewed features often benefit from log transform.

**Von Mises Distribution**
: Circular analog of normal distribution. Used for modeling periodic features like time-of-day.

**Welford's Algorithm**
: Numerically stable online algorithm for computing running mean and variance. O(1) memory, updates incrementally.

**Z-Score**
: Number of standard deviations from the mean. Normalizes features to zero mean, unit variance.

## Evaluation Metrics

**Area Under Curve (AUC)**
: Overall model performance metric across all thresholds. 0.5 = random, 1.0 = perfect.

**Confusion Matrix**
: Table showing true positives, false positives, true negatives, false negatives. Foundation for most metrics.

**Precision**
: Of all positive predictions, what fraction are actually positive. High precision = low false positives.

**PR-AUC (Precision-Recall AUC)**
: AUC computed on precision-recall curve. Preferred over ROC-AUC for imbalanced datasets.

**Rank Metric**
: Position of the actual anomaly when events are sorted by anomaly score. Rank 1 = best.

**Recall (Sensitivity)**
: Of all actual positives, what fraction were detected. High recall = few missed anomalies.

**ROC-AUC (Receiver Operating Characteristic AUC)**
: AUC computed on ROC curve (TPR vs FPR). Common but can be misleading on imbalanced data.

**Threshold Calibration**
: Adjusting the anomaly threshold to balance detection rate vs false alarm rate. Critical for production deployment.

## SIEM & Streaming Terms

**Alert**
: Notification triggered when an anomaly exceeds the threshold. Sent to SIEM for analyst review.

**Concept Drift**
: Change in data distribution over time. Model trained on old data may miss new anomaly patterns.

**Cursor State**
: Saved position in event stream. Allows resuming processing after restart without reprocessing.

**ECS (Elastic Common Schema)**
: Standard field naming convention for Elasticsearch. Ensures compatibility across Elastic Stack.

**Elasticsearch**
: Distributed search and analytics engine. Used as SIEM backend for storing and querying alerts.

**HEC (HTTP Event Collector)**
: Splunk's REST API for ingesting events. Alternative to Elasticsearch for SIEM integration.

**Kibana**
: Visualization layer for Elasticsearch. Provides dashboards, alert management, and investigation tools.

**Prequential Online Learning**
: Progressive learning where model predicts then learns from each event. Adapts to drift in real-time.

**SIEM (Security Information and Event Management)**
: Platform for real-time security monitoring, threat detection, and incident response.

**SOC (Security Operations Center)**
: Team responsible for monitoring and responding to security alerts.

**Throughput (EPS)**
: Events Per Second the system can process. Critical for production SIEM integration.

## Project-Specific Terms

**Adaptive Pipeline Manager**
: Unified system managing dataset profiles, entity namespaces, and model versioning across the workflow.

**CustomRuleSpec**
: Declarative specification for domain-specific decision rules that augment ML scores.

**DatasetProfile**
: Schema definition describing a dataset's structure (timestamp, entity ID, features). Auto-profiled or manually defined.

**Decision Engine**
: Four-tier system (ALLOW / MFA / ALERT / BLOCK) combining ML scores with semantic rules.

**Entity Namespace**
: Isolated artifact directory per entity (e.g., `artifacts/datasets/my_dataset/entities/user_123/`).

**Explainability**
: Per-feature attribution showing why an event was flagged as anomalous. Bilingual EN/TR support.

**Pipeline Manager**
: Orchestrates extract → preprocess → train → evaluate workflow with artifact management.

**Score Normalizer**
: Maps raw anomaly scores to 0–100 range with calibrated percentiles.

**Session/Runner**
: SIEM streaming session that processes events and maintains detector state.

**Sigma Calibration**
: Automated threshold tuning using validation set reconstruction errors.

## Quick Reference Table

| Term | One-Liner |
|------|-----------|
| ATO | Unauthorized account access via stolen credentials |
| Autoencoder | Neural net that reconstructs input; high error = anomaly |
| Batch Learning | Train on fixed dataset, then evaluate |
| Causal Features | Only use past information, no future leakage |
| Chronological Split | Train/test split by time order, not random |
| Concept Drift | Data distribution changes over time |
| Data Leakage | Future info contaminates training |
| Decoder | Reconstructs compressed representation |
| Dirichlet-Multinomial | Stats model for categorical surprisal |
| Early Stopping | Halt training when validation loss stops improving |
| ECS | Elastic Common Schema for field naming |
| Encoder | Compresses input to latent space |
| Entity | User/account being monitored |
| Entity Embeddings | Learned vectors for categorical variables |
| FAR | False Alarm Rate |
| Feature Engineering | Creating input variables from raw data |
| GRU | Simplified LSTM variant |
| LSTM | RNN with gates for long sequences |
| Mahalanobis | Multi-dim distance accounting for correlations |
| Online Learning | Model updates incrementally as data arrives |
| Prequential | Predict-then-learn sequential evaluation |
| PR-AUC | Precision-Recall curve area |
| Reconstruction Error | Input vs output difference in autoencoder |
| ROC-AUC | ROC curve area |
| Rolling Window | Statistics over recent sliding window |
| Sigma Threshold | Mean + k×std of validation errors |
| SIEM | Security monitoring platform |
| Sliding Window | Fixed-size window moving through sequence |
| Von Mises | Circular normal distribution |
| Welford | Online mean/variance algorithm |
| Z-Score | Standard deviations from mean |

## Further Reading

- [ML Methodology](ml-methodology.md) — Deep dive into feature engineering and model architecture
- [SIEM Streaming](siem-streaming.md) — Real-time processing and online learning
- [Architecture](architecture.md) — Project structure and design principles
- [CLI Reference](cli-reference.md) — Command-line interface documentation
