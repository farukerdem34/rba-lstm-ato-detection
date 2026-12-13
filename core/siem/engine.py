"""Real-time prequential online-learning StreamingDetector and SIEMSimulationEngine."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, deque
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence, TextIO

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from core.decision import DecisionConfig, decide_window
from core.evaluate import compute_empirical_percentiles
from core.explain import explain_window
from core.model import LSTMAutoencoder
from core.preprocess import build_features, get_feature_columns, load_sorted_user_parquet
from core.train import _fit_mahalanobis_stats
from core.siem.adapters import (
    AlertSink,
    EventSource,
    InMemorySink,
    JsonlFileSink,
    ParquetReplaySource,
    SyntheticAttackFactory,
)
from core.siem.features import StreamFeatureState
from core.siem.schema import ANALYST_TAGS, LoginEvent, SIEMAlert

def preprocess_siem_stream(
    parquet_path: str,
    *,
    output_dir: str | None = None,
    seq_len: int = 10,
    warmup_events: int = 30,
    fail_window: int = 5,
    fast_switch_sec: int = 7200,
) -> dict:
    """Fit causal SIEM-only scaler & vocab on the initial warm-up prefix (no Model Studio dependency)."""
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if warmup_events < 2:
        raise ValueError(f"warmup_events must be >= 2, got {warmup_events}")

    raw_df = load_sorted_user_parquet(parquet_path)
    total_rows = raw_df.height
    if total_rows == 0:
        raise ValueError(f"Parquet file '{parquet_path}' has no rows.")

    user_id = (
        str(raw_df["User ID"][0])
        if "User ID" in raw_df.columns and total_rows > 0
        else Path(parquet_path).stem
    )

    df = build_features(raw_df, fail_window=fail_window, fast_switch_sec=fast_switch_sec)
    num_cols, cat_cols = get_feature_columns(df)

    effective_warmup = max(1, min(int(warmup_events), total_rows))
    warmup_df = df.slice(0, effective_warmup)

    scaler = StandardScaler()
    scaler.fit(warmup_df.select(num_cols).to_numpy().astype(np.float64))

    vocab: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        uniq = warmup_df[col].cast(pl.String).unique().sort().to_list()
        vocab[col] = {val: idx + 1 for idx, val in enumerate(uniq)}
    cat_dims = [len(vocab[col]) + 1 for col in cat_cols]

    siem_meta = {
        "input_parquet": os.path.abspath(parquet_path),
        "user_id": user_id,
        "total_rows": total_rows,
        "seq_len": int(seq_len),
        "warmup_events": effective_warmup,
        "fail_window": int(fail_window),
        "fast_switch_sec": int(fast_switch_sec),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cat_dims": cat_dims,
        "vocab": vocab,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "scaler_var": scaler.var_.tolist(),
    }

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "siem_meta.json"), "w", encoding="utf-8") as f:
            json.dump(siem_meta, f, indent=2)

    return siem_meta


def load_siem_meta(siem_dir: str) -> dict:
    """Load SIEM-only preprocessing metadata from ``siem_meta.json``."""
    with open(os.path.join(siem_dir, "siem_meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _scaler_from_meta(meta: dict) -> StandardScaler:
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(meta["scaler_mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(meta["scaler_scale"], dtype=np.float64)
    scaler.var_ = np.asarray(meta["scaler_var"], dtype=np.float64)
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler


class StreamingDetector:
    """Prequential online-learning RBA-LSTM detector that trains from scratch on incoming events."""

    def __init__(
        self,
        siem_meta: dict,
        *,
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = "lstm",
        lr: float = 0.005,
        seed: int = 42,
        sigma: float = 3.0,
        scoring_mode: str = "mse",
        decision_mode: str = "sigma",
        enable_rule_escalation: bool = True,
        adaptive_threshold: bool = True,
        adaptive_window: int = 100,
        replay_buffer_size: int = 64,
        batch_size: int = 8,
        warmup_grad_steps: int = 3,
        online_grad_steps: int = 1,
        feedback_grad_steps: int = 5,
        fn_margin_weight: float = 0.5,
        max_event_history: int = 2000,
    ) -> None:
        self.meta: dict = dict(siem_meta)
        self.num_cols: list[str] = list(self.meta["num_cols"])
        self.cat_cols: list[str] = list(self.meta["cat_cols"])
        self.cat_dims: list[int] = list(self.meta["cat_dims"])
        self.vocab: dict[str, dict[str, int]] = self.meta["vocab"]
        self.seq_len: int = int(self.meta.get("seq_len", 10))
        self.warmup_events: int = max(1, int(self.meta.get("warmup_events", 30)))
        self.fail_window: int = int(self.meta.get("fail_window", 5))
        self.fast_switch_sec: int = int(self.meta.get("fast_switch_sec", 7200))
        self.scaler = _scaler_from_meta(self.meta)

        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.rnn_type = str(rnn_type).lower()
        self.lr = float(lr)
        self.seed = int(seed)
        self.replay_buffer_size = max(8, int(replay_buffer_size))
        self.batch_size = max(1, int(batch_size))
        self.warmup_grad_steps = max(1, int(warmup_grad_steps))
        self.online_grad_steps = max(0, int(online_grad_steps))
        self.feedback_grad_steps = max(1, int(feedback_grad_steps))
        self.fn_margin_weight = max(0.0, float(fn_margin_weight))
        self.max_event_history = max(64, int(max_event_history))

        self.sigma: float = float(sigma)
        self.scoring_mode: str = "mse"
        self.decision_mode: str = "sigma"
        self.enable_rule_escalation: bool = bool(enable_rule_escalation)
        self.adaptive_threshold: bool = bool(adaptive_threshold)
        self.adaptive_window: int = max(10, int(adaptive_window))

        self._criterion = nn.MSELoss()
        self.feature_state = StreamFeatureState(
            fail_window=self.fail_window,
            fast_switch_sec=self.fast_switch_sec,
        )
        self._init_fresh_state()
        self.configure(
            sigma=sigma,
            scoring_mode=scoring_mode,
            decision_mode=decision_mode,
            enable_rule_escalation=enable_rule_escalation,
            adaptive_threshold=adaptive_threshold,
            adaptive_window=adaptive_window,
        )

    def _init_fresh_state(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.model = LSTMAutoencoder(
            num_dim=len(self.num_cols),
            cat_dims=self.cat_dims,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            rnn_type=self.rnn_type,
        )
        self.model.eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        self.feature_state.reset()
        self._window_num: deque[np.ndarray] = deque(maxlen=self.seq_len)
        self._window_cat: deque[np.ndarray] = deque(maxlen=self.seq_len)
        self._replay_windows: deque[tuple[int, np.ndarray, np.ndarray]] = deque(
            maxlen=self.replay_buffer_size
        )
        self._attack_windows: deque[tuple[int, np.ndarray, np.ndarray]] = deque(maxlen=64)
        self._event_records: dict[int, dict[str, Any]] = {}
        self._event_record_order: deque[int] = deque()
        self._feedback_tags: dict[int, str] = {}

        self._adaptive_mse_buffer: deque[float] = deque(maxlen=self.adaptive_window)
        self._adaptive_maha_buffer: deque[float] = deque(maxlen=self.adaptive_window)
        self._calibrated_mse_errors: np.ndarray = np.empty(0, dtype=np.float64)
        self._calibrated_maha_errors: np.ndarray = np.empty(0, dtype=np.float64)

        self._res_buffer: deque[np.ndarray] = deque(maxlen=max(64, self.adaptive_window))
        self._maha_mu: np.ndarray | None = None
        self._maha_precision: np.ndarray | None = None

        self._event_counter: int = 0
        self.train_steps: int = 0
        self.last_train_loss: float | None = None
        self._normal_updates_since_maha: int = 0
        self._last_timestamp: datetime | None = None
        self._country_counts: Counter[str] = Counter()

    @property
    def has_mahalanobis_stats(self) -> bool:
        return self._maha_mu is not None and self._maha_precision is not None

    @property
    def current_phase(self) -> str:
        return "WARMUP" if self._event_counter < self.warmup_events else "MONITORING"

    @property
    def _adaptive_buffer(self) -> deque[float]:
        if self.scoring_mode == "mahalanobis" and self._adaptive_maha_buffer:
            return self._adaptive_maha_buffer
        return self._adaptive_mse_buffer

    def _static_val_errors(self) -> np.ndarray:
        if self.scoring_mode == "mahalanobis" and len(self._calibrated_maha_errors) > 0:
            return self._calibrated_maha_errors
        if len(self._calibrated_mse_errors) > 0:
            return self._calibrated_mse_errors
        return np.asarray(self._adaptive_buffer, dtype=np.float64)

    def configure(
        self,
        *,
        sigma: float | None = None,
        scoring_mode: str | None = None,
        decision_mode: str | None = None,
        enable_rule_escalation: bool | None = None,
        adaptive_threshold: bool | None = None,
        adaptive_window: int | None = None,
    ) -> None:
        """Update scoring/decision parameters without resetting learned weights."""
        if sigma is not None:
            self.sigma = float(sigma)
        if scoring_mode is not None:
            mode = scoring_mode.lower()
            if mode not in ("mse", "mahalanobis"):
                raise ValueError(f"Unsupported scoring_mode: {scoring_mode!r}")
            self.scoring_mode = mode
        if decision_mode is not None:
            if decision_mode not in ("sigma", "percentile"):
                raise ValueError(f"Unsupported decision_mode: {decision_mode!r}")
            self.decision_mode = decision_mode
        if enable_rule_escalation is not None:
            self.enable_rule_escalation = bool(enable_rule_escalation)
        if adaptive_threshold is not None:
            self.adaptive_threshold = bool(adaptive_threshold)
        if adaptive_window is not None:
            new_win = max(10, int(adaptive_window))
            if new_win != self.adaptive_window:
                self.adaptive_window = new_win
                self._adaptive_mse_buffer = deque(self._adaptive_mse_buffer, maxlen=new_win)
                self._adaptive_maha_buffer = deque(self._adaptive_maha_buffer, maxlen=new_win)

    @property
    def active_val_errors(self) -> np.ndarray:
        buf = self._adaptive_buffer
        if self.adaptive_threshold and len(buf) >= 5:
            return np.asarray(buf, dtype=np.float64)
        static = self._static_val_errors()
        if len(static) >= 5:
            return static
        return np.asarray(buf, dtype=np.float64)

    @property
    def decision_config(self) -> DecisionConfig:
        return DecisionConfig.from_sigma(
            self.sigma,
            mode=self.decision_mode,
            enable_rule_escalation=self.enable_rule_escalation,
        )

    def _thresholds_for(self, val_errs: np.ndarray) -> dict[str, float]:
        if len(val_errs) == 0:
            return {"MFA": 0.0, "ALERT": 0.0, "BLOCK": 0.0}
        cfg = self.decision_config
        if cfg.mode == "percentile":
            return {
                "MFA": float(np.quantile(val_errs, cfg.pct_mfa)),
                "ALERT": float(np.quantile(val_errs, cfg.pct_alert)),
                "BLOCK": float(np.quantile(val_errs, cfg.pct_block)),
            }
        mean = float(np.mean(val_errs))
        std = float(np.std(val_errs))
        return {
            "MFA": mean + cfg.sigma_mfa * std,
            "ALERT": mean + cfg.sigma_alert * std,
            "BLOCK": mean + cfg.sigma_block * std,
        }

    @property
    def tier_thresholds(self) -> dict[str, float]:
        """Return active numeric score thresholds for MFA, ALERT, and BLOCK."""
        return self._thresholds_for(self.active_val_errors)

    @property
    def static_alert_threshold(self) -> float:
        """Return post-warmup calibrated ALERT threshold for adaptive drift comparison."""
        return self._thresholds_for(self._static_val_errors())["ALERT"]

    @property
    def last_timestamp(self) -> datetime:
        return self._last_timestamp or datetime.now(timezone.utc).replace(tzinfo=None)

    @property
    def home_country(self) -> str:
        if not self._country_counts:
            return "US"
        return self._country_counts.most_common(1)[0][0]

    def reset_state(self) -> None:
        """Reset stream state and re-initialize the model weights from scratch."""
        self._init_fresh_state()

    def _encode_event(self, event: LoginEvent) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
        raw_feats, cat_vals = self.feature_state.update_and_extract(event)
        raw_num = np.array([raw_feats[col] for col in self.num_cols], dtype=np.float64)
        scaled_num = self.scaler.transform(raw_num.reshape(1, -1))[0].astype(np.float32)
        cat_vec = np.array(
            [self.vocab[col].get(str(cat_vals[col]), 0) for col in self.cat_cols],
            dtype=np.int64,
        )
        self._last_timestamp = event.timestamp
        self._country_counts[event.country] += 1
        return raw_feats, raw_num, scaled_num, cat_vec

    def _update_mahalanobis_stats(self) -> None:
        if len(self._res_buffer) < 10:
            self._maha_mu = None
            self._maha_precision = None
            self._calibrated_maha_errors = np.empty(0, dtype=np.float64)
            return
        mat = np.stack(self._res_buffer, axis=0).astype(np.float64)
        stats = _fit_mahalanobis_stats(mat, reg_eps=1e-3)
        self._maha_mu = stats["mu"]
        self._maha_precision = stats["precision"]

        # Backfill Mahalanobis baseline on first activation so scores are never compared against MSE thresholds
        if not self._adaptive_maha_buffer:
            for d in stats["val_mahalanobis"]:
                if math.isfinite(float(d)):
                    self._adaptive_maha_buffer.append(float(d))
            if len(self._calibrated_maha_errors) == 0 and self._adaptive_maha_buffer:
                self._calibrated_maha_errors = np.asarray(self._adaptive_maha_buffer, dtype=np.float64)

    def _maha_distance(self, last_res: np.ndarray) -> float | None:
        if self._maha_mu is None or self._maha_precision is None:
            return None
        diff = last_res - self._maha_mu
        return float(max(0.0, float(diff @ self._maha_precision @ diff)))

    def _mse_margin_target(self) -> float:
        """Compute a safe upper MSE margin for bounded hinge loss on analyst-tagged false negatives."""
        mse_errs = (
            self._calibrated_mse_errors
            if len(self._calibrated_mse_errors) >= 5
            else np.asarray(self._adaptive_mse_buffer, dtype=np.float64)
        )
        if len(mse_errs) >= 5:
            mse_thr = self._thresholds_for(mse_errs)["ALERT"]
            mse_mean = float(np.mean(mse_errs))
            return float(max(mse_thr * 1.5, mse_mean * 3.0, 0.5))
        return 1.0

    def _online_train_step(self, *, steps: int) -> float:
        """Run mini-batch online gradient update on recent normal replay windows (+ bounded margin on tagged FNs)."""
        has_normal = len(self._replay_windows) > 0
        has_attacks = len(self._attack_windows) > 0 and self.fn_margin_weight > 0.0
        if not has_normal and not has_attacks:
            return 0.0

        if has_normal:
            recent = list(self._replay_windows)[-self.batch_size :]
            x_num = torch.from_numpy(np.stack([w[1] for w in recent], axis=0)).float()
            x_cat = torch.from_numpy(np.stack([w[2] for w in recent], axis=0)).long()
        if has_attacks:
            atk_recent = list(self._attack_windows)[-self.batch_size :]
            ax_num = torch.from_numpy(np.stack([w[1] for w in atk_recent], axis=0)).float()
            ax_cat = torch.from_numpy(np.stack([w[2] for w in atk_recent], axis=0)).long()
            margin = self._mse_margin_target()

        self.model.train()
        loss_val = 0.0
        for _ in range(steps):
            self.optimizer.zero_grad()
            loss = torch.tensor(0.0)
            if has_normal:
                recon = self.model(x_num, x_cat)
                loss = loss + self._criterion(recon, x_num)
            if has_attacks:
                a_recon = self.model(ax_num, ax_cat)
                a_mse = torch.mean((a_recon - ax_num) ** 2, dim=(1, 2))
                margin_loss = torch.relu(margin - a_mse).mean()
                loss = loss + self.fn_margin_weight * margin_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            loss_val = float(loss.item())
        self.model.eval()
        self.train_steps += 1
        self.last_train_loss = loss_val
        return loss_val

    def _recalibrate_baseline(self) -> None:
        """Snapshot the post-warmup/post-feedback model's normal error distribution on clean replay windows."""
        if not self._replay_windows:
            self._adaptive_mse_buffer.clear()
            self._adaptive_maha_buffer.clear()
            self._res_buffer.clear()
            self._calibrated_mse_errors = np.empty(0, dtype=np.float64)
            self._calibrated_maha_errors = np.empty(0, dtype=np.float64)
            self._maha_mu = None
            self._maha_precision = None
            return
        windows = list(self._replay_windows)
        x_num = torch.from_numpy(np.stack([w[1] for w in windows], axis=0)).float()
        x_cat = torch.from_numpy(np.stack([w[2] for w in windows], axis=0)).long()

        self.model.eval()
        with torch.no_grad():
            recon = self.model(x_num, x_cat)
            mse_errs = torch.mean((recon - x_num) ** 2, dim=(1, 2)).numpy().astype(np.float64)
            residuals = (recon[:, -1, :] - x_num[:, -1, :]).numpy().astype(np.float64)

        self._adaptive_mse_buffer.clear()
        self._res_buffer.clear()
        for err, res in zip(mse_errs, residuals):
            if math.isfinite(float(err)):
                self._adaptive_mse_buffer.append(float(err))
                self._res_buffer.append(res)
        self._calibrated_mse_errors = np.asarray(self._adaptive_mse_buffer, dtype=np.float64)

        self._update_mahalanobis_stats()
        self._adaptive_maha_buffer.clear()
        if self.has_mahalanobis_stats:
            for res in self._res_buffer:
                d = self._maha_distance(res)
                if d is not None and math.isfinite(d):
                    self._adaptive_maha_buffer.append(d)
            self._calibrated_maha_errors = np.asarray(self._adaptive_maha_buffer, dtype=np.float64)

    def _score_window(self, num_seq: np.ndarray, cat_seq: np.ndarray) -> tuple[float, float | None, float]:
        """Evaluate current model on a single window and return (mse_score, maha_score, active_score)."""
        x_num_t = torch.from_numpy(num_seq).unsqueeze(0).float()
        x_cat_t = torch.from_numpy(cat_seq).unsqueeze(0).long()
        self.model.eval()
        with torch.no_grad():
            recon = self.model(x_num_t, x_cat_t)
            mse_score = float(torch.mean((recon - x_num_t) ** 2).item())
            last_res = (recon[0, -1, :] - x_num_t[0, -1, :]).numpy().astype(np.float64)
        has_maha = len(self._adaptive_maha_buffer) >= 5 or len(self._calibrated_maha_errors) >= 5
        maha_score = self._maha_distance(last_res) if self.scoring_mode == "mahalanobis" else None
        active = maha_score if (self.scoring_mode == "mahalanobis" and maha_score is not None and has_maha) else mse_score
        return mse_score, maha_score, float(active)

    def _purge_from_normal(self, event_index: int) -> bool:
        """Remove an event from normal replay windows (baseline buffers are rebuilt by _recalibrate_baseline)."""
        if not any(w[0] == event_index for w in self._replay_windows):
            return False
        self._replay_windows = deque(
            (w for w in self._replay_windows if w[0] != event_index),
            maxlen=self.replay_buffer_size,
        )
        return True

    def _purge_from_attacks(self, event_index: int) -> bool:
        """Remove an event from confirmed false-negative attack windows."""
        if not any(w[0] == event_index for w in self._attack_windows):
            return False
        self._attack_windows = deque(
            (w for w in self._attack_windows if w[0] != event_index),
            maxlen=64,
        )
        return True

    def record_feedback(self, event_index: int, tag: str) -> dict[str, Any]:
        """Apply SOC analyst verdict ('default', 'false_positive', 'false_negative') to a scored event."""
        norm_tag = str(tag).strip().lower()
        if norm_tag not in ANALYST_TAGS:
            raise ValueError(f"Unsupported analyst tag {tag!r}. Expected one of {ANALYST_TAGS}.")
        if event_index not in self._event_records:
            raise KeyError(f"Event index {event_index} is not in detector history.")

        rec = self._event_records[event_index]
        num_seq: np.ndarray = rec["num_seq"]
        cat_seq: np.ndarray = rec["cat_seq"]
        prev_tag = self._feedback_tags.get(event_index, "default")

        mse_before, _, score_before = self._score_window(num_seq, cat_seq)
        threshold_before = float(self.tier_thresholds["ALERT"])
        train_loss: float | None = None

        if prev_tag == norm_tag:
            action = "confirmed_default" if norm_tag == "default" else "already_tagged"
        elif norm_tag == "false_negative":
            # Missed attack: purge any normal poisoning, push above margin via bounded hinge loss, recalibrate
            self._purge_from_normal(event_index)
            self._purge_from_attacks(event_index)
            self._attack_windows.append((event_index, num_seq.copy(), cat_seq.copy()))
            train_loss = self._online_train_step(steps=self.feedback_grad_steps)
            self._recalibrate_baseline()
            self._feedback_tags[event_index] = norm_tag
            action = "purged_and_penalized_fn"
        elif norm_tag == "false_positive":
            # Benign false alarm: remove from attacks, admit to normal replay, train & recalibrate baseline
            self._purge_from_attacks(event_index)
            self._purge_from_normal(event_index)
            self._replay_windows.append((event_index, num_seq.copy(), cat_seq.copy()))
            train_loss = self._online_train_step(steps=self.feedback_grad_steps)
            self._recalibrate_baseline()
            self._feedback_tags[event_index] = norm_tag
            action = "trained_fp_as_normal"
        else:
            # Revert prior FP/FN override back to default (TP / TN)
            if prev_tag == "false_negative":
                self._purge_from_attacks(event_index)
                if rec["trained_as_normal"]:
                    self._replay_windows.append((event_index, num_seq.copy(), cat_seq.copy()))
            elif prev_tag == "false_positive" and not rec["trained_as_normal"]:
                self._purge_from_normal(event_index)
            self._recalibrate_baseline()
            self._feedback_tags.pop(event_index, None)
            action = "reverted_to_default"

        mse_after, _, score_after = self._score_window(num_seq, cat_seq)
        threshold_after = float(self.tier_thresholds["ALERT"])

        return {
            "event_index": event_index,
            "tag": norm_tag,
            "action": action,
            "mse_before": mse_before,
            "mse_after": mse_after,
            "score_before": score_before,
            "score_after": score_after,
            "threshold_before": threshold_before,
            "threshold_after": threshold_after,
            "train_loss": train_loss,
        }

    def warmup(self, events: Iterable[LoginEvent], *, populate_window: bool = True) -> int:
        """Optionally fast-forward initial baseline events through online training without emitting alerts."""
        count = 0
        for ev in events:
            self.score_event(ev)
            count += 1
        if not populate_window:
            self._window_num.clear()
            self._window_cat.clear()
        return count

    def score_event(self, event: LoginEvent) -> SIEMAlert:
        """Prequential step: test incoming LoginEvent first, then update model weights on normal windows."""
        t0 = time.perf_counter()
        raw_feats, raw_num, scaled_num, cat_vec = self._encode_event(event)
        self._window_num.append(scaled_num)
        self._window_cat.append(cat_vec)

        is_padded = len(self._window_num) < self.seq_len
        if is_padded:
            pad_len = self.seq_len - len(self._window_num)
            num_seq = np.concatenate(
                [np.repeat(self._window_num[0][None, :], pad_len, axis=0), np.stack(self._window_num, axis=0)],
                axis=0,
            )
            cat_seq = np.concatenate(
                [np.repeat(self._window_cat[0][None, :], pad_len, axis=0), np.stack(self._window_cat, axis=0)],
                axis=0,
            )
        else:
            num_seq = np.stack(self._window_num, axis=0)
            cat_seq = np.stack(self._window_cat, axis=0)

        x_num_t = torch.from_numpy(num_seq).unsqueeze(0).float()
        x_cat_t = torch.from_numpy(cat_seq).unsqueeze(0).long()

        # 1. TEST FIRST (strictly prequential, zero leakage)
        self.model.eval()
        with torch.no_grad():
            recon = self.model(x_num_t, x_cat_t)
            mse_score = float(torch.mean((recon - x_num_t) ** 2).item())
            last_res = (recon[0, -1, :] - x_num_t[0, -1, :]).numpy().astype(np.float64)
            last_sq_err = last_res ** 2

        has_maha_baseline = (
            len(self._adaptive_maha_buffer) >= 5 or len(self._calibrated_maha_errors) >= 5
        )
        effective_mode = self.scoring_mode
        maha_score = self._maha_distance(last_res) if effective_mode == "mahalanobis" else None
        if effective_mode == "mahalanobis" and maha_score is not None and has_maha_baseline:
            score = maha_score
        else:
            effective_mode = "mse"
            score = mse_score

        phase = self.current_phase
        val_errs = self.active_val_errors
        has_baseline = len(val_errs) >= 5 and phase == "MONITORING"

        if has_baseline:
            val_mean = float(np.mean(val_errs))
            val_std = float(np.std(val_errs))
            percentile = float(
                compute_empirical_percentiles(np.array([score], dtype=np.float64), val_errs)[0]
            )
            decision = decide_window(
                score,
                percentile,
                val_mean,
                val_std,
                features=raw_feats,
                config=self.decision_config,
            )
        else:
            # Cold-start warmup: ML baseline is still being learned, keep deterministic rule guard active
            percentile = (
                float(compute_empirical_percentiles(np.array([score], dtype=np.float64), val_errs)[0])
                if len(val_errs) >= 5
                else 0.0
            )
            decision = decide_window(
                0.0,
                0.0,
                0.0,
                0.0,
                features=raw_feats,
                config=self.decision_config,
            )

        reasons = explain_window(last_sq_err, self.num_cols, raw_values_row=raw_num, top_k=3)
        threshold = self.tier_thresholds["ALERT"] if len(val_errs) >= 5 else 0.0

        # 2. TRAIN SECOND (online weight update on normal windows only; attacks never poison weights)
        # Roll back high-severity alerts from the sliding sequence window so attacks don't contaminate future normal windows
        if decision["tier"] in ("ALERT", "BLOCK") and len(self._window_num) > 0:
            self._window_num.pop()
            self._window_cat.pop()

        model_updated = False
        train_loss: float | None = None
        should_train = math.isfinite(score) and (
            (phase == "WARMUP" and decision["tier"] not in ("ALERT", "BLOCK"))
            or (phase == "MONITORING" and decision["tier"] == "ALLOW")
        )
        if should_train:
            self._replay_windows.append((self._event_counter, num_seq.copy(), cat_seq.copy()))
            grad_steps = self.warmup_grad_steps if phase == "WARMUP" else self.online_grad_steps
            if grad_steps > 0:
                train_loss = self._online_train_step(steps=grad_steps)
                model_updated = True

            if phase == "WARMUP":
                if math.isfinite(mse_score):
                    self._adaptive_mse_buffer.append(mse_score)
                    self._res_buffer.append(last_res)
            else:
                if math.isfinite(mse_score) and (self.adaptive_threshold or not self.has_mahalanobis_stats):
                    if self.adaptive_threshold:
                        self._adaptive_mse_buffer.append(mse_score)
                    self._res_buffer.append(last_res)
                    self._normal_updates_since_maha += 1
                    if self._normal_updates_since_maha >= 5 or (
                        not self.has_mahalanobis_stats and len(self._res_buffer) >= 10
                    ):
                        self._update_mahalanobis_stats()
                        self._normal_updates_since_maha = 0
                    if self.adaptive_threshold and maha_score is not None and math.isfinite(maha_score):
                        self._adaptive_maha_buffer.append(maha_score)

        # Cache scored window so SOC analysts can retroactively tag FP / FN / TP-TN
        self._event_records[self._event_counter] = {
            "event_index": self._event_counter,
            "num_seq": num_seq.copy(),
            "cat_seq": cat_seq.copy(),
            "tier": decision["tier"],
            "trained_as_normal": should_train,
        }
        self._event_record_order.append(self._event_counter)
        while len(self._event_record_order) > self.max_event_history:
            oldest = self._event_record_order.popleft()
            self._event_records.pop(oldest, None)
            self._feedback_tags.pop(oldest, None)

        if phase == "WARMUP" and self._event_counter == self.warmup_events - 1:
            self._recalibrate_baseline()

        inference_ms = (time.perf_counter() - t0) * 1000.0

        alert = SIEMAlert(
            event=event,
            event_index=self._event_counter,
            score=score,
            scoring_mode=effective_mode,
            percentile=percentile,
            threshold=threshold,
            tier=decision["tier"],
            tier_level=int(decision["tier_level"]),
            ml_tier=decision["ml_tier"],
            escalated=bool(decision["escalated"]),
            triggered_rules=list(decision["triggered_rules"]),
            top_reasons=reasons,
            inference_ms=inference_ms,
            is_warmup_padded=is_padded,
            phase=phase,
            model_updated=model_updated,
            train_loss=train_loss,
        )
        self._event_counter += 1
        return alert


class SIEMSimulationEngine:
    """Orchestrates an EventSource, live attack injection queue, online StreamingDetector, and AlertSinks."""

    def __init__(
        self,
        source: EventSource,
        detector: StreamingDetector,
        sinks: Sequence[AlertSink] = (),
        *,
        populate_window_on_warmup: bool = True,
        auto_soc_analyst: bool = False,
    ) -> None:
        self.source = source
        self.detector = detector
        self.sinks: list[AlertSink] = list(sinks)
        self.populate_window_on_warmup = bool(populate_window_on_warmup)
        self.auto_soc_analyst: bool = bool(auto_soc_analyst)
        self._injection_queue: deque[LoginEvent] = deque()
        self.warmup_count: int = 0
        self.processed_count: int = 0
        self._warmed_up: bool = False

    @property
    def pending_injections(self) -> int:
        return len(self._injection_queue)

    @property
    def remaining_source_events(self) -> int | None:
        return self.source.peek_remaining()

    @property
    def is_exhausted(self) -> bool:
        rem = self.source.peek_remaining()
        return self.pending_injections == 0 and rem == 0

    def warmup(self) -> int:
        """Fast-forward any pre-split warmup_events if the source has them (no-op when replay_all=True)."""
        if self._warmed_up:
            return self.warmup_count
        if isinstance(self.source, ParquetReplaySource) and self.source.warmup_events:
            self.warmup_count = self.detector.warmup(
                self.source.warmup_events,
                populate_window=self.populate_window_on_warmup,
            )
        self._warmed_up = True
        return self.warmup_count

    def inject(self, events: LoginEvent | Sequence[LoginEvent]) -> int:
        """Enqueue one or more live LoginEvents to be processed ahead of replay events."""
        if isinstance(events, LoginEvent):
            self._injection_queue.append(events)
            return 1
        for ev in events:
            self._injection_queue.append(ev)
        return len(events)

    @staticmethod
    def _simulate_soc_verdict(alert: SIEMAlert) -> str:
        """Simulate a SOC analyst with full post-hoc ground truth (never exposed to the model at inference)."""
        ev = alert.event
        has_label = (
            ev.ground_truth_ato is not None
            or ev.is_attack_ip is not None
            or ev.source == "injected"
        )
        if not has_label:
            return "default"
        is_attack = bool(ev.ground_truth_ato) or bool(ev.is_attack_ip) or ev.source == "injected"
        if is_attack and alert.tier == "ALLOW":
            return "false_negative"
        if (not is_attack) and alert.tier in ("ALERT", "BLOCK"):
            return "false_positive"
        return "default"

    def step(self) -> SIEMAlert | None:
        """Process exactly one event (injected first, else next from EventSource) and emit to sinks."""
        if not self._warmed_up:
            self.warmup()

        if self._injection_queue:
            event = self._injection_queue.popleft()
        else:
            event = self.source.next_event()

        if event is None:
            return None

        alert = self.detector.score_event(event)
        self.processed_count += 1
        if self.auto_soc_analyst and alert.phase == "MONITORING":
            tag = self._simulate_soc_verdict(alert)
            if tag != "default":
                fb = self.detector.record_feedback(alert.event_index, tag)
                fb_loss = fb["train_loss"]
                alert = replace(
                    alert,
                    analyst_tag=tag,
                    model_updated=alert.model_updated or fb_loss is not None,
                    train_loss=fb_loss if fb_loss is not None else alert.train_loss,
                )
        for sink in self.sinks:
            sink.emit(alert)
        return alert

    def tag_event(self, event_index: int, tag: str) -> dict[str, Any]:
        """Apply a SOC analyst tag ('default', 'false_positive', 'false_negative') and sync in-memory sinks."""
        result = self.detector.record_feedback(event_index, tag)
        for sink in self.sinks:
            if isinstance(sink, InMemorySink):
                sink.update_tag(event_index, result["tag"])
        return result

    def reset(self) -> None:
        """Reset source, re-initialize detector weights from scratch, and clear injection queue."""
        self.source.reset()
        self.detector.reset_state()
        self._injection_queue.clear()
        self.processed_count = 0
        self.warmup_count = 0
        self._warmed_up = False
        self.warmup()

    def run_all(self, *, delay_sec: float = 0.0, max_events: int | None = None) -> int:
        """Drain the stream (optionally throttled) and flush all sinks."""
        if not self._warmed_up:
            self.warmup()
        emitted = 0
        while max_events is None or emitted < max_events:
            alert = self.step()
            if alert is None:
                break
            emitted += 1
            if delay_sec > 0.0:
                time.sleep(delay_sec)
        for sink in self.sinks:
            sink.flush()
        return emitted


def summarize_siem_alerts(alerts: Sequence[SIEMAlert]) -> dict[str, Any]:
    """Compute tier counts, high-severity totals, and average latency across SIEMAlerts."""
    tier_counts = Counter(a.tier for a in alerts)
    total = len(alerts)
    avg_ms = (sum(a.inference_ms for a in alerts) / total) if total else 0.0
    return {
        "total_processed": total,
        "tier_counts": dict(tier_counts),
        "high_alerts": tier_counts.get("ALERT", 0) + tier_counts.get("BLOCK", 0),
        "mfa_count": tier_counts.get("MFA", 0),
        "avg_inference_ms": round(avg_ms, 3),
    }


def create_siem_session(
    parquet_path: str,
    siem_meta: dict,
    *,
    extra_sinks: Sequence[AlertSink] = (),
    max_memory_events: int | None = None,
    auto_soc_analyst: bool = False,
    **detector_kwargs: Any,
) -> tuple[SIEMSimulationEngine, InMemorySink]:
    """Wire a fresh StreamingDetector, ParquetReplaySource, InMemorySink, and SIEMSimulationEngine."""
    detector = StreamingDetector(siem_meta, **detector_kwargs)
    source = ParquetReplaySource(parquet_path, replay_all=True)
    mem_sink = InMemorySink(max_events=max_memory_events)
    engine = SIEMSimulationEngine(
        source=source,
        detector=detector,
        sinks=[mem_sink, *extra_sinks],
        auto_soc_analyst=auto_soc_analyst,
    )
    return engine, mem_sink


def run_siem_simulation(
    parquet_path: str,
    *,
    siem_dir: str | None = None,
    seq_len: int = 10,
    warmup_events: int = 30,
    hidden_dim: int = 32,
    num_layers: int = 2,
    rnn_type: str = "lstm",
    lr: float = 0.005,
    seed: int = 42,
    siem_format: str = "ecs",
    output: str | TextIO = "-",
    sigma: float = 3.0,
    scoring_mode: str = "mse",
    decision_mode: str = "sigma",
    enable_rule_escalation: bool = True,
    adaptive_threshold: bool = True,
    adaptive_window: int = 100,
    speed: float = 0.0,
    inject: str | None = None,
    max_events: int | None = None,
    splunk_index: str = "rba_alerts",
) -> dict[str, Any]:
    """Run an end-to-end from-scratch SIEM replay, injecting attacks only after warmup."""
    if adaptive_window < 10:
        raise ValueError("adaptive_window must be >= 10.")
    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {parquet_path!r}.")

    siem_meta = preprocess_siem_stream(
        parquet_path,
        output_dir=siem_dir,
        seq_len=seq_len,
        warmup_events=warmup_events,
    )
    jsonl_sink = JsonlFileSink(
        output,
        siem_format=siem_format,
        splunk_index=splunk_index,
    )
    engine, mem_sink = create_siem_session(
        parquet_path,
        siem_meta,
        extra_sinks=[jsonl_sink],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        rnn_type=rnn_type,
        lr=lr,
        seed=seed,
        sigma=sigma,
        scoring_mode=scoring_mode,
        decision_mode=decision_mode,
        enable_rule_escalation=enable_rule_escalation,
        adaptive_threshold=adaptive_threshold,
        adaptive_window=adaptive_window,
    )

    delay_sec = (1.0 / speed) if speed and speed > 0 else 0.0
    try:
        if inject:
            factory_fn = getattr(SyntheticAttackFactory, inject)
            pre_budget = (
                min(engine.detector.warmup_events, max_events)
                if max_events is not None
                else engine.detector.warmup_events
            )
            emitted = engine.run_all(delay_sec=delay_sec, max_events=pre_budget)
            remaining_budget = None if max_events is None else max(0, max_events - emitted)
            if remaining_budget is None or remaining_budget > 0:
                injected = factory_fn(
                    user_id=engine.source.user_id,
                    last_timestamp=engine.detector.last_timestamp,
                    home_country=engine.detector.home_country,
                )
                engine.inject(injected)
                emitted += engine.run_all(delay_sec=delay_sec, max_events=remaining_budget)
        else:
            emitted = engine.run_all(delay_sec=delay_sec, max_events=max_events)
    finally:
        jsonl_sink.close()

    stats = summarize_siem_alerts(mem_sink.alerts)
    return {
        "user_id": engine.source.user_id,
        "warmup_events": engine.detector.warmup_events,
        "train_steps": engine.detector.train_steps,
        "emitted_events": emitted,
        "tier_counts": stats["tier_counts"],
        "avg_inference_ms": stats["avg_inference_ms"],
        "format": siem_format,
        "output": output if isinstance(output, str) else "<stream>",
    }
