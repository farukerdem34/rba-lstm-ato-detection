"""Real-time single-window PyTorch StreamingDetector and SIEMSimulationEngine orchestrator."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, deque
from datetime import datetime, timezone
from typing import Iterable, Sequence

import numpy as np
import torch

from core.decision import DecisionConfig, decide_window
from core.evaluate import _validate_model_compatibility, compute_empirical_percentiles
from core.explain import explain_window, load_scaler
from core.model import LSTMAutoencoder
from core.siem.adapters import AlertSink, EventSource, ParquetReplaySource
from core.siem.features import StreamFeatureState
from core.siem.schema import LoginEvent, SIEMAlert


class StreamingDetector:
    """Loads a trained RBA-LSTM model and scores LoginEvents one-by-one in real time."""

    def __init__(
        self,
        data_dir: str,
        model_dir: str,
        *,
        sigma: float = 3.0,
        scoring_mode: str = "mse",
        decision_mode: str = "sigma",
        enable_rule_escalation: bool = True,
        adaptive_threshold: bool = False,
        adaptive_window: int = 100,
    ) -> None:
        self.data_dir = data_dir
        self.model_dir = model_dir

        with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
            self.meta: dict = json.load(f)
        with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
            self.model_config: dict = json.load(f)

        _validate_model_compatibility(self.meta, self.model_config)

        self.num_cols: list[str] = list(self.meta["num_cols"])
        self.cat_cols: list[str] = list(self.meta["cat_cols"])
        self.vocab: dict[str, dict[str, int]] = self.meta["vocab"]
        self.seq_len: int = int(self.meta.get("seq_len", 10))
        self.fail_window: int = int(self.meta.get("fail_window", 5))
        self.fast_switch_sec: int = int(self.meta.get("fast_switch_sec", 7200))

        self.scaler = load_scaler(data_dir)
        if self.scaler is None:
            raise ValueError(f"StandardScaler parameters missing in '{os.path.join(data_dir, 'meta.json')}'.")

        self.val_mse_errors: np.ndarray = np.load(os.path.join(model_dir, "val_errors.npy")).astype(np.float64)
        stats_path = os.path.join(model_dir, "val_error_stats.npz")
        self.has_mahalanobis_stats: bool = os.path.isfile(stats_path)
        if self.has_mahalanobis_stats:
            stats = np.load(stats_path)
            self._maha_mu: np.ndarray | None = stats["mu"].astype(np.float64)
            self._maha_precision: np.ndarray | None = stats["precision"].astype(np.float64)
            self._val_maha_errors: np.ndarray | None = stats["val_mahalanobis"].astype(np.float64)
        else:
            self._maha_mu = None
            self._maha_precision = None
            self._val_maha_errors = None

        self.model = LSTMAutoencoder(
            num_dim=len(self.num_cols),
            cat_dims=self.meta["cat_dims"],
            hidden_dim=self.model_config["hidden_dim"],
            num_layers=self.model_config["num_layers"],
            dropout=self.model_config["dropout"],
            rnn_type=self.model_config.get("rnn_type", "lstm"),
        )
        self.model.load_state_dict(
            torch.load(os.path.join(model_dir, "best_model.pt"), map_location="cpu", weights_only=True)
        )
        self.model.eval()

        self.sigma: float = float(sigma)
        self.scoring_mode: str = "mse"
        self.decision_mode: str = "sigma"
        self.enable_rule_escalation: bool = bool(enable_rule_escalation)
        self.adaptive_threshold: bool = bool(adaptive_threshold)
        self.adaptive_window: int = max(10, int(adaptive_window))
        self._adaptive_buffer: deque[float] = deque(maxlen=self.adaptive_window)
        self.configure(
            sigma=sigma,
            scoring_mode=scoring_mode,
            decision_mode=decision_mode,
            enable_rule_escalation=enable_rule_escalation,
            adaptive_threshold=adaptive_threshold,
            adaptive_window=adaptive_window,
        )
        self._seed_adaptive_buffer()

        self.feature_state = StreamFeatureState(
            fail_window=self.fail_window,
            fast_switch_sec=self.fast_switch_sec,
        )
        self._window_num: deque[np.ndarray] = deque(maxlen=self.seq_len)
        self._window_cat: deque[np.ndarray] = deque(maxlen=self.seq_len)
        self._event_counter: int = 0
        self._last_timestamp: datetime | None = None
        self._country_counts: Counter[str] = Counter()

    def _static_val_errors(self) -> np.ndarray:
        if self.scoring_mode == "mahalanobis" and self._val_maha_errors is not None:
            return self._val_maha_errors
        return self.val_mse_errors

    def _seed_adaptive_buffer(self) -> None:
        base = self._static_val_errors()
        self._adaptive_buffer = deque(
            (float(v) for v in base[-self.adaptive_window:]),
            maxlen=self.adaptive_window,
        )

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
        """Update scoring/decision parameters without reloading PyTorch weights."""
        reseed = False
        if sigma is not None:
            self.sigma = float(sigma)
        if scoring_mode is not None:
            mode = scoring_mode.lower()
            if mode not in ("mse", "mahalanobis"):
                raise ValueError(f"Unsupported scoring_mode: {scoring_mode!r}")
            if mode == "mahalanobis" and not self.has_mahalanobis_stats:
                mode = "mse"
            if mode != self.scoring_mode:
                reseed = True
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
                self._adaptive_buffer = deque(self._adaptive_buffer, maxlen=new_win)
        if reseed:
            self._seed_adaptive_buffer()

    @property
    def active_val_errors(self) -> np.ndarray:
        if self.adaptive_threshold and len(self._adaptive_buffer) >= 5:
            return np.asarray(self._adaptive_buffer, dtype=np.float64)
        return self._static_val_errors()

    @property
    def decision_config(self) -> DecisionConfig:
        return DecisionConfig.from_sigma(
            self.sigma,
            mode=self.decision_mode,
            enable_rule_escalation=self.enable_rule_escalation,
        )

    def _thresholds_for(self, val_errs: np.ndarray) -> dict[str, float]:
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
        """Return static validation-only ALERT threshold for adaptive drift comparison."""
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
        self.feature_state.reset()
        self._window_num.clear()
        self._window_cat.clear()
        self._event_counter = 0
        self._last_timestamp = None
        self._country_counts.clear()
        self._seed_adaptive_buffer()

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

    def warmup(self, events: Iterable[LoginEvent], *, populate_window: bool = False) -> int:
        """Feed historical Train+Val events into StreamFeatureState without emitting alerts.

        When ``populate_window=False`` (default), matches ``core/preprocess.py`` test-split
        windowing where test windows begin strictly at ``val_end_idx``; when ``True``,
        also pre-fills the sliding window buffer with the last ``seq_len`` baseline frames.
        """
        count = 0
        for ev in events:
            _, _, scaled_num, cat_vec = self._encode_event(ev)
            if populate_window:
                self._window_num.append(scaled_num)
                self._window_cat.append(cat_vec)
            count += 1
        return count

    def score_event(self, event: LoginEvent) -> SIEMAlert:
        """Process a single incoming LoginEvent and emit a scored SIEMAlert."""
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

        with torch.no_grad():
            recon = self.model(x_num_t, x_cat_t)
            mse_score = float(torch.mean((recon - x_num_t) ** 2).item())
            last_res = (recon[0, -1, :] - x_num_t[0, -1, :]).numpy().astype(np.float64)
            last_sq_err = last_res ** 2

        if self.scoring_mode == "mahalanobis" and self._maha_mu is not None and self._maha_precision is not None:
            diff = last_res - self._maha_mu
            score = float(max(0.0, float(diff @ self._maha_precision @ diff)))
        else:
            score = mse_score

        val_errs = self.active_val_errors
        val_mean = float(np.mean(val_errs))
        val_std = float(np.std(val_errs))
        percentile = float(compute_empirical_percentiles(np.array([score], dtype=np.float64), val_errs)[0])

        decision = decide_window(
            score,
            percentile,
            val_mean,
            val_std,
            features=raw_feats,
            config=self.decision_config,
        )
        reasons = explain_window(last_sq_err, self.num_cols, raw_values_row=raw_num, top_k=3)
        threshold = self.tier_thresholds["ALERT"]
        # Only feed finite normal (ALLOW) scores into the adaptive baseline so spikes/NaNs never poison thresholds
        if self.adaptive_threshold and decision["tier"] == "ALLOW" and math.isfinite(score):
            self._adaptive_buffer.append(score)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        alert = SIEMAlert(
            event=event,
            event_index=self._event_counter,
            score=score,
            scoring_mode=self.scoring_mode,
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
        )
        self._event_counter += 1
        return alert


class SIEMSimulationEngine:
    """Orchestrates an EventSource, live attack injection queue, StreamingDetector, and AlertSinks."""

    def __init__(
        self,
        source: EventSource,
        detector: StreamingDetector,
        sinks: Sequence[AlertSink] = (),
        *,
        populate_window_on_warmup: bool = True,
    ) -> None:
        self.source = source
        self.detector = detector
        self.sinks: list[AlertSink] = list(sinks)
        self.populate_window_on_warmup = bool(populate_window_on_warmup)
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
        """Warm up detector state from source historical baseline (if ParquetReplaySource)."""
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
        for sink in self.sinks:
            sink.emit(alert)
        return alert

    def reset(self) -> None:
        """Reset source, detector state, injection queue, and re-run baseline warm-up."""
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
