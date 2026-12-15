"""Real-time prequential online-learning StreamingDetector and SIEMSimulationEngine."""

from __future__ import annotations

import io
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
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from core.constants import CAT_COLS, SIEM_NUM_COLS
from core.decision import DecisionConfig, decide_window
from core.evaluate import compute_empirical_percentiles
from core.explain import explain_window
from core.model import LSTMAutoencoder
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

    import polars as pl  # lazy: research extra

    from core.preprocess import build_features, get_feature_columns, load_sorted_user_parquet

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


STATE_SCHEMA_VERSION = 1
_CONFIG_KEYS = (
    "hidden_dim", "num_layers", "dropout", "rnn_type", "lr", "seed", "sigma", "scoring_mode",
    "decision_mode", "enable_rule_escalation", "adaptive_threshold", "adaptive_window",
    "replay_buffer_size", "batch_size", "warmup_grad_steps", "online_grad_steps", "feedback_grad_steps",
    "fn_margin_weight", "threshold_clamp_min", "threshold_clamp_max", "fn_ttl", "feedback_lr_scale",
    "max_event_history", "max_cat_vocab",
)
_FITTED_META_KEYS = ("cat_dims", "vocab", "scaler_mean", "scaler_scale", "scaler_var")


class StreamingDetector:
    """Prequential online-learning RBA-LSTM detector that trains from scratch on incoming events."""

    def __init__(
        self,
        siem_meta: dict | None = None,
        *,
        seq_len: int = 10,
        warmup_events: int = 30,
        fail_window: int = 5,
        fast_switch_sec: int = 7200,
        max_cat_vocab: int = 128,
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
        threshold_clamp_min: float = 0.5,
        threshold_clamp_max: float = 3.0,
        fn_ttl: int = 20,
        feedback_lr_scale: float = 0.5,
        max_event_history: int = 2000,
    ) -> None:
        # Cold start (siem_meta=None): scaler/vocab/model are deferred-fit on the first clean warmup events.
        self._cold_start: bool = siem_meta is None
        self.max_cat_vocab: int = max(1, int(max_cat_vocab))
        if siem_meta is None:
            if int(seq_len) < 2:
                raise ValueError(f"seq_len must be >= 2, got {seq_len}")
            if int(warmup_events) < 2:
                raise ValueError(f"warmup_events must be >= 2, got {warmup_events}")
            siem_meta = {
                "seq_len": int(seq_len),
                "warmup_events": int(warmup_events),
                "fail_window": int(fail_window),
                "fast_switch_sec": int(fast_switch_sec),
                "num_cols": list(SIEM_NUM_COLS),
                "cat_cols": list(CAT_COLS),
            }
        self.meta: dict = dict(siem_meta)
        self.num_cols: list[str] = list(self.meta["num_cols"])
        self.cat_cols: list[str] = list(self.meta["cat_cols"])
        self.seq_len: int = int(self.meta.get("seq_len", 10))
        self.warmup_events: int = max(1, int(self.meta.get("warmup_events", 30)))
        self.fail_window: int = int(self.meta.get("fail_window", 5))
        self.fast_switch_sec: int = int(self.meta.get("fast_switch_sec", 7200))
        self._load_fitted_meta()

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
        self.threshold_clamp_min: float = float(threshold_clamp_min)
        self.threshold_clamp_max: float = float(threshold_clamp_max)
        self.fn_ttl: int = int(fn_ttl)
        self.feedback_lr_scale: float = float(feedback_lr_scale)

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
            threshold_clamp_min=threshold_clamp_min,
            threshold_clamp_max=threshold_clamp_max,
            fn_ttl=fn_ttl,
            feedback_lr_scale=feedback_lr_scale,
        )

    @classmethod
    def from_cold_start(cls, **kwargs: Any) -> "StreamingDetector":
        """Create a Parquet-free detector that deferred-fits scaler, vocab and model on live warmup events."""
        return cls(None, **kwargs)

    @property
    def is_initialized(self) -> bool:
        """True once scaler, vocab and model are fitted (always True when built from ``siem_meta``)."""
        return self.scaler is not None

    def _load_fitted_meta(self) -> None:
        if "scaler_mean" in self.meta:
            self.cat_dims: list[int] = list(self.meta["cat_dims"])
            self.vocab: dict[str, dict[str, int]] = self.meta["vocab"]
            self.scaler: StandardScaler | None = _scaler_from_meta(self.meta)
        else:
            self.cat_dims = []
            self.vocab = {}
            self.scaler = None

    def export_meta(self) -> dict:
        """Return a ``siem_meta``-compatible dict (same schema as ``preprocess_siem_stream``)."""
        if not self.is_initialized:
            raise RuntimeError("Detector is not initialized yet; warmup buffer has not been fitted.")
        return json.loads(json.dumps(self.meta))

    # ------------------------------------------------------------------ checkpointing (P0.4)
    def save_state(self) -> bytes:
        """Serialise the full detector (WARMUP or MONITORING) to a versioned, pickle-free bytes envelope.

        Layout: ``torch.save({"schema_version", "state_json", "tensors"})`` where ``state_json`` holds all
        scalar/structural state as JSON and ``tensors`` holds only plain tensors / lists / dicts of tensors,
        so it round-trips through ``torch.load(..., weights_only=True)``.
        """
        def t(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(arr)).clone()

        records = [self._event_records[i] for i in self._event_record_order if i in self._event_records]
        state = {
            "config": {k: getattr(self, k) for k in _CONFIG_KEYS},
            "meta": self.meta,
            "cold_start": self._cold_start,
            "initialized": self.is_initialized,
            "event_counter": self._event_counter,
            "train_steps": self.train_steps,
            "last_train_loss": self.last_train_loss,
            "normal_updates_since_maha": self._normal_updates_since_maha,
            "last_timestamp": self._last_timestamp.isoformat() if self._last_timestamp else None,
            "country_counts": dict(self._country_counts),
            "feedback_tags": [[k, v] for k, v in self._feedback_tags.items()],
            "rng_state": self._rng.bit_generator.state,
            "feature_state": self.feature_state.to_state_dict(),
            "window_ids": list(self._window_ids),
            "replay_meta": [[w[0], list(w[3])] for w in self._replay_windows],
            "attack_meta": [[w[0], w[3]] for w in self._attack_windows],
            "adaptive_mse_buffer": list(self._adaptive_mse_buffer),
            "adaptive_mse_ids": [list(x) for x in self._adaptive_mse_ids],
            "adaptive_maha_buffer": list(self._adaptive_maha_buffer),
            "adaptive_maha_ids": [list(x) for x in self._adaptive_maha_ids],
            "res_ids": [list(x) for x in self._res_ids],
            "cold_meta": [[eid, cats] for eid, _, cats in self._cold_buffer],
            "records_meta": [
                [r["event_index"], list(r["window_ids"]), r["tier"], bool(r["trained_as_normal"])] for r in records
            ],
        }
        tensors: dict[str, Any] = {
            "window_num": [t(x) for x in self._window_num],
            "window_cat": [t(x) for x in self._window_cat],
            "replay_num": [t(w[1]) for w in self._replay_windows],
            "replay_cat": [t(w[2]) for w in self._replay_windows],
            "attack_num": [t(w[1]) for w in self._attack_windows],
            "attack_cat": [t(w[2]) for w in self._attack_windows],
            "res_buffer": [t(x) for x in self._res_buffer],
            "calibrated_mse": t(self._calibrated_mse_errors),
            "calibrated_maha": t(self._calibrated_maha_errors),
            "maha_mu": None if self._maha_mu is None else t(self._maha_mu),
            "maha_precision": None if self._maha_precision is None else t(self._maha_precision),
            "cold_raw": [t(raw) for _, raw, _ in self._cold_buffer],
            "record_num": [t(r["num_seq"]) for r in records],
            "record_cat": [t(r["cat_seq"]) for r in records],
        }
        if self.model is not None:
            tensors["model"] = self.model.state_dict()
            tensors["optimizer"] = self.optimizer.state_dict()
        buf = io.BytesIO()
        torch.save(
            {"schema_version": STATE_SCHEMA_VERSION, "state_json": json.dumps(state), "tensors": tensors},
            buf,
            _use_new_zipfile_serialization=True,
        )
        return buf.getvalue()

    @classmethod
    def from_state(cls, payload: bytes) -> "StreamingDetector":
        """Restore a detector produced by :meth:`save_state` (``weights_only=True``; never unpickles code)."""
        try:
            env = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        except Exception as exc:  # corrupt / foreign payload
            raise ValueError(f"Invalid detector state payload: {exc}") from exc
        if not isinstance(env, dict) or env.get("schema_version") != STATE_SCHEMA_VERSION:
            got = env.get("schema_version") if isinstance(env, dict) else None
            raise ValueError(f"Unsupported detector state schema_version {got!r}; expected {STATE_SCHEMA_VERSION}.")
        try:
            state = json.loads(env["state_json"])
            tens = env["tensors"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Malformed detector state payload: {exc}") from exc

        meta = state["meta"]
        cfg = state["config"]
        if state["initialized"]:
            det = cls(meta, **cfg)
        else:
            det = cls(
                None,
                seq_len=meta["seq_len"],
                warmup_events=meta["warmup_events"],
                fail_window=meta["fail_window"],
                fast_switch_sec=meta["fast_switch_sec"],
                **cfg,
            )
        det._cold_start = bool(state["cold_start"])

        def a(x: torch.Tensor) -> np.ndarray:
            return x.numpy().copy()

        if det.model is not None:
            det.model.load_state_dict(tens["model"])
            det.optimizer.load_state_dict(tens["optimizer"])
            det.model.eval()

        det._event_counter = int(state["event_counter"])
        det.train_steps = int(state["train_steps"])
        det.last_train_loss = state["last_train_loss"]
        det._normal_updates_since_maha = int(state["normal_updates_since_maha"])
        ts = state["last_timestamp"]
        det._last_timestamp = datetime.fromisoformat(ts) if ts else None
        det._country_counts = Counter(state["country_counts"])
        det._feedback_tags = {int(k): v for k, v in state["feedback_tags"]}
        det._rng.bit_generator.state = state["rng_state"]
        det.feature_state = StreamFeatureState.from_state_dict(state["feature_state"])

        det._window_num.extend(a(x) for x in tens["window_num"])
        det._window_cat.extend(a(x) for x in tens["window_cat"])
        det._window_ids.extend(int(i) for i in state["window_ids"])
        det._replay_windows.extend(
            (int(eid), a(n), a(c), tuple(ids))
            for (eid, ids), n, c in zip(state["replay_meta"], tens["replay_num"], tens["replay_cat"])
        )
        det._attack_windows.extend(
            (int(eid), a(n), a(c), int(ttl))
            for (eid, ttl), n, c in zip(state["attack_meta"], tens["attack_num"], tens["attack_cat"])
        )
        det._adaptive_mse_buffer.extend(state["adaptive_mse_buffer"])
        det._adaptive_mse_ids.extend(tuple(x) for x in state["adaptive_mse_ids"])
        det._adaptive_maha_buffer.extend(state["adaptive_maha_buffer"])
        det._adaptive_maha_ids.extend(tuple(x) for x in state["adaptive_maha_ids"])
        det._res_buffer.extend(a(x) for x in tens["res_buffer"])
        det._res_ids.extend(tuple(x) for x in state["res_ids"])
        det._calibrated_mse_errors = a(tens["calibrated_mse"])
        det._calibrated_maha_errors = a(tens["calibrated_maha"])
        det._maha_mu = None if tens["maha_mu"] is None else a(tens["maha_mu"])
        det._maha_precision = None if tens["maha_precision"] is None else a(tens["maha_precision"])
        det._cold_buffer = [
            (int(eid), a(raw), dict(cats)) for (eid, cats), raw in zip(state["cold_meta"], tens["cold_raw"])
        ]
        for (idx, ids, tier, trained), n, c in zip(state["records_meta"], tens["record_num"], tens["record_cat"]):
            det._event_records[int(idx)] = {
                "event_index": int(idx),
                "num_seq": a(n),
                "cat_seq": a(c),
                "window_ids": tuple(ids),
                "tier": tier,
                "trained_as_normal": trained,
            }
            det._event_record_order.append(int(idx))
        return det

    def _build_model(self) -> None:
        torch.manual_seed(self.seed)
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

    def _init_fresh_state(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._rng = np.random.default_rng(self.seed)
        if self._cold_start:
            self.meta = {k: v for k, v in self.meta.items() if k not in _FITTED_META_KEYS}
            self._load_fitted_meta()
        self.model: LSTMAutoencoder | None = None
        if self.is_initialized:
            self._build_model()
        self._cold_buffer: list[tuple[int, np.ndarray, dict[str, str]]] = []

        self.feature_state.reset()
        self._window_num: deque[np.ndarray] = deque(maxlen=self.seq_len)
        self._window_cat: deque[np.ndarray] = deque(maxlen=self.seq_len)
        self._window_ids: deque[int] = deque(maxlen=self.seq_len)
        self._replay_windows: deque[tuple[int, np.ndarray, np.ndarray, tuple[int, ...]]] = deque(
            maxlen=self.replay_buffer_size
        )
        self._attack_windows: deque[tuple[int, np.ndarray, np.ndarray, int]] = deque(maxlen=64)
        self._event_records: dict[int, dict[str, Any]] = {}
        self._event_record_order: deque[int] = deque()
        self._feedback_tags: dict[int, str] = {}

        self._adaptive_mse_buffer: deque[float] = deque(maxlen=self.adaptive_window)
        self._adaptive_mse_ids: deque[tuple[int, ...]] = deque(maxlen=self.adaptive_window)
        self._adaptive_maha_buffer: deque[float] = deque(maxlen=self.adaptive_window)
        self._adaptive_maha_ids: deque[tuple[int, ...]] = deque(maxlen=self.adaptive_window)
        self._calibrated_mse_errors: np.ndarray = np.empty(0, dtype=np.float64)
        self._calibrated_maha_errors: np.ndarray = np.empty(0, dtype=np.float64)

        res_cap = max(64, self.adaptive_window)
        self._res_buffer: deque[np.ndarray] = deque(maxlen=res_cap)
        self._res_ids: deque[tuple[int, ...]] = deque(maxlen=res_cap)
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
        if not self.is_initialized:
            return "WARMUP"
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
        threshold_clamp_min: float | None = None,
        threshold_clamp_max: float | None = None,
        fn_ttl: int | None = None,
        feedback_lr_scale: float | None = None,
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
                self._adaptive_mse_ids = deque(self._adaptive_mse_ids, maxlen=new_win)
                self._adaptive_maha_buffer = deque(self._adaptive_maha_buffer, maxlen=new_win)
                self._adaptive_maha_ids = deque(self._adaptive_maha_ids, maxlen=new_win)
        new_cmin = self.threshold_clamp_min if threshold_clamp_min is None else float(threshold_clamp_min)
        new_cmax = self.threshold_clamp_max if threshold_clamp_max is None else float(threshold_clamp_max)
        if new_cmin <= 0.0 or new_cmax < new_cmin:
            raise ValueError(
                f"threshold_clamp_min ({new_cmin}) must be > 0 and <= threshold_clamp_max ({new_cmax})."
            )
        self.threshold_clamp_min = new_cmin
        self.threshold_clamp_max = new_cmax
        if fn_ttl is not None:
            if int(fn_ttl) < 0:
                raise ValueError(f"fn_ttl must be >= 0, got {fn_ttl}.")
            self.fn_ttl = int(fn_ttl)
        if feedback_lr_scale is not None:
            if float(feedback_lr_scale) <= 0.0:
                raise ValueError(f"feedback_lr_scale must be > 0, got {feedback_lr_scale}.")
            self.feedback_lr_scale = float(feedback_lr_scale)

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
        """Return active numeric score thresholds for MFA, ALERT, and BLOCK (clamped to static anchor band)."""
        raw = self._thresholds_for(self.active_val_errors)
        if not self.adaptive_threshold:
            return raw
        anchor_errs = (
            self._calibrated_maha_errors
            if self.scoring_mode == "mahalanobis" and len(self._calibrated_maha_errors) >= 5
            else self._calibrated_mse_errors
        )
        if len(anchor_errs) < 5:
            return raw
        anchor = self._thresholds_for(anchor_errs)
        return {
            tier: (
                float(np.clip(val, anchor[tier] * self.threshold_clamp_min, anchor[tier] * self.threshold_clamp_max))
                if anchor[tier] > 0.0
                else val
            )
            for tier, val in raw.items()
        }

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

    def _fit_cold_start(self) -> None:
        """Deferred fit: scaler + capped vocab on clean warmup buffer, then initial training and baseline."""
        buf = self._cold_buffer
        raw = np.stack([b[1] for b in buf], axis=0)
        scaler = StandardScaler()
        scaler.fit(raw)  # zero-variance columns get scale_=1.0 (no NaN/Inf)
        vocab: dict[str, dict[str, int]] = {}
        for col in self.cat_cols:
            counts = Counter(b[2][col] for b in buf)
            kept = sorted(counts, key=lambda v: (-counts[v], v))[: self.max_cat_vocab]
            vocab[col] = {val: idx + 1 for idx, val in enumerate(sorted(kept))}
        self.meta.update(
            {
                "warmup_events": len(buf),
                "cat_dims": [len(vocab[col]) + 1 for col in self.cat_cols],
                "vocab": vocab,
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "scaler_var": scaler.var_.tolist(),
            }
        )
        self._load_fitted_meta()
        self._build_model()

        self._window_num.clear()
        self._window_cat.clear()
        self._window_ids.clear()
        for eid, raw_num, cat_vals in buf:
            self._window_num.append(self.scaler.transform(raw_num.reshape(1, -1))[0].astype(np.float32))
            self._window_cat.append(
                np.array([self.vocab[c].get(str(cat_vals[c]), 0) for c in self.cat_cols], dtype=np.int64)
            )
            self._window_ids.append(eid)
            num_seq, cat_seq = self._current_sequences()
            self._replay_windows.append((eid, num_seq, cat_seq, tuple(self._window_ids)))
            self.last_train_loss = self._online_train_step(steps=self.warmup_grad_steps)
        self._cold_buffer = []
        self._recalibrate_baseline()

    def _current_sequences(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self._window_num) < self.seq_len:
            pad_len = self.seq_len - len(self._window_num)
            num_seq = np.concatenate(
                [np.repeat(self._window_num[0][None, :], pad_len, axis=0), np.stack(self._window_num, axis=0)],
                axis=0,
            )
            cat_seq = np.concatenate(
                [np.repeat(self._window_cat[0][None, :], pad_len, axis=0), np.stack(self._window_cat, axis=0)],
                axis=0,
            )
            return num_seq, cat_seq
        return np.stack(self._window_num, axis=0), np.stack(self._window_cat, axis=0)

    def _score_cold_event(self, event: LoginEvent) -> SIEMAlert:
        """Pre-fit warmup step: rule-only decision; buffer raw features of non-ALERT/BLOCK events."""
        t0 = time.perf_counter()
        raw_feats, cat_vals = self.feature_state.update_and_extract(event)
        raw_num = np.array([raw_feats[col] for col in self.num_cols], dtype=np.float64)
        self._last_timestamp = event.timestamp
        self._country_counts[event.country] += 1
        decision = decide_window(0.0, 0.0, 0.0, 0.0, features=raw_feats, config=self.decision_config)
        clean = decision["tier"] not in ("ALERT", "BLOCK")  # poisoning guard
        if clean:
            self._cold_buffer.append((self._event_counter, raw_num, {c: str(cat_vals[c]) for c in self.cat_cols}))
        event_index = self._event_counter
        if clean and len(self._cold_buffer) >= self.warmup_events:
            self._fit_cold_start()
        alert = SIEMAlert(
            event=event,
            event_index=event_index,
            score=0.0,
            scoring_mode="mse",
            percentile=0.0,
            threshold=0.0,
            tier=decision["tier"],
            tier_level=int(decision["tier_level"]),
            ml_tier=decision["ml_tier"],
            escalated=bool(decision["escalated"]),
            triggered_rules=list(decision["triggered_rules"]),
            top_reasons=[],
            inference_ms=(time.perf_counter() - t0) * 1000.0,
            is_warmup_padded=True,
            phase="WARMUP",
            model_updated=clean and self.is_initialized,
            train_loss=self.last_train_loss if clean and self.is_initialized else None,
        )
        self._event_counter += 1
        return alert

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
            for d, w_ids in zip(stats["val_mahalanobis"], self._res_ids):
                if math.isfinite(float(d)):
                    self._adaptive_maha_buffer.append(float(d))
                    self._adaptive_maha_ids.append(w_ids)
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

    def _maha_margin_target(self) -> float:
        """Compute a safe upper Mahalanobis margin for bounded hinge loss on analyst-tagged false negatives."""
        maha_errs = (
            self._calibrated_maha_errors
            if len(self._calibrated_maha_errors) >= 5
            else np.asarray(self._adaptive_maha_buffer, dtype=np.float64)
        )
        if len(maha_errs) >= 5:
            maha_thr = self._thresholds_for(maha_errs)["ALERT"]
            maha_mean = float(np.mean(maha_errs))
            return float(max(maha_thr * 1.5, maha_mean * 3.0, 1.0))
        return 1.0

    def _sample_replay_batch(
        self,
        *,
        focus_latest: bool = False,
    ) -> list[tuple[int, np.ndarray, np.ndarray, tuple[int, ...]]]:
        """Randomly sample a mini-batch from replay windows to prevent catastrophic forgetting."""
        buf = list(self._replay_windows)
        n = len(buf)
        if n <= self.batch_size:
            return buf
        if focus_latest:
            idxs = self._rng.choice(n - 1, size=self.batch_size - 1, replace=False)
            return [buf[int(i)] for i in idxs] + [buf[-1]]
        idxs = self._rng.choice(n, size=self.batch_size, replace=False)
        return [buf[int(i)] for i in idxs]

    def _tick_attack_ttl(self) -> None:
        """Decrement remaining TTL on FN attack windows and expire stale entries."""
        if not self._attack_windows:
            return
        self._attack_windows = deque(
            ((eid, x_n, x_c, ttl - 1) for eid, x_n, x_c, ttl in self._attack_windows if ttl > 1),
            maxlen=64,
        )

    def _online_train_step(
        self,
        *,
        steps: int,
        is_feedback: bool = False,
        focus_normal: bool = False,
        include_attacks: bool = True,
    ) -> float:
        """Run mini-batch online gradient update on sampled normal replay windows (+ TTL-bounded FN margin)."""
        has_normal = len(self._replay_windows) > 0
        active_attacks = (
            [w for w in self._attack_windows if is_feedback or w[3] > 0]
            if (include_attacks and self.fn_margin_weight > 0.0)
            else []
        )
        has_attacks = len(active_attacks) > 0
        if not has_normal and not has_attacks:
            return 0.0

        if has_normal:
            batch = self._sample_replay_batch(focus_latest=focus_normal or not is_feedback)
            x_num = torch.from_numpy(np.stack([w[1] for w in batch], axis=0)).float()
            x_cat = torch.from_numpy(np.stack([w[2] for w in batch], axis=0)).long()
        if has_attacks:
            atk_recent = active_attacks[-self.batch_size :]
            ax_num = torch.from_numpy(np.stack([w[1] for w in atk_recent], axis=0)).float()
            ax_cat = torch.from_numpy(np.stack([w[2] for w in atk_recent], axis=0)).long()
            mse_margin = self._mse_margin_target()
            use_maha_margin = self.scoring_mode == "mahalanobis" and self.has_mahalanobis_stats
            if use_maha_margin:
                assert self._maha_mu is not None and self._maha_precision is not None
                mu_t = torch.from_numpy(self._maha_mu).float()
                prec_t = torch.from_numpy(self._maha_precision).float()
                maha_margin = self._maha_margin_target()

        orig_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        if is_feedback and self.feedback_lr_scale != 1.0:
            for pg, base_lr in zip(self.optimizer.param_groups, orig_lrs):
                pg["lr"] = base_lr * self.feedback_lr_scale

        self.model.train()
        loss_val = 0.0
        try:
            for _ in range(steps):
                self.optimizer.zero_grad()
                loss = torch.tensor(0.0)
                if has_normal:
                    recon = self.model(x_num, x_cat)
                    loss = loss + self._criterion(recon, x_num)
                if has_attacks:
                    a_recon = self.model(ax_num, ax_cat)
                    a_mse = torch.mean((a_recon - ax_num) ** 2, dim=(1, 2))
                    mse_hinge = torch.relu(mse_margin - a_mse).mean()
                    if use_maha_margin:
                        a_last_res = a_recon[:, -1, :] - ax_num[:, -1, :]
                        diff = a_last_res - mu_t
                        a_maha = torch.clamp((diff @ prec_t * diff).sum(dim=-1), min=0.0)
                        maha_hinge = torch.relu(maha_margin - a_maha).mean() / max(maha_margin, 1.0)
                        margin_loss = 0.5 * maha_hinge + 0.5 * mse_hinge
                    else:
                        margin_loss = mse_hinge
                    loss = loss + self.fn_margin_weight * margin_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                loss_val = float(loss.item())
        finally:
            if is_feedback and self.feedback_lr_scale != 1.0:
                for pg, base_lr in zip(self.optimizer.param_groups, orig_lrs):
                    pg["lr"] = base_lr
            self.model.eval()

        if not is_feedback:
            self._tick_attack_ttl()
        self.train_steps += 1
        self.last_train_loss = loss_val
        return loss_val

    def _clear_all_baselines(self) -> None:
        self._adaptive_mse_buffer.clear()
        self._adaptive_mse_ids.clear()
        self._adaptive_maha_buffer.clear()
        self._adaptive_maha_ids.clear()
        self._res_buffer.clear()
        self._res_ids.clear()
        self._calibrated_mse_errors = np.empty(0, dtype=np.float64)
        self._calibrated_maha_errors = np.empty(0, dtype=np.float64)
        self._maha_mu = None
        self._maha_precision = None

    def _recalibrate_baseline(self) -> None:
        """Snapshot the post-warmup model's frozen static anchor distribution on clean replay windows."""
        if not self._replay_windows:
            self._clear_all_baselines()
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
        self._adaptive_mse_ids.clear()
        self._res_buffer.clear()
        self._res_ids.clear()
        for w, err, res in zip(windows, mse_errs, residuals):
            if math.isfinite(float(err)):
                self._adaptive_mse_buffer.append(float(err))
                self._adaptive_mse_ids.append(w[3])
                self._res_buffer.append(res)
                self._res_ids.append(w[3])
        self._calibrated_mse_errors = np.asarray(self._adaptive_mse_buffer, dtype=np.float64)

        self._update_mahalanobis_stats()
        self._adaptive_maha_buffer.clear()
        self._adaptive_maha_ids.clear()
        if self.has_mahalanobis_stats:
            for res, w_ids in zip(self._res_buffer, self._res_ids):
                d = self._maha_distance(res)
                if d is not None and math.isfinite(d):
                    self._adaptive_maha_buffer.append(d)
                    self._adaptive_maha_ids.append(w_ids)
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

    @staticmethod
    def _filter_pair(
        vals: deque,
        ids: deque[tuple[int, ...]],
        event_index: int,
    ) -> tuple[deque, deque[tuple[int, ...]]]:
        kept_v = deque(maxlen=vals.maxlen)
        kept_i = deque(maxlen=ids.maxlen)
        for v, w_ids in zip(vals, ids):
            if event_index not in w_ids:
                kept_v.append(v)
                kept_i.append(w_ids)
        return kept_v, kept_i

    def _purge_from_normal(self, event_index: int, *, include_contaminated: bool = False) -> bool:
        """Remove an event (and optionally any subsequent contaminated windows) from normal buffers."""
        before_len = len(self._replay_windows)
        if include_contaminated:
            self._replay_windows = deque(
                (w for w in self._replay_windows if event_index not in w[3]),
                maxlen=self.replay_buffer_size,
            )
            self._adaptive_mse_buffer, self._adaptive_mse_ids = self._filter_pair(
                self._adaptive_mse_buffer, self._adaptive_mse_ids, event_index
            )
            self._adaptive_maha_buffer, self._adaptive_maha_ids = self._filter_pair(
                self._adaptive_maha_buffer, self._adaptive_maha_ids, event_index
            )
            self._res_buffer, self._res_ids = self._filter_pair(
                self._res_buffer, self._res_ids, event_index
            )
        else:
            self._replay_windows = deque(
                (w for w in self._replay_windows if w[0] != event_index),
                maxlen=self.replay_buffer_size,
            )
        return len(self._replay_windows) < before_len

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
        """Apply SOC analyst verdict ('default', 'false_positive', 'false_negative') without in-sample recalibration."""
        norm_tag = str(tag).strip().lower()
        if norm_tag not in ANALYST_TAGS:
            raise ValueError(f"Unsupported analyst tag {tag!r}. Expected one of {ANALYST_TAGS}.")
        if event_index not in self._event_records:
            raise KeyError(f"Event index {event_index} is not in detector history.")

        rec = self._event_records[event_index]
        num_seq: np.ndarray = rec["num_seq"]
        cat_seq: np.ndarray = rec["cat_seq"]
        win_ids: tuple[int, ...] = rec["window_ids"]
        prev_tag = self._feedback_tags.get(event_index, "default")

        mse_before, _, score_before = self._score_window(num_seq, cat_seq)
        threshold_before = float(self.tier_thresholds["ALERT"])
        train_loss: float | None = None

        if prev_tag == norm_tag:
            action = "confirmed_default" if norm_tag == "default" else "already_tagged"
        elif norm_tag == "false_negative":
            # Missed attack: purge event + contaminated subsequent windows, penalize via TTL-bounded margin
            self._purge_from_normal(event_index, include_contaminated=True)
            self._purge_from_attacks(event_index)
            if not self._replay_windows:
                self._clear_all_baselines()
            else:
                self._update_mahalanobis_stats()
            self._attack_windows.append((event_index, num_seq.copy(), cat_seq.copy(), self.fn_ttl))
            train_loss = self._online_train_step(
                steps=self.feedback_grad_steps,
                is_feedback=True,
                focus_normal=False,
                include_attacks=True,
            )
            self._feedback_tags[event_index] = norm_tag
            action = "purged_and_penalized_fn"
        elif norm_tag == "false_positive":
            # Benign false alarm: remove from attacks, admit to normal replay, train with scaled LR
            self._purge_from_attacks(event_index)
            self._purge_from_normal(event_index, include_contaminated=False)
            self._replay_windows.append((event_index, num_seq.copy(), cat_seq.copy(), win_ids))
            train_loss = self._online_train_step(
                steps=self.feedback_grad_steps,
                is_feedback=True,
                focus_normal=True,
                include_attacks=False,
            )
            self._feedback_tags[event_index] = norm_tag
            action = "trained_fp_as_normal"
        else:
            # Revert prior FP/FN override back to default (TP / TN)
            if prev_tag == "false_negative":
                self._purge_from_attacks(event_index)
                if rec["trained_as_normal"]:
                    self._replay_windows.append((event_index, num_seq.copy(), cat_seq.copy(), win_ids))
            elif prev_tag == "false_positive" and not rec["trained_as_normal"]:
                self._purge_from_normal(event_index, include_contaminated=False)
            if not self._replay_windows:
                self._clear_all_baselines()
            else:
                self._update_mahalanobis_stats()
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
            self._window_ids.clear()
        return count

    def score_event(self, event: LoginEvent) -> SIEMAlert:
        """Prequential step: test incoming LoginEvent first, then update model weights on normal windows."""
        if not self.is_initialized:
            return self._score_cold_event(event)
        t0 = time.perf_counter()
        raw_feats, raw_num, scaled_num, cat_vec = self._encode_event(event)
        self._window_num.append(scaled_num)
        self._window_cat.append(cat_vec)
        self._window_ids.append(self._event_counter)
        window_ids = tuple(self._window_ids)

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
            active_thresholds = self.tier_thresholds
            decision = decide_window(
                score,
                percentile,
                val_mean,
                val_std,
                features=raw_feats,
                config=self.decision_config,
                thresholds=active_thresholds,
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
            self._window_ids.pop()

        model_updated = False
        train_loss: float | None = None
        should_train = math.isfinite(score) and (
            (phase == "WARMUP" and decision["tier"] not in ("ALERT", "BLOCK"))
            or (phase == "MONITORING" and decision["tier"] == "ALLOW")
        )
        if should_train:
            self._replay_windows.append((self._event_counter, num_seq.copy(), cat_seq.copy(), window_ids))
            grad_steps = self.warmup_grad_steps if phase == "WARMUP" else self.online_grad_steps
            if grad_steps > 0:
                train_loss = self._online_train_step(steps=grad_steps)
                model_updated = True

            if phase == "WARMUP":
                if math.isfinite(mse_score):
                    self._adaptive_mse_buffer.append(mse_score)
                    self._adaptive_mse_ids.append(window_ids)
                    self._res_buffer.append(last_res)
                    self._res_ids.append(window_ids)
            else:
                if math.isfinite(mse_score) and (self.adaptive_threshold or not self.has_mahalanobis_stats):
                    if self.adaptive_threshold:
                        self._adaptive_mse_buffer.append(mse_score)
                        self._adaptive_mse_ids.append(window_ids)
                    self._res_buffer.append(last_res)
                    self._res_ids.append(window_ids)
                    self._normal_updates_since_maha += 1
                    if self._normal_updates_since_maha >= 5 or (
                        not self.has_mahalanobis_stats and len(self._res_buffer) >= 10
                    ):
                        self._update_mahalanobis_stats()
                        self._normal_updates_since_maha = 0
                    if self.adaptive_threshold and maha_score is not None and math.isfinite(maha_score):
                        self._adaptive_maha_buffer.append(maha_score)
                        self._adaptive_maha_ids.append(window_ids)

        # Cache scored window so SOC analysts can retroactively tag FP / FN / TP-TN
        self._event_records[self._event_counter] = {
            "event_index": self._event_counter,
            "num_seq": num_seq.copy(),
            "cat_seq": cat_seq.copy(),
            "window_ids": window_ids,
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
    threshold_clamp_min: float = 0.5,
    threshold_clamp_max: float = 3.0,
    fn_ttl: int = 20,
    feedback_lr_scale: float = 0.5,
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
        threshold_clamp_min=threshold_clamp_min,
        threshold_clamp_max=threshold_clamp_max,
        fn_ttl=fn_ttl,
        feedback_lr_scale=feedback_lr_scale,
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
