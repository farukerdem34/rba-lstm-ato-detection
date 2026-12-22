"""Profile-driven prequential online-learning StreamingDetector and warmup preprocessing."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from core.decision import DecisionConfig, decide_window
from core.evaluate import compute_empirical_percentiles
from core.explain import explain_window, scaler_from_meta
from core.features import CausalStreamState, FeatureEngine
from core.model import LSTMAutoencoder
from core.presets import rba_dataset_profile
from core.schema import DatasetProfile
from core.siem.drift import (
    MultiEventPersistenceTracker,
    TimeDecayedStats,
    UndoableChangePointDetector,
    compute_outlier_derate_weight,
)
from core.siem.schema import ANALYST_TAGS, EventRecord, SIEMAlert
from core.train import _fit_mahalanobis_stats


def preprocess_siem_stream(
    parquet_path: str,
    profile: DatasetProfile,
    *,
    output_dir: str | None = None,
    seq_len: int = 10,
    warmup_events: int = 30,
    fail_window: int = 5,
    fast_switch_sec: int = 7200,
) -> dict[str, Any]:
    """Fit causal SIEM-only scaler & vocab on the initial warm-up prefix for any DatasetProfile."""
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if warmup_events < 2:
        raise ValueError(f"warmup_events must be >= 2, got {warmup_events}")

    import polars as pl  # lazy: research extra

    from core.preprocess import build_features, load_sorted_entity_parquet

    raw_df = load_sorted_entity_parquet(parquet_path, profile)
    total_rows = raw_df.height
    if total_rows == 0:
        raise ValueError(f"Parquet file '{parquet_path}' has no rows.")

    entity_id = (
        str(raw_df[profile.entity_col][0])
        if (profile.entity_col and profile.entity_col in raw_df.columns and total_rows > 0)
        else Path(parquet_path).stem
    )

    df, num_cols, cat_cols = build_features(
        raw_df,
        profile,
        fail_window=fail_window,
        fast_switch_sec=fast_switch_sec,
    )

    effective_warmup = max(1, min(int(warmup_events), total_rows))
    warmup_df = df.slice(0, effective_warmup)

    scaler = StandardScaler()
    scaler.fit(warmup_df.select(num_cols).to_numpy().astype(np.float64))
    scaler.scale_ = np.maximum(scaler.scale_, np.maximum(1e-3, 1e-4 * np.abs(scaler.mean_)))

    vocab: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        uniq = warmup_df[col].cast(pl.String).unique().sort().to_list()
        vocab[col] = {val: idx + 1 for idx, val in enumerate(uniq)}
    cat_dims = [len(vocab[col]) + 1 for col in cat_cols]

    siem_meta: dict[str, Any] = {
        "input_parquet": os.path.abspath(parquet_path),
        "profile_id": profile.profile_id,
        "profile_hash": profile.schema_hash(),
        "profile": profile.to_dict(),
        "entity_id": entity_id,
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
            json.dump(siem_meta, f, ensure_ascii=False, indent=2)

    return siem_meta


def load_siem_meta(siem_dir: str) -> dict[str, Any]:
    """Load SIEM-only preprocessing metadata from siem_meta.json."""
    with open(os.path.join(siem_dir, "siem_meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _encode_fields(fields: dict[str, Any] | None) -> dict[str, Any] | None:
    if fields is None:
        return None
    out: dict[str, Any] = {}
    for k, v in fields.items():
        if isinstance(v, datetime):
            out[k] = {"__datetime__": v.isoformat()}
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _decode_fields(fields: dict[str, Any] | None) -> dict[str, Any] | None:
    if fields is None:
        return None
    out: dict[str, Any] = {}
    for k, v in fields.items():
        if isinstance(v, dict) and "__datetime__" in v and len(v) == 1:
            out[k] = datetime.fromisoformat(v["__datetime__"])
        else:
            out[k] = v
    return out


STATE_SCHEMA_VERSION = 1
_CONFIG_KEYS = (
    "hidden_dim", "num_layers", "dropout", "rnn_type", "lr", "seed", "sigma", "scoring_mode",
    "decision_mode", "enable_rule_escalation", "adaptive_threshold", "adaptive_window",
    "replay_buffer_size", "batch_size", "warmup_grad_steps", "online_grad_steps", "feedback_grad_steps",
    "fn_margin_weight", "threshold_clamp_min", "threshold_clamp_max", "fn_ttl", "feedback_lr_scale",
    "max_event_history", "max_cat_vocab", "lang", "dedup_cache_size", "out_of_order_policy",
)
_FITTED_META_KEYS = ("cat_dims", "vocab", "scaler_mean", "scaler_scale", "scaler_var")


class StreamingDetector:
    """Prequential online-learning LSTM/GRU detector driven by DatasetProfile."""

    def __init__(
        self,
        siem_meta: dict[str, Any] | None = None,
        *,
        profile: DatasetProfile | None = None,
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
        lang: str = "en",
        dedup_cache_size: int = 10_000,
        out_of_order_policy: str = "allow",
        decay_half_life_sec: float = 14.0 * 86_400.0,
        enable_change_point: bool = True,
        enable_persistence_tracker: bool = True,
        enable_outlier_derating: bool = True,
        enable_progressive_cold_start: bool = True,
    ) -> None:
        # Cold start (siem_meta=None): scaler/vocab/model are deferred-fit on the first clean warmup events.
        self._cold_start: bool = siem_meta is None
        self.max_cat_vocab: int = max(1, int(max_cat_vocab))
        self.lang: str = lang
        if out_of_order_policy not in ("score_only", "drop", "allow"):
            raise ValueError(
                f"out_of_order_policy must be 'score_only', 'drop', or 'allow', got {out_of_order_policy!r}"
            )
        self.dedup_cache_size: int = max(0, int(dedup_cache_size))
        self.out_of_order_policy: str = out_of_order_policy
        if siem_meta is None:
            if int(seq_len) < 2:
                raise ValueError(f"seq_len must be >= 2, got {seq_len}")
            if int(warmup_events) < 2:
                raise ValueError(f"warmup_events must be >= 2, got {warmup_events}")
            resolved_profile = profile if profile is not None else rba_dataset_profile()
            fe = FeatureEngine(
                resolved_profile,
                fail_window=int(fail_window),
                fast_switch_sec=int(fast_switch_sec),
            )
            siem_meta = {
                "profile_id": resolved_profile.profile_id,
                "profile_hash": resolved_profile.schema_hash(),
                "profile": resolved_profile.to_dict(),
                "seq_len": int(seq_len),
                "warmup_events": int(warmup_events),
                "fail_window": int(fail_window),
                "fast_switch_sec": int(fast_switch_sec),
                "num_cols": list(fe.num_cols),
                "cat_cols": list(fe.cat_cols),
            }
        self.meta: dict[str, Any] = dict(siem_meta)
        self.profile: DatasetProfile = (
            profile if profile is not None else DatasetProfile.from_dict(self.meta["profile"])
        )
        self.num_cols: list[str] = list(self.meta["num_cols"])
        self.cat_cols: list[str] = list(self.meta["cat_cols"])
        self.seq_len: int = int(self.meta.get("seq_len", 10))
        self.warmup_events: int = max(1, int(self.meta.get("warmup_events", 30)))
        self.fail_window: int = int(self.meta.get("fail_window", 5))
        self.fast_switch_sec: int = int(self.meta.get("fast_switch_sec", 7200))
        self._load_fitted_meta()
        if not self._cold_start and self.scaler is None:
            raise ValueError("siem_meta is missing scaler_mean or scaler_scale.")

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
        self.decay_half_life_sec: float = float(decay_half_life_sec)
        self.enable_change_point: bool = bool(enable_change_point)
        self.enable_persistence_tracker: bool = bool(enable_persistence_tracker)
        self.enable_outlier_derating: bool = bool(enable_outlier_derating)
        self.enable_progressive_cold_start: bool = bool(enable_progressive_cold_start)

        self._criterion = nn.MSELoss()
        self.feature_state = FeatureEngine(
            self.profile,
            fail_window=self.fail_window,
            fast_switch_sec=self.fast_switch_sec,
        ).create_stream_state()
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
    def from_cold_start(
        cls,
        profile: DatasetProfile | None = None,
        **kwargs: Any,
    ) -> StreamingDetector:
        """Create a Parquet-free detector that deferred-fits scaler, vocab and model on live warmup events."""
        return cls(None, profile=profile, **kwargs)

    @property
    def is_initialized(self) -> bool:
        """True once scaler, vocab and model are fitted (always True when built from ``siem_meta``)."""
        return self.scaler is not None

    def _load_fitted_meta(self) -> None:
        scaler = scaler_from_meta(self.meta)
        if scaler is not None:
            self.cat_dims: list[int] = list(self.meta["cat_dims"])
            self.vocab: dict[str, dict[str, int]] = self.meta["vocab"]
            self.scaler: StandardScaler | None = scaler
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
            "last_baseline_fields": _encode_fields(self._last_baseline_fields),
            "feedback_tags": [[k, v] for k, v in self._feedback_tags.items()],
            "rng_state": self._rng.bit_generator.state,
            "feature_state": self.feature_state.to_state_dict(),
            "window_ids": list(self._window_ids),
            "replay_meta": [[w[0], list(w[3])] for w in self._replay_windows],
            "attack_meta": [[w[0], w[3]] for w in self._attack_windows],
            "anchor_meta": [[w[0], list(w[3])] for w in self._anchor_windows],
            "anchor_capacity": self._anchor_capacity,
            "drift_ewma": self._drift_ewma,
            "drift_ewma_var": self._drift_ewma_var,
            "drift_detected_count": self._drift_detected_count,
            "in_drift_recovery": self._in_drift_recovery,
            "reg_weight": self._reg_weight,
            "seen_event_ids": list(self._seen_event_ids.keys()),
            "duplicates_skipped": self.duplicates_skipped,
            "out_of_order_events": self.out_of_order_events,
            "decay_half_life_sec": self.decay_half_life_sec,
            "enable_change_point": self.enable_change_point,
            "enable_persistence_tracker": self.enable_persistence_tracker,
            "enable_outlier_derating": self.enable_outlier_derating,
            "enable_progressive_cold_start": self.enable_progressive_cold_start,
            "change_point": self._change_point.to_dict(),
            "cp_snapshot_b64": (
                base64.b64encode(self._cp_snapshot_bytes).decode("ascii")
                if (self._change_point.in_probation and self._cp_snapshot_bytes is not None)
                else None
            ),
            "persistence_tracker": self._persistence_tracker.to_dict(),
            "decayed_mse_stats": self._decayed_mse_stats.to_dict(),
            "decayed_maha_stats": self._decayed_maha_stats.to_dict(),
            "adaptive_mse_buffer": list(self._adaptive_mse_buffer),
            "adaptive_mse_ids": [list(x) for x in self._adaptive_mse_ids],
            "adaptive_maha_buffer": list(self._adaptive_maha_buffer),
            "adaptive_maha_ids": [list(x) for x in self._adaptive_maha_ids],
            "res_ids": [list(x) for x in self._res_ids],
            "cold_meta": [[eid, cats] for eid, _, cats in self._cold_buffer],
            "records_meta": [
                [
                    r["event_index"],
                    list(r["window_ids"]),
                    r["tier"],
                    bool(r["trained_as_normal"]),
                    bool(r.get("popped_from_window", False)),
                    _encode_fields(r.get("event_fields")),
                ]
                for r in records
            ],
        }
        tensors: dict[str, Any] = {
            "window_num": [t(x) for x in self._window_num],
            "window_cat": [t(x) for x in self._window_cat],
            "replay_num": [t(w[1]) for w in self._replay_windows],
            "replay_cat": [t(w[2]) for w in self._replay_windows],
            "attack_num": [t(w[1]) for w in self._attack_windows],
            "attack_cat": [t(w[2]) for w in self._attack_windows],
            "anchor_num": [t(w[1]) for w in self._anchor_windows],
            "anchor_cat": [t(w[2]) for w in self._anchor_windows],
            "slow_weights": (
                None
                if self._slow_weights is None
                else {k: v.detach().cpu().clone() for k, v in self._slow_weights.items()}
            ),
            "res_buffer": [t(x) for x in self._res_buffer],
            "calibrated_mse": t(self._calibrated_mse_errors),
            "calibrated_maha": t(self._calibrated_maha_errors),
            "maha_mu": None if self._maha_mu is None else t(self._maha_mu),
            "maha_precision": None if self._maha_precision is None else t(self._maha_precision),
            "cold_raw": [t(raw) for _, raw, _ in self._cold_buffer],
            "record_num": [t(r["num_seq"]) for r in records],
            "record_cat": [t(r["cat_seq"]) for r in records],
            "record_scaled_num": [t(r["scaled_num"]) for r in records],
            "record_cat_vec": [t(r["cat_vec"]) for r in records],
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
    def from_state(cls, payload: bytes) -> StreamingDetector:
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
        profile = DatasetProfile.from_dict(meta["profile"])
        if state["initialized"]:
            det = cls(meta, profile=profile, **cfg)
        else:
            det = cls(
                None,
                profile=profile,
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
        det._last_baseline_fields = _decode_fields(state.get("last_baseline_fields"))
        det._feedback_tags = {int(k): v for k, v in state["feedback_tags"]}
        det._rng.bit_generator.state = state["rng_state"]
        det.feature_state = CausalStreamState.from_state_dict(state["feature_state"], profile=det.profile)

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
        det._anchor_windows = [
            (int(eid), a(n), a(c), tuple(ids))
            for (eid, ids), n, c in zip(
                state.get("anchor_meta", []), tens.get("anchor_num", []), tens.get("anchor_cat", [])
            )
        ]
        det._anchor_capacity = int(state.get("anchor_capacity", det._anchor_capacity))
        det._drift_ewma = state.get("drift_ewma")
        det._drift_ewma_var = float(state.get("drift_ewma_var", 0.0))
        det._drift_detected_count = int(state.get("drift_detected_count", 0))
        det._in_drift_recovery = int(state.get("in_drift_recovery", 0))
        det._reg_weight = float(state.get("reg_weight", det._reg_weight))
        det._seen_event_ids = OrderedDict((str(eid), None) for eid in state.get("seen_event_ids", []))
        det.duplicates_skipped = int(state.get("duplicates_skipped", 0))
        det.out_of_order_events = int(state.get("out_of_order_events", 0))
        det.decay_half_life_sec = float(state.get("decay_half_life_sec", 14.0 * 86_400.0))
        det.enable_change_point = bool(state.get("enable_change_point", True))
        det.enable_persistence_tracker = bool(state.get("enable_persistence_tracker", True))
        det.enable_outlier_derating = bool(state.get("enable_outlier_derating", True))
        det.enable_progressive_cold_start = bool(state.get("enable_progressive_cold_start", True))
        if "change_point" in state:
            det._change_point = UndoableChangePointDetector.from_dict(state["change_point"])
        cp_b64 = state.get("cp_snapshot_b64")
        if cp_b64:
            det._cp_snapshot_bytes = base64.b64decode(cp_b64)
        elif det._change_point.in_probation:
            det._change_point.in_probation = False
            det._change_point.probation_remaining = 0
        if "persistence_tracker" in state:
            det._persistence_tracker = MultiEventPersistenceTracker.from_dict(state["persistence_tracker"])
        if "decayed_mse_stats" in state:
            det._decayed_mse_stats = TimeDecayedStats.from_dict(state["decayed_mse_stats"])
        if "decayed_maha_stats" in state:
            det._decayed_maha_stats = TimeDecayedStats.from_dict(state["decayed_maha_stats"])
        slow_w = tens.get("slow_weights")
        det._slow_weights = None if slow_w is None else {k: v.clone() for k, v in slow_w.items()}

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
        for (idx, ids, tier, trained, popped, ev_fields), n, c, s_n, c_v in zip(
            state["records_meta"],
            tens["record_num"],
            tens["record_cat"],
            tens["record_scaled_num"],
            tens["record_cat_vec"],
        ):
            det._event_records[int(idx)] = {
                "event_index": int(idx),
                "num_seq": a(n),
                "cat_seq": a(c),
                "scaled_num": a(s_n),
                "cat_vec": a(c_v),
                "event_fields": _decode_fields(ev_fields),
                "popped_from_window": bool(popped),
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
        self._last_baseline_fields: dict[str, Any] | None = None
        self._drift_ewma: float | None = None
        self._drift_ewma_var: float = 0.0
        self._drift_detected_count: int = 0
        self._in_drift_recovery: int = 0
        self._anchor_windows: list[tuple[int, np.ndarray, np.ndarray, tuple[int, ...]]] = []
        self._anchor_capacity: int = min(32, max(4, self.replay_buffer_size // 8))
        self._slow_weights: dict[str, torch.Tensor] | None = None
        self._reg_weight: float = 1e-4
        self._seen_event_ids: OrderedDict[str, None] = OrderedDict()
        self.duplicates_skipped: int = 0
        self.out_of_order_events: int = 0
        self._change_point = UndoableChangePointDetector()
        self._persistence_tracker = MultiEventPersistenceTracker()
        self._decayed_mse_stats = TimeDecayedStats(decay_half_life_sec=self.decay_half_life_sec)
        self._decayed_maha_stats = TimeDecayedStats(decay_half_life_sec=self.decay_half_life_sec)
        self._cp_snapshot_bytes: bytes | None = None
        self._last_outlier_weight: float = 1.0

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
        if self.adaptive_threshold:
            std = max(std, 0.15 * abs(mean))
        return {
            "MFA": mean + cfg.sigma_mfa * std,
            "ALERT": mean + cfg.sigma_alert * std,
            "BLOCK": mean + cfg.sigma_block * std,
        }

    @property
    def tier_thresholds(self) -> dict[str, float]:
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
    def last_timestamp(self) -> datetime:
        return self._last_timestamp or datetime.now(UTC).replace(tzinfo=None)

    @property
    def last_baseline_fields(self) -> dict[str, Any] | None:
        return dict(self._last_baseline_fields) if self._last_baseline_fields is not None else None

    def reset_state(self) -> None:
        self._init_fresh_state()

    def _fit_cold_start(self) -> None:
        """Deferred fit: scaler + capped vocab on clean warmup buffer, then initial training and baseline."""
        buf = self._cold_buffer
        raw = np.stack([b[1] for b in buf], axis=0)
        scaler = StandardScaler()
        scaler.fit(raw)  # zero-variance columns get scale_=1.0 (no NaN/Inf)
        scaler.scale_ = np.maximum(scaler.scale_, np.maximum(1e-3, 1e-4 * np.abs(scaler.mean_)))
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
            if self.cat_cols:
                cat_vec = np.array(
                    [self.vocab[c].get(str(cat_vals[c]), 0) for c in self.cat_cols],
                    dtype=np.int64,
                )
            else:
                cat_vec = np.zeros(0, dtype=np.int64)
            self._window_cat.append(cat_vec)
            self._window_ids.append(eid)
            num_seq, cat_seq = self._current_sequences()
            if len(self._replay_windows) == self.replay_buffer_size:
                evicted = self._replay_windows[0]
                if len(self._anchor_windows) < self._anchor_capacity:
                    self._anchor_windows.append(evicted)
                elif self._rng.random() < 0.1:
                    r_idx = int(self._rng.integers(0, len(self._anchor_windows)))
                    self._anchor_windows[r_idx] = evicted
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

    def _score_cold_event(self, event: EventRecord) -> SIEMAlert:
        """Pre-fit warmup step: rule-only decision; buffer raw features of non-ALERT/BLOCK events."""
        t0 = time.perf_counter()
        raw_feats, cat_vals = self.feature_state.update_and_extract(event.fields, timestamp=event.timestamp)
        raw_num = np.array([raw_feats[col] for col in self.num_cols], dtype=np.float64)
        self._last_timestamp = event.timestamp
        decision = decide_window(
            0.0,
            0.0,
            0.0,
            0.0,
            features=raw_feats,
            config=self.decision_config,
            custom_rules=self.profile.rules,
        )
        clean = decision["tier"] not in ("ALERT", "BLOCK")  # poisoning guard
        if clean:
            self._last_baseline_fields = dict(event.fields)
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
            dataset_id=self.profile.profile_id,
            is_warmup_padded=True,
            phase="WARMUP",
            model_updated=clean and self.is_initialized,
            train_loss=self.last_train_loss if clean and self.is_initialized else None,
            suppressed=bool(decision.get("suppressed", False)),
            suppressed_by=list(decision.get("suppressed_by", [])),
            annotations=list(decision.get("annotations", [])),
        )
        self._event_counter += 1
        return alert

    def _encode_event(self, event: EventRecord) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
        raw_feats, cat_vals = self.feature_state.update_and_extract(event.fields, timestamp=event.timestamp)
        raw_num = np.array([raw_feats[col] for col in self.num_cols], dtype=np.float64)
        scaled_num = self.scaler.transform(raw_num.reshape(1, -1))[0].astype(np.float32)
        if self.cat_cols:
            cat_vec = np.array(
                [self.vocab[col].get(str(cat_vals[col]), 0) for col in self.cat_cols],
                dtype=np.int64,
            )
        else:
            cat_vec = np.zeros(0, dtype=np.int64)
        self._last_timestamp = event.timestamp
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
        """Sample a recency- and diversity-balanced mini-batch from replay windows (SCL, arXiv:2603.01677)."""
        buf = list(self._replay_windows)
        n = len(buf)
        if n <= self.batch_size:
            return buf
        if focus_latest and n >= self.batch_size * 2:
            recent_k = min(self.batch_size, max(2, self.batch_size // 4))
            recent_start = max(0, n - max(recent_k * 2, self.batch_size))
            recent_pool = np.arange(recent_start, n - 1)
            if len(recent_pool) >= recent_k - 1 and recent_k > 1:
                recent_idxs = list(self._rng.choice(recent_pool, size=recent_k - 1, replace=False)) + [n - 1]
            else:
                recent_idxs = [n - 1]
            recent_set = {int(i) for i in recent_idxs}
            older_pool = np.array([i for i in range(n) if i not in recent_set])
            anchor_samples: list[tuple[int, np.ndarray, np.ndarray, tuple[int, ...]]] = []
            avail_slots = self.batch_size - len(recent_idxs)
            if self._anchor_windows and avail_slots > 0:
                ak = min(2, len(self._anchor_windows), avail_slots)
                a_idxs = self._rng.choice(len(self._anchor_windows), size=ak, replace=False)
                anchor_samples = [self._anchor_windows[int(i)] for i in a_idxs]
            diverse_k = self.batch_size - len(recent_idxs) - len(anchor_samples)
            older_samples = (
                [buf[int(i)] for i in self._rng.choice(older_pool, size=diverse_k, replace=False)]
                if diverse_k > 0 and len(older_pool) >= diverse_k
                else []
            )
            return anchor_samples + older_samples + [buf[int(i)] for i in recent_idxs]
        if focus_latest:
            idxs = self._rng.choice(n - 1, size=self.batch_size - 1, replace=False)
            return [buf[int(i)] for i in idxs] + [buf[-1]]
        idxs = self._rng.choice(n, size=self.batch_size, replace=False)
        return [buf[int(i)] for i in idxs]

    def _restore_cp_snapshot(self) -> None:
        if self._cp_snapshot_bytes is None:
            return
        restored = StreamingDetector.from_state(self._cp_snapshot_bytes)
        if self.model is not None and restored.model is not None:
            self.model.load_state_dict(restored.model.state_dict())
            self.optimizer.load_state_dict(restored.optimizer.state_dict())
        self._adaptive_mse_buffer = restored._adaptive_mse_buffer
        self._adaptive_maha_buffer = restored._adaptive_maha_buffer
        self._decayed_mse_stats = restored._decayed_mse_stats
        self._decayed_maha_stats = restored._decayed_maha_stats
        self._replay_windows = restored._replay_windows
        self._cp_snapshot_bytes = None
        self._change_point.consume_snapshot()
        self._in_drift_recovery = 0

    def _update_drift_detector(self, score: float) -> bool:
        """EWMA drift detector to boost plasticity on concept drift (SCL, arXiv:2603.01677)."""
        alpha = 0.05
        if self._drift_ewma is None:
            self._drift_ewma = score
            return False
        diff = score - self._drift_ewma
        drifted = self._drift_ewma_var > 0.0 and diff > 3.0 * float(np.sqrt(self._drift_ewma_var))
        self._drift_ewma = (1.0 - alpha) * self._drift_ewma + alpha * score
        self._drift_ewma_var = (1.0 - alpha) * self._drift_ewma_var + alpha * (diff * diff)
        if drifted:
            self._drift_detected_count += 1
            self._in_drift_recovery = 5
        return drifted

    def _tick_attack_ttl(self) -> None:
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
        sample_weight: float = 1.0,
    ) -> float:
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
        lr_scale = 1.0
        if is_feedback and self.feedback_lr_scale != 1.0:
            lr_scale = self.feedback_lr_scale
        elif not is_feedback and self._in_drift_recovery > 0:
            lr_scale = 1.5
            self._in_drift_recovery -= 1
        if lr_scale != 1.0:
            for pg, base_lr in zip(self.optimizer.param_groups, orig_lrs):
                pg["lr"] = base_lr * lr_scale

        self.model.train()
        loss_val = 0.0
        try:
            for _ in range(steps):
                self.optimizer.zero_grad()
                loss = torch.tensor(0.0)
                if has_normal:
                    recon = self.model(x_num, x_cat)
                    loss = loss + float(sample_weight) * self._criterion(recon, x_num)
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
                if self._slow_weights is not None and not is_feedback and self._reg_weight > 0.0:
                    reg_loss = sum(
                        (p - self._slow_weights[name]).pow(2).sum()
                        for name, p in self.model.named_parameters()
                        if p.requires_grad and name in self._slow_weights
                    )
                    loss = loss + self._reg_weight * reg_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                loss_val = float(loss.item())
        finally:
            if lr_scale != 1.0:
                for pg, base_lr in zip(self.optimizer.param_groups, orig_lrs):
                    pg["lr"] = base_lr
            self.model.eval()

        if not is_feedback:
            self._tick_attack_ttl()
        self.train_steps += 1
        self.last_train_loss = loss_val
        if self._slow_weights is None:
            self._slow_weights = {
                name: p.detach().clone() for name, p in self.model.named_parameters() if p.requires_grad
            }
        elif self.train_steps % 20 == 0:
            with torch.no_grad():
                for name, p in self.model.named_parameters():
                    if p.requires_grad and name in self._slow_weights:
                        self._slow_weights[name].lerp_(p.detach(), 0.05)
        return loss_val

    def _train_fp_window(
        self,
        event_index: int,
        num_seq: np.ndarray,
        cat_seq: np.ndarray,
    ) -> float:
        """Focused normal-reconstruction update for a confirmed False Positive window.

        Mixes the FP window (65% loss weight) with a replay anchor batch (35%) so the model
        adapts rapidly to legitimate regime shifts without forgetting prior normal behavior,
        stopping early once the FP reconstruction error drops comfortably below the ALERT threshold.
        """
        fp_num = torch.from_numpy(num_seq).unsqueeze(0).float()
        fp_cat = torch.from_numpy(cat_seq).unsqueeze(0).long()

        other_windows = [w for w in self._replay_windows if w[0] != event_index]
        has_anchor = len(other_windows) > 0
        if has_anchor:
            k = min(len(other_windows), max(1, self.batch_size - 1))
            if len(other_windows) <= k:
                anchor_batch = other_windows
            else:
                idxs = self._rng.choice(len(other_windows), size=k, replace=False)
                anchor_batch = [other_windows[int(i)] for i in idxs]
            an_num = torch.from_numpy(np.stack([w[1] for w in anchor_batch], axis=0)).float()
            an_cat = torch.from_numpy(np.stack([w[2] for w in anchor_batch], axis=0)).long()

        mse_ref = (
            np.asarray(self._adaptive_mse_buffer, dtype=np.float64)
            if len(self._adaptive_mse_buffer) >= 5
            else self._calibrated_mse_errors
        )
        alert_mse_thr = float(self._thresholds_for(mse_ref)["ALERT"]) if len(mse_ref) >= 5 else 0.0
        target_mse = alert_mse_thr * 0.85 if alert_mse_thr > 0.0 else 0.0

        max_steps = max(self.feedback_grad_steps * 3, 15)
        lr_mult = max(float(self.feedback_lr_scale), 1.0)
        orig_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        if lr_mult != 1.0:
            for pg, base_lr in zip(self.optimizer.param_groups, orig_lrs):
                pg["lr"] = base_lr * lr_mult

        self.model.train()
        loss_val = 0.0
        try:
            for step_idx in range(max_steps):
                self.optimizer.zero_grad()
                fp_recon = self.model(fp_num, fp_cat)
                fp_loss = self._criterion(fp_recon, fp_num)
                if has_anchor:
                    an_recon = self.model(an_num, an_cat)
                    an_loss = self._criterion(an_recon, an_num)
                    loss = 0.65 * fp_loss + 0.35 * an_loss
                else:
                    loss = fp_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                loss_val = float(loss.item())
                if (
                    target_mse > 0.0
                    and step_idx + 1 >= self.feedback_grad_steps
                    and float(fp_loss.item()) <= target_mse
                ):
                    break
        finally:
            if lr_mult != 1.0:
                for pg, base_lr in zip(self.optimizer.param_groups, orig_lrs):
                    pg["lr"] = base_lr
            self.model.eval()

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
        self._score_normalizer = None

    def _recalibrate_baseline(self) -> None:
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
        self._score_normalizer = None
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
        before_len = len(self._replay_windows)
        if include_contaminated:
            self._replay_windows = deque(
                (w for w in self._replay_windows if event_index not in w[3]),
                maxlen=self.replay_buffer_size,
            )
            self._anchor_windows = [w for w in self._anchor_windows if event_index not in w[3]]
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
            self._anchor_windows = [w for w in self._anchor_windows if w[0] != event_index]
        return len(self._replay_windows) < before_len

    def _purge_from_attacks(self, event_index: int) -> bool:
        if not any(w[0] == event_index for w in self._attack_windows):
            return False
        self._attack_windows = deque(
            (w for w in self._attack_windows if w[0] != event_index),
            maxlen=64,
        )
        return True

    def record_feedback(self, event_index: int, tag: str) -> dict[str, Any]:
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
            self._purge_from_attacks(event_index)
            self._purge_from_normal(event_index, include_contaminated=False)
            self._replay_windows.append((event_index, num_seq.copy(), cat_seq.copy(), win_ids))
            if rec.get("popped_from_window") and event_index == self._event_counter - 1:
                self._window_num.append(rec["scaled_num"].copy())
                self._window_cat.append(rec["cat_vec"].copy())
                self._window_ids.append(event_index)
                rec["popped_from_window"] = False
            if event_index == self._event_counter - 1 and rec.get("event_fields"):
                self._last_baseline_fields = dict(rec["event_fields"])
            train_loss = self._train_fp_window(event_index, num_seq, cat_seq)
            self._recalibrate_baseline()
            self._feedback_tags[event_index] = norm_tag
            action = "trained_fp_as_normal"
        else:
            if prev_tag == "false_negative":
                self._purge_from_attacks(event_index)
                if rec["trained_as_normal"]:
                    self._replay_windows.append((event_index, num_seq.copy(), cat_seq.copy(), win_ids))
            elif prev_tag == "false_positive" and not rec["trained_as_normal"]:
                self._purge_from_normal(event_index, include_contaminated=False)
                if self._window_ids and self._window_ids[-1] == event_index:
                    self._window_num.pop()
                    self._window_cat.pop()
                    self._window_ids.pop()
                    rec["popped_from_window"] = True
            if not self._replay_windows:
                self._clear_all_baselines()
            elif prev_tag == "false_positive":
                self._recalibrate_baseline()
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

    def warmup(self, events: Iterable[EventRecord], *, populate_window: bool = True) -> int:
        count = 0
        for ev in events:
            self.score_event(ev)
            count += 1
        if not populate_window:
            self._window_num.clear()
            self._window_cat.clear()
            self._window_ids.clear()
        return count

    def _remember_event_id(self, event_id: str) -> None:
        if self.dedup_cache_size <= 0:
            return
        eid = str(event_id)
        self._seen_event_ids[eid] = None
        self._seen_event_ids.move_to_end(eid)
        while len(self._seen_event_ids) > self.dedup_cache_size:
            self._seen_event_ids.popitem(last=False)

    def _score_out_of_order(self, event: EventRecord) -> SIEMAlert:
        t0 = time.perf_counter()
        if self.out_of_order_policy == "drop" or not self.is_initialized:
            return SIEMAlert(
                event=event,
                event_index=-1,
                score=0.0,
                scoring_mode=self.scoring_mode,
                percentile=0.0,
                threshold=0.0,
                tier="ALLOW",
                tier_level=0,
                ml_tier="ALLOW",
                escalated=False,
                triggered_rules=[],
                top_reasons=[],
                inference_ms=(time.perf_counter() - t0) * 1000.0,
                dataset_id=self.profile.profile_id,
                phase=self.current_phase,
                model_updated=False,
                is_out_of_order=True,
            )

        raw_feats, raw_num_dict = self.feature_state.update_and_extract(
            event.fields, timestamp=event.timestamp, mutate=False
        )
        raw_num = np.array([raw_feats[col] for col in self.num_cols], dtype=np.float64)
        scaled_num = self.scaler.transform(raw_num.reshape(1, -1))[0].astype(np.float32)
        if self.cat_cols:
            cat_vec = np.array(
                [self.vocab[col].get(str(raw_num_dict[col]), 0) for col in self.cat_cols],
                dtype=np.int64,
            )
        else:
            cat_vec = np.zeros(0, dtype=np.int64)

        history_num = list(self._window_num)
        history_cat = list(self._window_cat)
        combined_num = (history_num + [scaled_num])[-self.seq_len :]
        combined_cat = (history_cat + [cat_vec])[-self.seq_len :]
        is_padded = len(combined_num) < self.seq_len
        if is_padded:
            pad_len = self.seq_len - len(combined_num)
            num_seq = np.concatenate(
                [np.repeat(combined_num[0][None, :], pad_len, axis=0), np.stack(combined_num, axis=0)],
                axis=0,
            )
            cat_seq = np.concatenate(
                [np.repeat(combined_cat[0][None, :], pad_len, axis=0), np.stack(combined_cat, axis=0)],
                axis=0,
            )
        else:
            num_seq = np.stack(combined_num, axis=0)
            cat_seq = np.stack(combined_cat, axis=0)

        x_num_t = torch.from_numpy(num_seq).unsqueeze(0).float()
        x_cat_t = torch.from_numpy(cat_seq).unsqueeze(0).long()
        self.model.eval()
        with torch.no_grad():
            recon = self.model(x_num_t, x_cat_t)
            mse_score = float(torch.mean((recon - x_num_t) ** 2).item())
            last_res = (recon[0, -1, :] - x_num_t[0, -1, :]).numpy().astype(np.float64)
            last_sq_err = last_res ** 2

        effective_mode = self.scoring_mode
        maha_score = self._maha_distance(last_res) if effective_mode == "mahalanobis" else None
        has_maha = len(self._adaptive_maha_buffer) >= 5 or len(self._calibrated_maha_errors) >= 5
        if effective_mode == "mahalanobis" and maha_score is not None and has_maha:
            score = maha_score
        else:
            effective_mode = "mse"
            score = mse_score

        val_errs = self.active_val_errors
        if len(val_errs) >= 5 and self.current_phase == "MONITORING":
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
                thresholds=self.tier_thresholds,
                custom_rules=self.profile.rules,
            )
            threshold = self.tier_thresholds["ALERT"]
        else:
            percentile = 0.0
            threshold = 0.0
            decision = decide_window(
                0.0,
                0.0,
                0.0,
                0.0,
                features=raw_feats,
                config=self.decision_config,
                custom_rules=self.profile.rules,
            )

        reasons = explain_window(
            last_sq_err,
            self.num_cols,
            raw_values_row=raw_num,
            top_k=3,
            lang=self.lang,
        )
        return SIEMAlert(
            event=event,
            event_index=-1,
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
            inference_ms=(time.perf_counter() - t0) * 1000.0,
            dataset_id=self.profile.profile_id,
            is_warmup_padded=is_padded,
            phase=self.current_phase,
            model_updated=False,
            is_out_of_order=True,
            suppressed=bool(decision.get("suppressed", False)),
            suppressed_by=list(decision.get("suppressed_by", [])),
            annotations=list(decision.get("annotations", [])),
        )

    def score_event(self, event: EventRecord) -> SIEMAlert:
        """Prequential step: test incoming EventRecord first, then update model weights on normal windows."""
        if self.dedup_cache_size > 0 and str(event.event_id) in self._seen_event_ids:
            self.duplicates_skipped += 1
            self._seen_event_ids.move_to_end(str(event.event_id))
            return SIEMAlert(
                event=event,
                event_index=-1,
                score=0.0,
                scoring_mode=self.scoring_mode,
                percentile=0.0,
                threshold=0.0,
                tier="ALLOW",
                tier_level=0,
                ml_tier="ALLOW",
                escalated=False,
                triggered_rules=[],
                top_reasons=[],
                inference_ms=0.0,
                dataset_id=self.profile.profile_id,
                phase=self.current_phase,
                model_updated=False,
                is_duplicate=True,
            )

        if (
            self.out_of_order_policy != "allow"
            and self._last_timestamp is not None
            and event.timestamp < self._last_timestamp
        ):
            self.out_of_order_events += 1
            self._remember_event_id(event.event_id)
            return self._score_out_of_order(event)

        self._remember_event_id(event.event_id)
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

        # 1. TEST FIRST (strictly prequential)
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
                custom_rules=self.profile.rules,
            )
        else:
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
                custom_rules=self.profile.rules,
            )

        reasons = explain_window(
            last_sq_err,
            self.num_cols,
            raw_values_row=raw_num,
            top_k=3,
            lang=self.lang,
        )
        threshold = self.tier_thresholds["ALERT"] if len(val_errs) >= 5 else 0.0

        # Progressive 3-stage cold-start severity ceiling (unescalated ML tiers only)
        if phase == "WARMUP" and self.enable_progressive_cold_start and not decision["escalated"]:
            stage1_end = max(1, self.warmup_events // 3)
            stage2_end = max(stage1_end + 1, (2 * self.warmup_events) // 3)
            if self._event_counter < stage1_end:
                max_lvl, max_tier = 0, "ALLOW"
            elif self._event_counter < stage2_end:
                max_lvl, max_tier = 1, "MFA"
            else:
                max_lvl, max_tier = 2, "ALERT"
            if int(decision["tier_level"]) > max_lvl:
                decision["tier_level"] = max_lvl
                decision["tier"] = max_tier
                decision["ml_tier"] = max_tier

        # Standardized score for persistence & outlier derating
        if len(val_errs) >= 5 and math.isfinite(score):
            _v_mean = float(np.mean(val_errs))
            _v_std = max(1e-6, float(np.std(val_errs)))
            z_score = (float(score) - _v_mean) / _v_std
        else:
            z_score = 0.0

        persist_suppress = False
        if phase == "MONITORING" and self.enable_persistence_tracker and math.isfinite(score):
            p_res = self._persistence_tracker.update(z_score)
            if p_res.should_escalate and decision["tier"] in ("ALLOW", "MFA"):
                decision["tier"] = "ALERT"
                decision["tier_level"] = 2
                decision["escalated"] = True
                decision["triggered_rules"] = [*list(decision["triggered_rules"]), "persistent_moderate_anomaly"]
                reasons = [*reasons, {"feature": "persistence", "reason": "persistent_moderate_anomaly"}]
            if p_res.suppress_train:
                persist_suppress = True

        # 2. TRAIN SECOND (attacks never poison weights or sliding window)
        popped_from_window = False
        if decision["tier"] in ("ALERT", "BLOCK") and len(self._window_num) > 0:
            self._window_num.pop()
            self._window_cat.pop()
            self._window_ids.pop()
            popped_from_window = True

        model_updated = False
        train_loss: float | None = None
        should_train = (
            math.isfinite(score)
            and not persist_suppress
            and not bool(decision.get("skip_model_update", False))
            and (
                (phase == "WARMUP" and decision["tier"] not in ("ALERT", "BLOCK"))
                or (
                    phase == "MONITORING"
                    and decision["ml_tier"] == "ALLOW"
                    and decision["tier"] not in ("ALERT", "BLOCK")
                )
            )
        )
        w_t = (
            compute_outlier_derate_weight(z_score)
            if (self.enable_outlier_derating and phase == "MONITORING" and math.isfinite(score))
            else 1.0
        )
        self._last_outlier_weight = w_t

        if should_train:
            self._last_baseline_fields = dict(event.fields)
            if phase == "MONITORING":
                self._update_drift_detector(float(score))
            if len(self._replay_windows) == self.replay_buffer_size:
                evicted = self._replay_windows[0]
                if w_t >= 0.25:
                    if len(self._anchor_windows) < self._anchor_capacity:
                        self._anchor_windows.append(evicted)
                    elif self._rng.random() < 0.1:
                        r_idx = int(self._rng.integers(0, len(self._anchor_windows)))
                        self._anchor_windows[r_idx] = evicted
            self._replay_windows.append((self._event_counter, num_seq.copy(), cat_seq.copy(), window_ids))
            grad_steps = self.warmup_grad_steps if phase == "WARMUP" else self.online_grad_steps
            if grad_steps > 0 and w_t > 0.0:
                train_loss = self._online_train_step(steps=grad_steps, sample_weight=w_t)
                model_updated = True

            ts_sec = event.timestamp.timestamp()
            if phase == "WARMUP":
                if math.isfinite(mse_score):
                    self._adaptive_mse_buffer.append(mse_score)
                    self._adaptive_mse_ids.append(window_ids)
                    self._decayed_mse_stats.update(mse_score, ts_sec, weight=1.0)
                    self._res_buffer.append(last_res)
                    self._res_ids.append(window_ids)
            else:
                if math.isfinite(mse_score) and (self.adaptive_threshold or not self.has_mahalanobis_stats):
                    if self.adaptive_threshold:
                        self._adaptive_mse_buffer.append(mse_score)
                        self._adaptive_mse_ids.append(window_ids)
                        self._decayed_mse_stats.update(mse_score, ts_sec, weight=w_t)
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
                        self._decayed_maha_stats.update(maha_score, ts_sec, weight=w_t)

        # UndoableChangePointDetector on non-BLOCK, non-rule-escalated MONITORING scores
        if phase == "MONITORING" and self.enable_change_point and math.isfinite(score):
            if decision["tier"] != "BLOCK" and not decision["escalated"]:
                cp_res = self._change_point.update(float(score))
                if cp_res.shift_detected:
                    self._cp_snapshot_bytes = self.save_state()
                    self._in_drift_recovery = 5
                elif cp_res.probation_committed:
                    self._cp_snapshot_bytes = None
                elif cp_res.should_undo and self._cp_snapshot_bytes is not None:
                    self._restore_cp_snapshot()
            elif self._change_point.in_probation and self._cp_snapshot_bytes is not None:
                # Hard rule or BLOCK during probation -> rollback
                self._restore_cp_snapshot()

        self._event_records[self._event_counter] = {
            "event_index": self._event_counter,
            "num_seq": num_seq.copy(),
            "cat_seq": cat_seq.copy(),
            "scaled_num": scaled_num.copy(),
            "cat_vec": cat_vec.copy(),
            "event_fields": dict(event.fields),
            "popped_from_window": popped_from_window,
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
        norm_score: float | None = None
        if phase == "MONITORING":
            from core.scoring import ScoreNormalizer

            ref_errs = self.active_val_errors
            if len(ref_errs) >= 5:
                if getattr(self, "_score_normalizer", None) is None:
                    self._score_normalizer = ScoreNormalizer().fit(np.asarray(ref_errs, dtype=np.float64))
                log_p = float(np.log(max(1e-12, 1.0 - min(0.999999, percentile))))
                norm_score = float(self._score_normalizer.normalize_one(float(score), log_p=log_p))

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
            dataset_id=self.profile.profile_id,
            is_warmup_padded=is_padded,
            phase=phase,
            model_updated=model_updated,
            train_loss=train_loss,
            normalized_score=norm_score,
            suppressed=bool(decision.get("suppressed", False)),
            suppressed_by=list(decision.get("suppressed_by", [])),
            annotations=list(decision.get("annotations", [])),
        )
        self._event_counter += 1
        return alert

