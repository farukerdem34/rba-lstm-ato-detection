"""Versioned, pickle-free state serialization helpers for StreamingDetector."""

from __future__ import annotations

import base64
import io
import json
from collections import OrderedDict
from datetime import datetime
from typing import Any

import numpy as np
import torch

from core.features import CausalStreamState
from core.schema import DatasetProfile
from core.siem.drift import MultiEventPersistenceTracker, UndoableChangePointDetector

STATE_SCHEMA_VERSION = 1
_CONFIG_KEYS = (
    "hidden_dim", "num_layers", "dropout", "rnn_type", "lr", "seed", "sigma", "scoring_mode",
    "decision_mode", "enable_rule_escalation", "adaptive_threshold", "adaptive_window",
    "replay_buffer_size", "batch_size", "warmup_grad_steps", "online_grad_steps", "feedback_grad_steps",
    "fn_margin_weight", "threshold_clamp_min", "threshold_clamp_max", "fn_ttl", "feedback_lr_scale",
    "max_event_history", "max_cat_vocab", "lang", "dedup_cache_size", "out_of_order_policy",
)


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


def save_detector_state(det: Any) -> bytes:
    """Serialize a StreamingDetector (WARMUP or MONITORING) to a weights_only-safe bytes envelope."""

    def t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)).clone()

    records = [det._event_records[i] for i in det._event_record_order if i in det._event_records]
    state = {
        "config": {k: getattr(det, k) for k in _CONFIG_KEYS},
        "meta": det.meta,
        "cold_start": det._cold_start,
        "initialized": det.is_initialized,
        "event_counter": det._event_counter,
        "train_steps": det.train_steps,
        "last_train_loss": det.last_train_loss,
        "normal_updates_since_maha": det._normal_updates_since_maha,
        "last_timestamp": det._last_timestamp.isoformat() if det._last_timestamp else None,
        "last_baseline_fields": _encode_fields(det._last_baseline_fields),
        "feedback_tags": [[k, v] for k, v in det._feedback_tags.items()],
        "rng_state": det._rng.bit_generator.state,
        "feature_state": det.feature_state.to_state_dict(),
        "window_ids": list(det._window_ids),
        "replay_meta": [[w[0], list(w[3])] for w in det._replay_windows],
        "attack_meta": [[w[0], w[3]] for w in det._attack_windows],
        "anchor_meta": [[w[0], list(w[3])] for w in det._anchor_windows],
        "anchor_capacity": det._anchor_capacity,
        "drift_ewma": det._drift_ewma,
        "drift_ewma_var": det._drift_ewma_var,
        "drift_detected_count": det._drift_detected_count,
        "in_drift_recovery": det._in_drift_recovery,
        "reg_weight": det._reg_weight,
        "seen_event_ids": list(det._seen_event_ids.keys()),
        "duplicates_skipped": det.duplicates_skipped,
        "out_of_order_events": det.out_of_order_events,
        "decay_half_life_sec": det.decay_half_life_sec,
        "enable_change_point": det.enable_change_point,
        "enable_persistence_tracker": det.enable_persistence_tracker,
        "enable_outlier_derating": det.enable_outlier_derating,
        "enable_progressive_cold_start": det.enable_progressive_cold_start,
        "change_point": det._change_point.to_dict(),
        "cp_snapshot_b64": (
            base64.b64encode(det._cp_snapshot_bytes).decode("ascii")
            if (det._change_point.in_probation and det._cp_snapshot_bytes is not None)
            else None
        ),
        "persistence_tracker": det._persistence_tracker.to_dict(),
        "adaptive_mse_buffer": list(det._adaptive_mse_buffer),
        "adaptive_mse_ids": [list(x) for x in det._adaptive_mse_ids],
        "adaptive_maha_buffer": list(det._adaptive_maha_buffer),
        "adaptive_maha_ids": [list(x) for x in det._adaptive_maha_ids],
        "res_ids": [list(x) for x in det._res_ids],
        "cold_meta": [[eid, cats] for eid, _, cats in det._cold_buffer],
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
        "window_num": [t(x) for x in det._window_num],
        "window_cat": [t(x) for x in det._window_cat],
        "replay_num": [t(w[1]) for w in det._replay_windows],
        "replay_cat": [t(w[2]) for w in det._replay_windows],
        "attack_num": [t(w[1]) for w in det._attack_windows],
        "attack_cat": [t(w[2]) for w in det._attack_windows],
        "anchor_num": [t(w[1]) for w in det._anchor_windows],
        "anchor_cat": [t(w[2]) for w in det._anchor_windows],
        "slow_weights": (
            None
            if det._slow_weights is None
            else {k: v.detach().cpu().clone() for k, v in det._slow_weights.items()}
        ),
        "res_buffer": [t(x) for x in det._res_buffer],
        "calibrated_mse": t(det._calibrated_mse_errors),
        "calibrated_maha": t(det._calibrated_maha_errors),
        "maha_mu": None if det._maha_mu is None else t(det._maha_mu),
        "maha_precision": None if det._maha_precision is None else t(det._maha_precision),
        "cold_raw": [t(raw) for _, raw, _ in det._cold_buffer],
        "record_num": [t(r["num_seq"]) for r in records],
        "record_cat": [t(r["cat_seq"]) for r in records],
        "record_scaled_num": [t(r["scaled_num"]) for r in records],
        "record_cat_vec": [t(r["cat_vec"]) for r in records],
    }
    if det.model is not None:
        tensors["model"] = det.model.state_dict()
        tensors["optimizer"] = det.optimizer.state_dict()
    buf = io.BytesIO()
    torch.save(
        {"schema_version": STATE_SCHEMA_VERSION, "state_json": json.dumps(state), "tensors": tensors},
        buf,
        _use_new_zipfile_serialization=True,
    )
    return buf.getvalue()


def load_detector_state(cls: type[Any], payload: bytes) -> Any:
    """Restore a StreamingDetector from :func:`save_detector_state` bytes (``weights_only=True``)."""
    try:
        env = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    except Exception as exc:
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
