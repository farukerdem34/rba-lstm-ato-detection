"""Versioned, pickle-free state serialization helpers for StreamingDetector."""

from __future__ import annotations

import base64
import io
import json
import zlib
from collections import OrderedDict
from datetime import datetime
from typing import Any

import numpy as np
import torch

from core.features import CausalStreamState
from core.schema import DatasetProfile
from core.siem.drift import MultiEventPersistenceTracker, TimeDecayedStats, UndoableChangePointDetector

STATE_SCHEMA_VERSION = 1
_ZLIB_MAGIC = b"RBZ1"
DEFAULT_MAX_STATE_BYTES = 64 * 1024 * 1024  # 64 MiB uncompressed state cap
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


def _stack_tensors(arrs: list[np.ndarray], *, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if not arrs:
        return None
    ten = torch.from_numpy(np.ascontiguousarray(np.stack(arrs, axis=0)))
    if dtype is not None:
        ten = ten.to(dtype)
    return ten.clone()


def _unstack_tensors(val: Any, *, dtype: np.dtype | None = None) -> list[np.ndarray]:
    if val is None:
        return []
    if isinstance(val, list):
        return [
            x.numpy().astype(dtype, copy=True) if dtype is not None else x.numpy().copy()
            for x in val
        ]
    arr = val.numpy()
    if dtype is not None and arr.dtype != dtype:
        arr = arr.astype(dtype, copy=False)
    return [arr[i].copy() for i in range(arr.shape[0])]


def _collect_missing_rows(
    row_num: dict[int, np.ndarray],
    row_cat: dict[int, np.ndarray],
    num_seq: np.ndarray,
    cat_seq: np.ndarray,
    window_ids: Any,
) -> None:
    n_ids = len(window_ids)
    if n_ids == 0:
        return
    offset = num_seq.shape[0] - n_ids
    for j, wid in enumerate(window_ids):
        key = int(wid)
        if key not in row_num:
            row_num[key] = num_seq[offset + j]
            row_cat[key] = cat_seq[offset + j]


def _bounded_zlib_decompress(data: bytes, max_bytes: int) -> bytes:
    if max_bytes <= 0:
        raise ValueError("max_decompressed_bytes must be positive.")
    decomp = zlib.decompressobj()
    out = decomp.decompress(data, max_bytes + 1)
    if len(out) > max_bytes or decomp.unconsumed_tail:
        raise ValueError(f"Decompressed detector state exceeds maximum allowed size ({max_bytes} bytes).")
    tail = decomp.flush()
    if len(out) + len(tail) > max_bytes:
        raise ValueError(f"Decompressed detector state exceeds maximum allowed size ({max_bytes} bytes).")
    if not decomp.eof:
        raise ValueError("Truncated zlib stream in detector state payload.")
    return out + tail


def _reconstruct_window(
    wids: Any,
    row_num: dict[int, np.ndarray],
    row_cat: dict[int, np.ndarray],
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not wids:
        raise ValueError("Cannot reconstruct window from empty window_ids.")
    w_nums = [row_num[int(w)] for w in wids]
    w_cats = [row_cat[int(w)] for w in wids]
    if len(w_nums) < seq_len:
        pad_len = seq_len - len(w_nums)
        num_seq = np.concatenate(
            [np.repeat(w_nums[0][None, :], pad_len, axis=0), np.stack(w_nums, axis=0)],
            axis=0,
        )
        cat_seq = np.concatenate(
            [np.repeat(w_cats[0][None, :], pad_len, axis=0), np.stack(w_cats, axis=0)],
            axis=0,
        )
        return num_seq, cat_seq
    return np.stack(w_nums, axis=0), np.stack(w_cats, axis=0)


def save_detector_state(det: Any, *, include_history: bool = True) -> bytes:
    """Serialize a StreamingDetector (WARMUP or MONITORING) to a weights_only-safe bytes envelope."""

    def t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)).clone()

    if include_history:
        records = [det._event_records[i] for i in det._event_record_order if i in det._event_records]
        seen_event_ids = list(det._seen_event_ids.keys())
        attack_windows = list(det._attack_windows)
        anchor_windows = list(det._anchor_windows)
        cp_snapshot = (
            torch.from_numpy(np.frombuffer(det._cp_snapshot_bytes, dtype=np.uint8).copy())
            if (det._change_point.in_probation and det._cp_snapshot_bytes is not None)
            else None
        )
    else:
        records = []
        seen_event_ids = []
        attack_windows = []
        anchor_windows = []
        cp_snapshot = None

    row_num: dict[int, np.ndarray] = {int(r["event_index"]): r["scaled_num"] for r in records}
    row_cat: dict[int, np.ndarray] = {int(r["event_index"]): r["cat_vec"] for r in records}
    for r in records:
        _collect_missing_rows(row_num, row_cat, r["num_seq"], r["cat_seq"], r["window_ids"])
    for w in det._replay_windows:
        _collect_missing_rows(row_num, row_cat, w[1], w[2], w[3])
    for w in anchor_windows:
        _collect_missing_rows(row_num, row_cat, w[1], w[2], w[3])

    rec_idx_set = {int(r["event_index"]) for r in records}
    extra_wids = [w for w in row_num if w not in rec_idx_set]
    latest_idx = det._event_counter - 1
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
        "attack_meta": [[w[0], w[3]] for w in attack_windows],
        "anchor_meta": [[w[0], list(w[3])] for w in anchor_windows],
        "anchor_capacity": det._anchor_capacity,
        "drift_ewma": det._drift_ewma,
        "drift_ewma_var": det._drift_ewma_var,
        "drift_detected_count": det._drift_detected_count,
        "in_drift_recovery": det._in_drift_recovery,
        "reg_weight": det._reg_weight,
        "seen_event_ids": seen_event_ids,
        "duplicates_skipped": det.duplicates_skipped,
        "out_of_order_events": det.out_of_order_events,
        "decay_half_life_sec": det.decay_half_life_sec,
        "use_time_decayed_stats": det.use_time_decayed_stats,
        "tds_mse": det._tds_mse.to_dict(),
        "tds_maha": det._tds_maha.to_dict(),
        "enable_change_point": det.enable_change_point,
        "enable_persistence_tracker": det.enable_persistence_tracker,
        "enable_outlier_derating": det.enable_outlier_derating,
        "enable_progressive_cold_start": det.enable_progressive_cold_start,
        "change_point": det._change_point.to_dict(),
        "cp_snapshot_b64": None,
        "persistence_tracker": det._persistence_tracker.to_dict(),
        "adaptive_mse_buffer": list(det._adaptive_mse_buffer),
        "adaptive_mse_ids": [list(x) for x in det._adaptive_mse_ids],
        "adaptive_maha_buffer": list(det._adaptive_maha_buffer),
        "adaptive_maha_ids": [list(x) for x in det._adaptive_maha_ids],
        "res_ids": [list(x) for x in det._res_ids],
        "cold_meta": [[eid, cats] for eid, _, cats in det._cold_buffer],
        "extra_wids": extra_wids,
        "records_meta": [
            [
                r["event_index"],
                list(r["window_ids"]),
                r["tier"],
                bool(r["trained_as_normal"]),
                bool(r.get("popped_from_window", False)),
                _encode_fields(r.get("event_fields")) if int(r["event_index"]) == latest_idx else None,
            ]
            for r in records
        ],
    }
    tensors: dict[str, Any] = {
        "window_num": _stack_tensors(list(det._window_num)),
        "window_cat": _stack_tensors(list(det._window_cat), dtype=torch.int32),
        "attack_num": _stack_tensors([w[1] for w in attack_windows]),
        "attack_cat": _stack_tensors([w[2] for w in attack_windows], dtype=torch.int32),
        "slow_weights": (
            None
            if det._slow_weights is None
            else {k: v.detach().cpu().clone() for k, v in det._slow_weights.items()}
        ),
        "res_buffer": _stack_tensors(list(det._res_buffer)),
        "calibrated_mse": t(det._calibrated_mse_errors),
        "calibrated_maha": t(det._calibrated_maha_errors),
        "maha_mu": None if det._maha_mu is None else t(det._maha_mu),
        "maha_precision": None if det._maha_precision is None else t(det._maha_precision),
        "cold_raw": _stack_tensors([raw for _, raw, _ in det._cold_buffer]),
        "cp_snapshot": cp_snapshot,
        "record_scaled_num": _stack_tensors([r["scaled_num"] for r in records]),
        "record_cat_vec": _stack_tensors([r["cat_vec"] for r in records], dtype=torch.int32),
        "extra_scaled_num": _stack_tensors([row_num[w] for w in extra_wids]),
        "extra_cat_vec": _stack_tensors([row_cat[w] for w in extra_wids], dtype=torch.int32),
    }
    if det.model is not None:
        tensors["model"] = det.model.state_dict()
        tensors["optimizer"] = det.optimizer.state_dict()
    buf = io.BytesIO()
    torch.save(
        {
            "schema_version": STATE_SCHEMA_VERSION,
            "state_json": json.dumps(state, separators=(",", ":")),
            "tensors": tensors,
        },
        buf,
        _use_new_zipfile_serialization=True,
    )
    return _ZLIB_MAGIC + zlib.compress(buf.getvalue(), level=1)


def load_detector_state(
    cls: type[Any],
    payload: bytes,
    *,
    max_decompressed_bytes: int = DEFAULT_MAX_STATE_BYTES,
) -> Any:
    """Restore a StreamingDetector from :func:`save_detector_state` bytes (``weights_only=True``)."""
    try:
        if payload.startswith(_ZLIB_MAGIC):
            payload = _bounded_zlib_decompress(payload[len(_ZLIB_MAGIC) :], max_decompressed_bytes)
        elif len(payload) > max_decompressed_bytes:
            raise ValueError(
                f"Detector state payload exceeds maximum allowed size ({max_decompressed_bytes} bytes)."
            )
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

    try:
        return _restore_detector_from_state(cls, state, tens)
    except ValueError:
        raise
    except (KeyError, TypeError, RuntimeError, IndexError) as exc:
        raise ValueError(f"Failed to restore detector state: {exc}") from exc


def _restore_detector_from_state(cls: type[Any], state: dict[str, Any], tens: dict[str, Any]) -> Any:
    meta = state["meta"]
    raw_cfg = state["config"]
    if not isinstance(raw_cfg, dict):
        raise ValueError("Detector state config must be a dict.")
    cfg = {k: v for k, v in raw_cfg.items() if k in _CONFIG_KEYS}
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

    det._window_num.extend(_unstack_tensors(tens["window_num"]))
    det._window_cat.extend(_unstack_tensors(tens["window_cat"], dtype=np.int64))
    det._window_ids.extend(int(i) for i in state["window_ids"])

    records_meta = state["records_meta"]
    scaled_nums = _unstack_tensors(tens.get("record_scaled_num"))
    cat_vecs = _unstack_tensors(tens.get("record_cat_vec"), dtype=np.int64)
    row_num: dict[int, np.ndarray] = {int(rm[0]): s_n for rm, s_n in zip(records_meta, scaled_nums)}
    row_cat: dict[int, np.ndarray] = {int(rm[0]): c_v for rm, c_v in zip(records_meta, cat_vecs)}
    for wid, e_n, e_c in zip(
        state.get("extra_wids", []),
        _unstack_tensors(tens.get("extra_scaled_num")),
        _unstack_tensors(tens.get("extra_cat_vec"), dtype=np.int64),
    ):
        row_num[int(wid)] = e_n
        row_cat[int(wid)] = e_c

    if "replay_num" in tens:
        det._replay_windows.extend(
            (int(eid), n, c, tuple(ids))
            for (eid, ids), n, c in zip(
                state["replay_meta"],
                _unstack_tensors(tens["replay_num"]),
                _unstack_tensors(tens["replay_cat"], dtype=np.int64),
            )
        )
    else:
        det._replay_windows.extend(
            (int(eid), *_reconstruct_window(ids, row_num, row_cat, det.seq_len), tuple(ids))
            for eid, ids in state["replay_meta"]
        )
    det._attack_windows.extend(
        (int(eid), n, c, int(ttl))
        for (eid, ttl), n, c in zip(
            state["attack_meta"],
            _unstack_tensors(tens["attack_num"]),
            _unstack_tensors(tens["attack_cat"], dtype=np.int64),
        )
    )
    if "anchor_num" in tens:
        det._anchor_windows = [
            (int(eid), n, c, tuple(ids))
            for (eid, ids), n, c in zip(
                state.get("anchor_meta", []),
                _unstack_tensors(tens.get("anchor_num")),
                _unstack_tensors(tens.get("anchor_cat"), dtype=np.int64),
            )
        ]
    else:
        det._anchor_windows = [
            (int(eid), *_reconstruct_window(ids, row_num, row_cat, det.seq_len), tuple(ids))
            for eid, ids in state.get("anchor_meta", [])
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
    det.use_time_decayed_stats = bool(state.get("use_time_decayed_stats", False))
    if isinstance(state.get("tds_mse"), dict):
        det._tds_mse = TimeDecayedStats.from_dict(state["tds_mse"])
    if isinstance(state.get("tds_maha"), dict):
        det._tds_maha = TimeDecayedStats.from_dict(state["tds_maha"])
    det.enable_change_point = bool(state.get("enable_change_point", True))
    det.enable_persistence_tracker = bool(state.get("enable_persistence_tracker", True))
    det.enable_outlier_derating = bool(state.get("enable_outlier_derating", True))
    det.enable_progressive_cold_start = bool(state.get("enable_progressive_cold_start", True))
    if "change_point" in state:
        det._change_point = UndoableChangePointDetector.from_dict(state["change_point"])
    cp_tensor = tens.get("cp_snapshot")
    cp_b64 = state.get("cp_snapshot_b64")
    if cp_tensor is not None:
        det._cp_snapshot_bytes = bytes(cp_tensor.numpy().tobytes())
    elif cp_b64:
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
    det._res_buffer.extend(_unstack_tensors(tens["res_buffer"]))
    det._res_ids.extend(tuple(x) for x in state["res_ids"])
    det._calibrated_mse_errors = a(tens["calibrated_mse"])
    det._calibrated_maha_errors = a(tens["calibrated_maha"])
    det._maha_mu = None if tens["maha_mu"] is None else a(tens["maha_mu"])
    det._maha_precision = None if tens["maha_precision"] is None else a(tens["maha_precision"])
    det._cold_buffer = [
        (int(eid), raw, dict(cats))
        for (eid, cats), raw in zip(state["cold_meta"], _unstack_tensors(tens["cold_raw"]))
    ]
    if "record_num" in tens:
        for (idx, ids, tier, trained, popped, ev_fields), n, c, s_n, c_v in zip(
            records_meta,
            _unstack_tensors(tens["record_num"]),
            _unstack_tensors(tens["record_cat"], dtype=np.int64),
            scaled_nums,
            cat_vecs,
        ):
            det._event_records[int(idx)] = {
                "event_index": int(idx),
                "num_seq": n,
                "cat_seq": c,
                "scaled_num": s_n,
                "cat_vec": c_v,
                "event_fields": _decode_fields(ev_fields),
                "popped_from_window": bool(popped),
                "window_ids": tuple(ids),
                "tier": tier,
                "trained_as_normal": trained,
            }
            det._event_record_order.append(int(idx))
    else:
        for (idx, ids, tier, trained, popped, ev_fields), s_n, c_v in zip(records_meta, scaled_nums, cat_vecs):
            n_seq, c_seq = _reconstruct_window(ids, row_num, row_cat, det.seq_len)
            det._event_records[int(idx)] = {
                "event_index": int(idx),
                "num_seq": n_seq,
                "cat_seq": c_seq,
                "scaled_num": s_n,
                "cat_vec": c_v,
                "event_fields": _decode_fields(ev_fields),
                "popped_from_window": bool(popped),
                "window_ids": tuple(ids),
                "tier": tier,
                "trained_as_normal": trained,
            }
            det._event_record_order.append(int(idx))
    return det
