"""Adaptive reconstruction-error inference, supervised/unsupervised evaluation, and plotting."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from core.model import LSTMAutoencoder, RBADataset
from core.scoring import OneOfNScoreModel, ScoreNormalizer
from core.schema import DatasetProfile


class ModelCompatibilityError(RuntimeError):
    """Raised when a saved model checkpoint does not match the preprocessed feature schema."""


def _validate_model_compatibility(meta: dict, mcfg: dict) -> None:
    """Verify saved model config matches current preprocessed feature dimensions & profile hash."""
    expected_num_cols = list(meta["num_cols"])
    expected_cat_dims = list(meta["cat_dims"])

    saved_num_dim = mcfg.get("num_dim")
    if saved_num_dim is not None and int(saved_num_dim) != len(expected_num_cols):
        raise ModelCompatibilityError(
            f"Saved model expects {saved_num_dim} numeric features, but processed data has {len(expected_num_cols)}."
        )

    saved_num_cols = mcfg.get("num_cols")
    if saved_num_cols is not None and list(saved_num_cols) != expected_num_cols:
        raise ModelCompatibilityError(
            "Saved model numeric feature list does not match current processed data; retrain the model."
        )

    saved_cat_dims = mcfg.get("cat_dims")
    if saved_cat_dims is not None and list(saved_cat_dims) != expected_cat_dims:
        raise ModelCompatibilityError(
            f"Saved model categorical dims ({saved_cat_dims}) do not match processed data ({expected_cat_dims})."
        )


def compute_empirical_percentiles(
    scores: np.ndarray,
    val_scores: np.ndarray,
) -> np.ndarray:
    """Map anomaly scores to [0, 1] empirical percentiles against normal validation scores."""
    val_sorted = np.sort(np.asarray(val_scores, dtype=np.float64))
    if len(val_sorted) == 0:
        return np.zeros(len(scores), dtype=np.float64)
    ranks = np.searchsorted(val_sorted, np.asarray(scores, dtype=np.float64), side="right")
    return ranks.astype(np.float64) / float(len(val_sorted))


def compute_f_beta(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 2.0) -> tuple[float, float, float]:
    """Return (f_beta, precision, recall) safely for imbalanced binary predictions."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    beta_sq = beta * beta
    denom = beta_sq * precision + recall
    f_score = (1.0 + beta_sq) * precision * recall / denom if denom > 0.0 else 0.0
    return float(f_score), float(precision), float(recall)


def align_window_errors(
    recon: torch.Tensor,
    target: torch.Tensor,
    *,
    last_step_only: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (window_mse_errors, last_step_residuals) with explicit timestep alignment."""
    last_res = recon[:, -1, :] - target[:, -1, :]
    if last_step_only:
        err = torch.mean(last_res ** 2, dim=1)
    else:
        err = torch.mean((recon - target) ** 2, dim=[1, 2])
    return err, last_res


def compute_test_errors(
    data_dir: str,
    model_dir: str,
    batch_size: int = 32,
    scoring_mode: str = "mse",
    last_step_only: bool = True,
) -> dict[str, Any]:
    mode = scoring_mode.lower()
    if mode not in ("mse", "mahalanobis"):
        raise ValueError(f"Unsupported scoring_mode: {scoring_mode!r}. Expected 'mse' or 'mahalanobis'.")

    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
        mcfg = json.load(f)

    test_data = torch.load(os.path.join(data_dir, "test.pt"), weights_only=True)
    val_mse_errors = np.load(os.path.join(model_dir, "val_errors.npy")).astype(np.float64)
    stats_path = os.path.join(model_dir, "val_error_stats.npz")
    has_maha_stats = os.path.exists(stats_path)

    _validate_model_compatibility(meta, mcfg)

    model = LSTMAutoencoder(
        num_dim=len(meta["num_cols"]),
        cat_dims=meta["cat_dims"],
        hidden_dim=mcfg["hidden_dim"],
        num_layers=mcfg["num_layers"],
        dropout=mcfg["dropout"],
        rnn_type=mcfg.get("rnn_type", "lstm"),
        use_cat_heads=bool(mcfg.get("use_cat_heads", False)),
        transfer_encoder_state=bool(mcfg.get("transfer_encoder_state", False)),
    )
    try:
        model.load_state_dict(
            torch.load(os.path.join(model_dir, "best_model.pt"), map_location="cpu", weights_only=True)
        )
    except RuntimeError as exc:
        raise ModelCompatibilityError(
            "Saved model weights do not match the current preprocessed feature schema; retrain the model."
        ) from exc
    model.eval()

    test_loader = DataLoader(
        RBADataset(test_data["X_num"], test_data["X_cat"]),
        batch_size=batch_size,
        shuffle=False,
    )

    test_mse_list: list[float] = []
    last_residuals_list: list[np.ndarray] = []
    last_sq_errors_list: list[np.ndarray] = []
    last_inputs_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch_num, batch_cat in test_loader:
            recon = model(batch_num, batch_cat)
            err, last_res = align_window_errors(recon, batch_num, last_step_only=last_step_only)
            test_mse_list.extend(err.numpy())
            last_residuals_list.append(last_res.numpy())
            last_sq_errors_list.append((last_res ** 2).numpy())
            last_inputs_list.append(batch_num[:, -1, :].numpy())

    if not last_residuals_list:
        raise ValueError("test.pt contains 0 windows; cannot compute test errors.")
    test_mse_errors = np.array(test_mse_list, dtype=np.float64)
    test_last_residuals = np.concatenate(last_residuals_list, axis=0).astype(np.float64)
    test_last_sq_errors = np.concatenate(last_sq_errors_list, axis=0).astype(np.float64)
    test_last_inputs = np.concatenate(last_inputs_list, axis=0).astype(np.float64)

    # Align validation MSE distribution with last_step_only when val.pt is available
    val_pt_path = os.path.join(data_dir, "val.pt")
    if last_step_only and mode == "mse" and os.path.exists(val_pt_path):
        val_data = torch.load(val_pt_path, weights_only=True)
        val_loader = DataLoader(
            RBADataset(val_data["X_num"], val_data["X_cat"]),
            batch_size=batch_size,
            shuffle=False,
        )
        val_last_mse_list: list[float] = []
        with torch.no_grad():
            for batch_num, batch_cat in val_loader:
                recon = model(batch_num, batch_cat)
                last_res = recon[:, -1, :] - batch_num[:, -1, :]
                val_last_mse_list.extend(torch.mean(last_res ** 2, dim=1).numpy())
        if val_last_mse_list:
            val_mse_errors = np.array(val_last_mse_list, dtype=np.float64)

    val_feat_log_mean: np.ndarray | None = None
    val_feat_log_std: np.ndarray | None = None
    if has_maha_stats:
        with np.load(stats_path) as stats:
            if "val_feat_log_mean" in stats and "val_feat_log_std" in stats:
                val_feat_log_mean = stats["val_feat_log_mean"].astype(np.float64)
                val_feat_log_std = stats["val_feat_log_std"].astype(np.float64)
            if mode == "mahalanobis":
                if "val_mahalanobis" not in stats or "mu" not in stats or "precision" not in stats:
                    raise ModelCompatibilityError(
                        f"Mahalanobis stats file '{stats_path}' is missing required keys; "
                        "retrain the model or use scoring_mode='mse'."
                    )
                mu = stats["mu"].astype(np.float64)
                precision = stats["precision"].astype(np.float64)
                val_errors = stats["val_mahalanobis"].astype(np.float64)

    if mode == "mahalanobis":
        if not has_maha_stats:
            raise FileNotFoundError(
                f"Mahalanobis stats file '{stats_path}' not found; retrain or use scoring_mode='mse'."
            )
        diff = test_last_residuals - mu
        test_errors = np.maximum(np.einsum("ij,jk,ik->i", diff, precision, diff), 0.0)
    else:
        test_errors = test_mse_errors
        val_errors = val_mse_errors

    return {
        "test_errors": test_errors,
        "val_errors": val_errors,
        "test_mse_errors": test_mse_errors,
        "val_mse_errors": val_mse_errors,
        "test_last_residuals": test_last_residuals,
        "test_last_sq_errors": test_last_sq_errors,
        "test_last_inputs": test_last_inputs,
        "scoring_mode": mode,
        "last_step_only": bool(last_step_only),
        "has_mahalanobis_stats": has_maha_stats,
        "val_feat_log_mean": val_feat_log_mean,
        "val_feat_log_std": val_feat_log_std,
        "y_test": test_data["y"].numpy().astype(int),
        "meta": meta,
        "model_config": mcfg,
    }


def evaluate_predictions(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    sigma: float = 3.0,
    f_beta: float = 2.0,
    alpha: float | None = None,
    *,
    prob_model: OneOfNScoreModel | dict[str, Any] | None = None,
    normalizer: ScoreNormalizer | dict[str, Any] | None = None,
    n_train: int = 0,
) -> dict[str, Any]:
    """Evaluate predictions in supervised (labeled) or unsupervised (unlabeled) mode."""
    test_arr = np.asarray(test_errors, dtype=np.float64)
    val_arr = np.asarray(val_errors, dtype=np.float64)
    y_arr = np.asarray(y_test, dtype=int)

    if len(val_arr) == 0:
        raise ValueError("val_errors must be non-empty.")

    val_mean = float(np.mean(val_arr))
    val_std = float(np.std(val_arr))
    if isinstance(prob_model, dict) and prob_model.get("fitted"):
        resolved_prob_model: OneOfNScoreModel | None = OneOfNScoreModel.from_dict(prob_model)
    elif isinstance(prob_model, OneOfNScoreModel) and prob_model.fitted:
        resolved_prob_model = prob_model
    else:
        resolved_prob_model = OneOfNScoreModel().fit(val_arr)

    if isinstance(normalizer, dict) and normalizer.get("fitted"):
        resolved_normalizer: ScoreNormalizer | None = ScoreNormalizer.from_dict(normalizer)
    elif isinstance(normalizer, ScoreNormalizer) and normalizer.fitted:
        resolved_normalizer = normalizer
    else:
        resolved_normalizer = ScoreNormalizer().fit(val_arr, n_train=n_train)

    log_p_values = np.asarray(resolved_prob_model.log_pvalues(test_arr), dtype=np.float64)
    p_values = np.exp(log_p_values)
    normalized_scores = np.asarray(
        resolved_normalizer.normalize(test_arr, log_p=log_p_values),
        dtype=np.float64,
    )

    if alpha is not None and resolved_prob_model is not None:
        threshold = float(resolved_prob_model.threshold_for_alpha(alpha))
    else:
        threshold = float(val_mean + sigma * val_std)
    preds = (test_arr > threshold).astype(int)
    percentiles = compute_empirical_percentiles(test_arr, val_arr)

    has_labels = bool(np.any(y_arr >= 0))
    top_order = np.argsort(test_arr)[::-1][: min(10, len(test_arr))]
    top_anomalies = [
        {
            "window_idx": int(idx),
            "score": float(test_arr[idx]),
            "percentile": float(percentiles[idx]),
            "flagged": bool(preds[idx] == 1),
            "label": int(y_arr[idx]) if has_labels else None,
        }
        for idx in top_order
    ]

    score_summary = {
        "min": float(np.min(test_arr)) if len(test_arr) else 0.0,
        "median": float(np.median(test_arr)) if len(test_arr) else 0.0,
        "p95": float(np.quantile(test_arr, 0.95)) if len(test_arr) else 0.0,
        "p99": float(np.quantile(test_arr, 0.99)) if len(test_arr) else 0.0,
        "max": float(np.max(test_arr)) if len(test_arr) else 0.0,
    }

    if not has_labels:
        return {
            "supervised": False,
            "has_labels": False,
            "sigma": float(sigma),
            "alpha": float(alpha) if alpha is not None else None,
            "val_mean": val_mean,
            "val_std": val_std,
            "threshold": threshold,
            "p_values": p_values,
            "normalized_scores": normalized_scores,
            "preds": preds,
            "percentiles": percentiles,
            "score_summary": score_summary,
            "top_anomalies": top_anomalies,
            "normal_count": None,
            "false_alarms": None,
            "far": None,
            "flagged_count": int(np.sum(preds == 1)),
            "flagged_rate": float(np.mean(preds == 1)) if len(preds) else 0.0,
            "total_windows": len(test_arr),
            "anomaly_indices": [],
            "anomaly_idx": None,
            "anomaly_score": None,
            "anomaly_percentile": None,
            "anomaly_detected_count": 0,
            "rank": None,
            "detected": False,
            "roc_auc": None,
            "pr_auc": None,
            "precision": None,
            "recall": None,
            "f_beta_param": float(f_beta),
            "f_beta": None,
            "f2_score": None,
            "f05_score": None,
        }

    normal_count = int(np.sum(y_arr == 0))
    false_alarms = int(np.sum((preds == 1) & (y_arr == 0)))
    far = false_alarms / max(1, normal_count)

    anomaly_indices = np.where(y_arr == 1)[0]
    has_anomaly = len(anomaly_indices) > 0
    if has_anomaly:
        anom_scores = test_arr[anomaly_indices]
        best_pos = int(np.argmax(anom_scores))
        anomaly_idx = int(anomaly_indices[best_pos])
        anomaly_score = float(anom_scores[best_pos])
        anomaly_percentile = float(percentiles[anomaly_idx])
        rank = int(np.sum(test_arr > anomaly_score) + 1)
        anomaly_detected_count = int(np.sum(preds[anomaly_indices] == 1))
        detected = anomaly_detected_count > 0
    else:
        anomaly_idx = None
        anomaly_score = None
        anomaly_percentile = None
        rank = None
        anomaly_detected_count = 0
        detected = False

    has_both_classes = len(np.unique(y_arr)) > 1
    roc_auc = float(roc_auc_score(y_arr, test_arr)) if has_both_classes else None
    pr_auc = float(average_precision_score(y_arr, test_arr)) if has_both_classes else None

    f_beta_val, precision, recall = compute_f_beta(y_arr, preds, beta=f_beta)
    f2_score, _, _ = compute_f_beta(y_arr, preds, beta=2.0)
    f05_score, _, _ = compute_f_beta(y_arr, preds, beta=0.5)

    return {
        "supervised": has_anomaly,
        "has_labels": True,
        "sigma": float(sigma),
        "alpha": float(alpha) if alpha is not None else None,
        "val_mean": val_mean,
        "val_std": val_std,
        "threshold": threshold,
        "preds": preds,
        "p_values": p_values,
        "normalized_scores": normalized_scores,
        "percentiles": percentiles,
        "score_summary": score_summary,
        "top_anomalies": top_anomalies,
        "normal_count": normal_count,
        "false_alarms": false_alarms,
        "far": float(far),
        "flagged_count": int(np.sum(preds == 1)),
        "flagged_rate": float(np.mean(preds == 1)) if len(preds) else 0.0,
        "total_windows": len(test_arr),
        "anomaly_indices": anomaly_indices.tolist(),
        "anomaly_idx": anomaly_idx,
        "anomaly_score": anomaly_score,
        "anomaly_percentile": anomaly_percentile,
        "anomaly_detected_count": anomaly_detected_count,
        "rank": rank,
        "detected": detected,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f_beta_param": float(f_beta),
        "f_beta": f_beta_val,
        "f2_score": f2_score,
        "f05_score": f05_score,
    }


def compute_threshold_sweep(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    *,
    sampling: str = "linear",
    sigma_min: float = 0.5,
    sigma_max: float = 6.0,
    steps: int = 56,
) -> list[dict[str, Any]]:
    """Sweep anomaly thresholds linearly in sigma or logarithmically over score range."""
    val_mean = float(np.mean(val_errors))
    val_std = float(np.std(val_errors))
    eps = 1e-9

    if sampling == "log":
        low = max(val_mean + sigma_min * val_std, float(np.min(test_errors)), eps)
        high = max(val_mean + sigma_max * val_std, float(np.max(test_errors)) * 1.05, low * 2.0)
        thresholds = np.geomspace(low, high, num=max(2, steps))
        sigmas = (thresholds - val_mean) / max(val_std, eps)
    else:
        sigmas = np.linspace(sigma_min, sigma_max, num=max(2, steps))
        thresholds = val_mean + sigmas * val_std

    test_arr = np.asarray(test_errors, dtype=np.float64)
    y_arr = np.asarray(y_test, dtype=np.int8)
    has_labels = bool(np.any(y_arr >= 0))

    if not has_labels:
        sorted_all = np.sort(test_arr)
        n_all = max(1, len(sorted_all))
        flagged_arr = len(sorted_all) - np.searchsorted(sorted_all, thresholds, side="right")
        return [
            {
                "sigma": round(float(s_val), 3),
                "threshold": float(thr),
                "far_pct": round(float(fl_v / n_all) * 100.0, 2),
                "detected": False,
                "flagged_count": int(fl_v),
                "f2_score": 0.0,
                "f05_score": 0.0,
            }
            for s_val, thr, fl_v in zip(sigmas, thresholds, flagged_arr)
        ]

    normal_scores = np.sort(test_arr[y_arr == 0])
    anom_scores = np.sort(test_arr[y_arr == 1])
    n_normal = len(normal_scores)
    n_anom = len(anom_scores)
    normal_denom = max(1, n_normal)

    fp_arr = n_normal - np.searchsorted(normal_scores, thresholds, side="right")
    tp_arr = n_anom - np.searchsorted(anom_scores, thresholds, side="right")
    fn_arr = n_anom - tp_arr
    far_arr = fp_arr / normal_denom
    flagged_arr = tp_arr + fp_arr

    def _vec_f_beta(beta: float) -> np.ndarray:
        b2 = beta * beta
        num = (1.0 + b2) * tp_arr
        denom = num + b2 * fn_arr + fp_arr
        return np.where(denom > 0.0, num / denom, 0.0)

    f2_arr = _vec_f_beta(2.0)
    f05_arr = _vec_f_beta(0.5)

    return [
        {
            "sigma": round(float(s_val), 3),
            "threshold": float(thr),
            "far_pct": round(float(far_v) * 100.0, 2),
            "detected": bool(tp_v > 0),
            "flagged_count": int(fl_v),
            "f2_score": round(float(f2_v), 4),
            "f05_score": round(float(f05_v), 4),
        }
        for s_val, thr, far_v, tp_v, fl_v, f2_v, f05_v in zip(
            sigmas, thresholds, far_arr, tp_arr, flagged_arr, f2_arr, f05_arr
        )
    ]


def compute_sigma_sweep_rows(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    *,
    sigmas: np.ndarray | None = None,
    sampling: str = "linear",
    sigma_max: float = 20.0,
) -> list[dict[str, Any]]:
    eff_max = max(1.0, float(sigma_max))
    if sampling == "log":
        return compute_threshold_sweep(
            test_errors, val_errors, y_test, sampling="log", sigma_min=0.5, sigma_max=eff_max, steps=24
        )
    if sigmas is None:
        linear_steps = min(60, max(23, round((eff_max - 0.5) / 0.25) + 1))
        return compute_threshold_sweep(
            test_errors, val_errors, y_test, sampling="linear", sigma_min=0.5, sigma_max=eff_max, steps=linear_steps
        )
    sig_arr = np.asarray(sigmas, dtype=np.float64)
    return compute_threshold_sweep(
        test_errors,
        val_errors,
        y_test,
        sampling="linear",
        sigma_min=float(np.min(sig_arr)),
        sigma_max=float(np.max(sig_arr)),
        steps=max(2, len(sig_arr)),
    )


def run_full_evaluation(
    eval_bundle: dict[str, Any],
    sigma: float = 3.0,
    *,
    processed_dir: str | None = None,
    profile: DatasetProfile | None = None,
    f_beta: float = 2.0,
    alpha: float | None = None,
    decision_mode: str = "sigma",
    enable_rule_escalation: bool = True,
    top_k: int = 3,
    lang: str = "en",
) -> dict[str, Any]:
    """Run metrics, 4-tier decisions (including profile custom rules), and top-k explanations."""
    from core.decision import (
        DecisionConfig,
        build_feature_rows_from_scaled,
        decide_batch,
        summarize_decisions,
    )
    from core.explain import explain_all_windows, load_scaler

    test_errors = eval_bundle["test_errors"]
    val_errors = eval_bundle["val_errors"]
    y_test = eval_bundle["y_test"]
    meta = eval_bundle["meta"]
    num_cols = meta["num_cols"]

    resolved_profile = profile
    if resolved_profile is None and isinstance(meta.get("profile"), dict):
        resolved_profile = DatasetProfile.from_dict(meta["profile"])

    mcfg = eval_bundle.get("model_config") or {}
    can_reuse_calibrator = (
        eval_bundle.get("scoring_mode", "mse") == "mse"
        and not eval_bundle.get("last_step_only", True)
    )
    saved_prob_model = mcfg.get("one_of_n_model") if can_reuse_calibrator else None
    saved_normalizer = mcfg.get("score_normalizer") if can_reuse_calibrator else None
    n_train = int((meta.get("window_counts") or {}).get("train", 0))

    metrics = evaluate_predictions(
        test_errors,
        val_errors,
        y_test,
        sigma=sigma,
        f_beta=f_beta,
        alpha=alpha,
        prob_model=saved_prob_model,
        normalizer=saved_normalizer,
        n_train=n_train,
    )
    scaler = load_scaler(processed_dir) if processed_dir else None
    feature_rows = build_feature_rows_from_scaled(
        eval_bundle["test_last_inputs"],
        num_cols,
        scaler=scaler,
    )
    decision_cfg = DecisionConfig.from_sigma(
        sigma,
        mode=decision_mode,
        enable_rule_escalation=enable_rule_escalation,
    )
    decision_thresholds: dict[str, float] | None = None
    if alpha is not None:
        pm = (
            OneOfNScoreModel.from_dict(saved_prob_model)
            if isinstance(saved_prob_model, dict) and saved_prob_model.get("fitted")
            else OneOfNScoreModel().fit(val_errors)
        )
        thr_alert = float(metrics["threshold"])
        thr_mfa = min(thr_alert, float(pm.threshold_for_alpha(min(0.5, alpha * 2.0))))
        thr_block = max(thr_alert, float(pm.threshold_for_alpha(max(1e-12, alpha * 0.2))))
        decision_thresholds = {"MFA": thr_mfa, "ALERT": thr_alert, "BLOCK": thr_block}

    decisions = decide_batch(
        test_errors,
        val_errors,
        feature_rows=feature_rows,
        config=decision_cfg,
        thresholds=decision_thresholds,
        custom_rules=resolved_profile.rules if resolved_profile is not None else None,
    )
    explanations = explain_all_windows(
        eval_bundle["test_last_sq_errors"],
        num_cols,
        test_last_inputs=eval_bundle["test_last_inputs"],
        scaler=scaler,
        top_k=top_k,
        lang=lang,
        val_feat_log_mean=eval_bundle.get("val_feat_log_mean"),
        val_feat_log_std=eval_bundle.get("val_feat_log_std"),
    )

    metrics["decisions"] = decisions
    metrics["tier_summary"] = summarize_decisions(decisions)
    metrics["explanations"] = explanations
    metrics["scoring_mode"] = eval_bundle.get("scoring_mode", "mse")
    return metrics


def align_test_window_context(
    meta: dict[str, Any],
    n_windows: int,
    *,
    profile: DatasetProfile | None = None,
    raw_df=None,
):
    """Return raw end-of-window event metadata aligned to the n_windows test windows, or None."""
    import polars as pl

    from core.features import parse_timestamp_column

    resolved_profile = profile
    if resolved_profile is None and isinstance(meta.get("profile"), dict):
        resolved_profile = DatasetProfile.from_dict(meta["profile"])
    if resolved_profile is None:
        return None

    if raw_df is None:
        input_parquet = meta.get("input_parquet")
        if not input_parquet or not os.path.isfile(input_parquet):
            return None
        raw_df = pl.read_parquet(input_parquet)

    seq_len = int(meta.get("seq_len", 10))
    splits = meta.get("splits")
    if splits is None:
        return None

    val_end_idx = int(splits["val_end_idx"])
    sorted_raw = parse_timestamp_column(raw_df, resolved_profile)
    test_left_ctx = int(splits.get("test_left_context", 0))
    test_left_pad = int(splits.get("test_left_pad", 0))
    if test_left_ctx > 0 or test_left_pad > 0:
        test_slice_start = val_end_idx
    else:
        test_slice_start = val_end_idx + seq_len - 1
    if 0 <= test_slice_start and test_slice_start + n_windows <= sorted_raw.height:
        test_raw = sorted_raw.slice(test_slice_start, n_windows)
    else:
        test_raw = sorted_raw.slice(max(0, sorted_raw.height - n_windows), n_windows)
    if test_raw.height != n_windows:
        return None

    context_cols = [c for c in resolved_profile.effective_context_cols() if c in test_raw.columns]
    if not context_cols:
        return None
    ctx_pd = test_raw.select(context_cols).to_pandas()
    ts_col = resolved_profile.timestamp_col
    if ts_col in ctx_pd.columns:
        ctx_pd[ts_col] = ctx_pd[ts_col].astype(str)
    return ctx_pd.reset_index(drop=True)


def save_anomaly_plot(
    test_errors: np.ndarray,
    metrics: dict[str, Any],
    plot_path: str = "artifacts/anomaly_scores.png",
    show: bool = False,
    scoring_mode: str = "mse",
) -> str:
    """Save a static matplotlib anomaly-score plot for test windows."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for static CLI plots. Install with: uv sync --extra plot"
        ) from exc

    y_label = "Mahalanobis Distance" if scoring_mode == "mahalanobis" else "Reconstruction MSE"
    os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(test_errors, label=f"Anomaly Score ({y_label})", color="blue", alpha=0.7)
    plt.axhline(
        metrics["threshold"],
        color="red",
        linestyle="--",
        label=f"Threshold ({metrics['sigma']}σ)",
    )
    anomaly_indices = metrics.get("anomaly_indices") or []
    if anomaly_indices:
        plt.scatter(
            anomaly_indices,
            [test_errors[i] for i in anomaly_indices],
            color="red",
            s=100,
            label="Labeled Anomaly",
            zorder=5,
        )
    plt.title(f"Test Anomaly Scores ({scoring_mode.upper()})")
    plt.xlabel("Window Index")
    plt.ylabel(y_label)
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
    return plot_path
