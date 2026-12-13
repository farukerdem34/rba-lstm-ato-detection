"""Reconstruction-error inference, imbalance-aware metrics, and anomaly score plotting."""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from core.model import LSTMAutoencoder, RBADataset


class ModelCompatibilityError(RuntimeError):
    """Raised when a saved model checkpoint does not match the preprocessed feature schema."""


def _validate_model_compatibility(meta: dict, mcfg: dict) -> None:
    """Verify saved model config matches current preprocessed feature dimensions when recorded."""
    expected_num_cols = list(meta["num_cols"])
    expected_cat_dims = list(meta["cat_dims"])

    saved_num_dim = mcfg.get("num_dim")
    if saved_num_dim is not None and int(saved_num_dim) != len(expected_num_cols):
        raise ModelCompatibilityError(
            f"Kayıtlı model {saved_num_dim} sayısal öznitelikle eğitilmiş ancak mevcut işlenmiş veri "
            f"{len(expected_num_cols)} sayısal öznitelik içeriyor. Lütfen modeli yeniden eğitin."
        )

    saved_num_cols = mcfg.get("num_cols")
    if saved_num_cols is not None and list(saved_num_cols) != expected_num_cols:
        raise ModelCompatibilityError(
            "Kayıtlı modelin sayısal öznitelik listesi mevcut işlenmiş veriyle eşleşmiyor. "
            "Lütfen modeli yeniden eğitin."
        )

    saved_cat_dims = mcfg.get("cat_dims")
    if saved_cat_dims is not None and list(saved_cat_dims) != expected_cat_dims:
        raise ModelCompatibilityError(
            f"Kayıtlı modelin kategorik boyutları ({saved_cat_dims}) mevcut işlenmiş veriyle "
            f"({expected_cat_dims}) eşleşmiyor. Lütfen modeli yeniden eğitin."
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


def compute_test_errors(
    data_dir: str = "artifacts/processed",
    model_dir: str = "artifacts/model",
    batch_size: int = 32,
    scoring_mode: str = "mse",
) -> dict:
    mode = scoring_mode.lower()
    if mode not in ("mse", "mahalanobis"):
        raise ValueError(f"Desteklenmeyen scoring_mode: {scoring_mode!r}. 'mse' veya 'mahalanobis' olmalıdır.")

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
    )
    try:
        model.load_state_dict(
            torch.load(os.path.join(model_dir, "best_model.pt"), map_location="cpu", weights_only=True)
        )
    except RuntimeError as exc:
        raise ModelCompatibilityError(
            "Kayıtlı model ağırlıkları mevcut işlenmiş veri şemasıyla uyumsuz "
            "(ön işleme öznitelikleri veya boyutları değişmiş olabilir). "
            "Lütfen modeli yeniden eğitin."
        ) from exc
    model.eval()

    test_loader = DataLoader(
        RBADataset(test_data["X_num"], test_data["X_cat"]),
        batch_size=batch_size,
        shuffle=False,
    )

    test_mse_list = []
    last_residuals_list = []
    last_sq_errors_list = []
    last_inputs_list = []
    with torch.no_grad():
        for batch_num, batch_cat in test_loader:
            recon = model(batch_num, batch_cat)
            err = torch.mean((recon - batch_num) ** 2, dim=[1, 2])
            test_mse_list.extend(err.numpy())
            last_res = recon[:, -1, :] - batch_num[:, -1, :]
            last_residuals_list.append(last_res.numpy())
            last_sq_errors_list.append((last_res ** 2).numpy())
            last_inputs_list.append(batch_num[:, -1, :].numpy())

    test_mse_errors = np.array(test_mse_list, dtype=np.float64)
    test_last_residuals = np.concatenate(last_residuals_list, axis=0).astype(np.float64)
    test_last_sq_errors = np.concatenate(last_sq_errors_list, axis=0).astype(np.float64)
    test_last_inputs = np.concatenate(last_inputs_list, axis=0).astype(np.float64)

    if mode == "mahalanobis":
        if not has_maha_stats:
            raise FileNotFoundError(
                f"Mahalanobis skorlaması için '{stats_path}' bulunamadı. "
                "Lütfen modeli yeniden eğitin veya --scoring-mode mse kullanın."
            )
        with np.load(stats_path) as stats:
            mu = stats["mu"].astype(np.float64)
            precision = stats["precision"].astype(np.float64)
            val_errors = stats["val_mahalanobis"].astype(np.float64)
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
        "has_mahalanobis_stats": has_maha_stats,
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
) -> dict:
    val_mean = float(np.mean(val_errors))
    val_std = float(np.std(val_errors))
    threshold = float(val_mean + sigma * val_std)
    preds = (test_errors > threshold).astype(int)
    percentiles = compute_empirical_percentiles(test_errors, val_errors)

    normal_count = int(np.sum(y_test == 0))
    false_alarms = int(np.sum((preds == 1) & (y_test == 0)))
    far = false_alarms / max(1, normal_count)

    ato_indices = np.where(y_test == 1)[0]
    has_ato = len(ato_indices) > 0
    if has_ato:
        ato_scores = test_errors[ato_indices]
        best_pos = int(np.argmax(ato_scores))
        ato_idx = int(ato_indices[best_pos])
        ato_score = float(ato_scores[best_pos])
        ato_percentile = float(percentiles[ato_idx])
        rank = int(np.sum(test_errors > ato_score) + 1)
        ato_detected_count = int(np.sum(preds[ato_indices] == 1))
        detected = ato_detected_count > 0
    else:
        ato_idx = None
        ato_score = None
        ato_percentile = None
        rank = None
        ato_detected_count = 0
        detected = False

    has_both_classes = len(np.unique(y_test)) > 1
    roc_auc = float(roc_auc_score(y_test, test_errors)) if has_both_classes else None
    pr_auc = float(average_precision_score(y_test, test_errors)) if has_both_classes else None

    f_beta_val, precision, recall = compute_f_beta(y_test, preds, beta=f_beta)
    f2_score, _, _ = compute_f_beta(y_test, preds, beta=2.0)
    f05_score, _, _ = compute_f_beta(y_test, preds, beta=0.5)

    return {
        "sigma": sigma,
        "val_mean": val_mean,
        "val_std": val_std,
        "threshold": threshold,
        "preds": preds,
        "percentiles": percentiles,
        "normal_count": normal_count,
        "false_alarms": false_alarms,
        "far": float(far),
        "flagged_count": int(np.sum(preds == 1)),
        "total_windows": int(len(test_errors)),
        "ato_indices": ato_indices.tolist(),
        "ato_idx": ato_idx,
        "ato_score": ato_score,
        "ato_percentile": ato_percentile,
        "ato_detected_count": ato_detected_count,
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
) -> list[dict]:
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
    normal_scores = np.sort(test_arr[y_arr == 0])
    ato_scores = np.sort(test_arr[y_arr == 1])
    n_normal = len(normal_scores)
    n_ato = len(ato_scores)
    normal_denom = max(1, n_normal)

    fp_arr = n_normal - np.searchsorted(normal_scores, thresholds, side="right")
    tp_arr = n_ato - np.searchsorted(ato_scores, thresholds, side="right")
    fn_arr = n_ato - tp_arr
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
) -> list[dict]:
    """Compute threshold sensitivity rows with automatic step sizing for linear, log, or custom grids."""
    eff_max = max(1.0, float(sigma_max))
    if sampling == "log":
        return compute_threshold_sweep(
            test_errors,
            val_errors,
            y_test,
            sampling="log",
            sigma_min=0.5,
            sigma_max=eff_max,
            steps=24,
        )
    if sigmas is None:
        linear_steps = min(60, max(23, int(round((eff_max - 0.5) / 0.25)) + 1))
        return compute_threshold_sweep(
            test_errors,
            val_errors,
            y_test,
            sampling="linear",
            sigma_min=0.5,
            sigma_max=eff_max,
            steps=linear_steps,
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
    eval_bundle: dict,
    sigma: float = 3.0,
    *,
    processed_dir: str | None = None,
    f_beta: float = 2.0,
    decision_mode: str = "sigma",
    enable_rule_escalation: bool = True,
    top_k: int = 3,
) -> dict:
    """Run metrics, 4-tier RBA decisions, and top-k feature explanations from an evaluation bundle."""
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

    metrics = evaluate_predictions(test_errors, val_errors, y_test, sigma=sigma, f_beta=f_beta)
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
    decisions = decide_batch(test_errors, val_errors, feature_rows=feature_rows, config=decision_cfg)
    explanations = explain_all_windows(
        eval_bundle["test_last_sq_errors"],
        num_cols,
        test_last_inputs=eval_bundle["test_last_inputs"],
        scaler=scaler,
        top_k=top_k,
    )

    metrics["decisions"] = decisions
    metrics["tier_summary"] = summarize_decisions(decisions)
    metrics["explanations"] = explanations
    metrics["scoring_mode"] = eval_bundle.get("scoring_mode", "mse")
    return metrics


def align_test_window_context(
    meta: dict,
    n_windows: int,
    *,
    raw_df=None,
):
    """Return raw end-of-window session metadata aligned to the n_windows test windows, or None."""
    import polars as pl

    from core.preprocess import build_features, compute_split_indices, ensure_datetime_timestamp

    if raw_df is None:
        input_parquet = meta.get("input_parquet")
        if not input_parquet or not os.path.isfile(input_parquet):
            return None
        raw_df = pl.read_parquet(input_parquet)

    seq_len = int(meta.get("seq_len", 10))
    splits = meta.get("splits")
    if splits is None:
        feat_df = build_features(
            raw_df,
            fail_window=int(meta.get("fail_window", 5)),
            fast_switch_sec=int(meta.get("fast_switch_sec", 7200)),
        )
        splits = compute_split_indices(
            feat_df,
            seq_len=seq_len,
            train_ratio=float(meta.get("train_ratio", 0.8)),
            test_buffer=int(meta.get("test_buffer", 30)),
        )

    val_end_idx = int(splits["val_end_idx"])
    sorted_raw = ensure_datetime_timestamp(raw_df)
    test_slice_start = val_end_idx + seq_len - 1
    if test_slice_start + n_windows <= sorted_raw.height:
        test_raw = sorted_raw.slice(test_slice_start, n_windows)
    else:
        test_raw = sorted_raw.slice(max(0, sorted_raw.height - n_windows), n_windows)
    if test_raw.height != n_windows:
        return None

    context_cols = [
        c
        for c in (
            "Login Timestamp",
            "Country",
            "City",
            "ASN",
            "Device Type",
            "Login Successful",
            "Is Attack IP",
        )
        if c in test_raw.columns
    ]
    ctx_pd = test_raw.select(context_cols).to_pandas()
    if "Login Timestamp" in ctx_pd.columns:
        ctx_pd["Login Timestamp"] = ctx_pd["Login Timestamp"].astype(str)
    return ctx_pd.reset_index(drop=True)


def save_anomaly_plot(
    test_errors: np.ndarray,
    metrics: dict,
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

    y_label = "Mahalanobis Mesafesi" if scoring_mode == "mahalanobis" else "MSE"
    os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(test_errors, label=f"Anomaly Score ({y_label})", color="blue", alpha=0.7)
    plt.axhline(
        metrics["threshold"],
        color="red",
        linestyle="--",
        label=f"Anomaly Threshold ({metrics['sigma']}σ)",
    )
    ato_indices = metrics.get("ato_indices") or (
        [metrics["ato_idx"]] if metrics.get("ato_idx") is not None else []
    )
    if ato_indices:
        plt.scatter(
            ato_indices,
            [test_errors[i] for i in ato_indices],
            color="red",
            s=100,
            label="ATO Event",
            zorder=5,
        )
    plt.title(f"Test Seti Anomali Skorları ({scoring_mode.upper()})")
    plt.xlabel("Zaman Adımı (Pencere İndeksi)")
    plt.ylabel(y_label)
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
    return plot_path
