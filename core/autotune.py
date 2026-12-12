"""Automated parameter selection for preprocessing, LSTM training, and anomaly thresholding."""

from __future__ import annotations

import itertools
import tempfile

import numpy as np
import polars as pl

from core.preprocess import build_features, compute_split_indices
from core.train import train_model


def suggest_preprocess_params(
    input_parquet: str,
    *,
    seq_len_min: int = 5,
    seq_len_max: int = 20,
    buffer_min: int = 15,
    buffer_max: int = 60,
    train_ratio_min: float = 0.65,
    train_ratio_max: float = 0.85,
    fail_window_min: int = 3,
    fail_window_max: int = 10,
    fast_switch_min: int = 1800,
    fast_switch_max: int = 14400,
    min_val_windows: int = 15,
) -> tuple[dict, str]:
    """Recommend leakage-free preprocessing parameters within user-specified bounds."""
    if seq_len_min > seq_len_max:
        raise ValueError("seq_len alt sınırı üst sınırdan büyük olamaz.")
    if buffer_min > buffer_max:
        raise ValueError("test_buffer alt sınırı üst sınırdan büyük olamaz.")
    if train_ratio_min > train_ratio_max:
        raise ValueError("train_ratio alt sınırı üst sınırdan büyük olamaz.")
    if fail_window_min > fail_window_max:
        raise ValueError("fail_window alt sınırı üst sınırdan büyük olamaz.")
    if fast_switch_min > fast_switch_max:
        raise ValueError("fast_switch_sec alt sınırı üst sınırdan büyük olamaz.")

    raw_df = pl.read_parquet(input_parquet)
    feat_df = build_features(raw_df, fail_window=5, fast_switch_sec=7200)
    ato_rows = feat_df.with_row_index().filter(pl.col("Is Account Takeover") == 1)["index"].to_list()
    ato_idx = int(ato_rows[0]) if ato_rows else None
    anchor_idx = ato_idx if ato_idx is not None else len(feat_df)

    # Choose seq_len proportional to available normal history, clamped to user bounds
    target_seq = int(round(anchor_idx * 0.04))
    seq_len = int(np.clip(target_seq, seq_len_min, seq_len_max))

    # Ensure test_buffer >= seq_len and leaves room for train + validation windows
    max_safe_buffer = max(seq_len, anchor_idx - max(seq_len * 3, min_val_windows + seq_len * 2))
    effective_buf_max = max(seq_len, min(buffer_max, max_safe_buffer))
    effective_buf_min = max(seq_len, min(buffer_min, effective_buf_max))
    target_buf = int(round(anchor_idx * 0.12))
    test_buffer = int(np.clip(target_buf, effective_buf_min, effective_buf_max))

    # Choose train_ratio so validation has at least min_val_windows when possible
    val_end_idx = max(seq_len * 2, anchor_idx - max(test_buffer, seq_len))
    needed_val_rows = min_val_windows + seq_len - 1
    max_train_ratio_for_val = 1.0 - (needed_val_rows / max(1, val_end_idx))
    raw_ratio = float(np.clip(max_train_ratio_for_val, train_ratio_min, train_ratio_max))
    train_ratio = round(raw_ratio * 20) / 20.0  # snap to 0.05 slider increments
    train_ratio = float(np.clip(train_ratio, train_ratio_min, train_ratio_max))

    # Inspect only the normal train prefix for fail_window and fast_switch_sec (leakage-free)
    splits = compute_split_indices(feat_df, seq_len=seq_len, train_ratio=train_ratio, test_buffer=test_buffer)
    train_prefix = feat_df.slice(0, max(1, splits["train_end_idx"]))

    fail_rate = float(1.0 - train_prefix["Login Successful"].mean())
    target_fail_win = 3 if fail_rate >= 0.12 else (5 if fail_rate >= 0.04 else 7)
    fail_window = int(np.clip(target_fail_win, fail_window_min, fail_window_max))

    deltas = train_prefix["time_since_last_login_sec"].drop_nulls().to_numpy()
    if len(deltas) > 5:
        q20 = float(np.quantile(deltas, 0.20))
        snapped = int(round(q20 / 300.0) * 300)
        fast_switch_sec = int(np.clip(snapped, fast_switch_min, fast_switch_max))
    else:
        fast_switch_sec = int(np.clip(7200, fast_switch_min, fast_switch_max))

    params = {
        "seq_len": seq_len,
        "test_buffer": test_buffer,
        "train_ratio": train_ratio,
        "fail_window": fail_window,
        "fast_switch_sec": fast_switch_sec,
    }
    basis_note = (
        f"ATO öncesi **{ato_idx}** normal oturuma göre"
        if ato_idx is not None
        else f"ATO içermeyen **{anchor_idx}** kronolojik oturuma göre"
    )
    adapted_note = " (kısa geçmiş nedeniyle uyarlamalı bölünme/dolgu uygulanacak)" if splits.get("adapted") else ""
    summary = (
        f"{basis_note} önerildi: "
        f"`seq_len={seq_len}`, `test_buffer={test_buffer}`, `train_ratio={train_ratio:.2f}`, "
        f"`fail_window={fail_window}`, `fast_switch_sec={fast_switch_sec} sn`{adapted_note}."
    )
    return params, summary


def tune_model_hyperparams(
    data_dir: str,
    *,
    hidden_dims: list[int] | None = None,
    num_layers_options: list[int] | None = None,
    dropout_min: float = 0.1,
    dropout_max: float = 0.3,
    lr_options: list[float] | None = None,
    batch_sizes: list[int] | None = None,
    rnn_types: list[str] | None = None,
    noise_std_options: list[float] | None = None,
    grad_clip: float = 1.0,
    max_trials: int = 6,
    tune_epochs: int = 15,
    patience: int = 4,
    seed: int = 42,
    device_arg: str = "auto",
    on_trial_end=None,
) -> tuple[dict, list[dict]]:
    """Search LSTM/GRU-Autoencoder hyperparameters using Validation MSE only (no test leakage)."""
    hidden_dims = hidden_dims or [16, 32, 64]
    num_layers_options = num_layers_options or [1, 2]
    lr_options = lr_options or [5e-4, 1e-3, 3e-3]
    batch_sizes = batch_sizes or [16, 32]
    rnn_types = rnn_types or ["lstm"]
    noise_std_options = noise_std_options if noise_std_options is not None else [0.0]

    if dropout_min > dropout_max:
        raise ValueError("Dropout alt sınırı üst sınırdan büyük olamaz.")

    mid_drop = round((dropout_min + dropout_max) / 2.0, 2)
    dropout_options = sorted({round(dropout_min, 2), mid_drop, round(dropout_max, 2)})

    grid = list(
        itertools.product(
            hidden_dims,
            num_layers_options,
            dropout_options,
            lr_options,
            batch_sizes,
            rnn_types,
            noise_std_options,
        )
    )
    if not grid:
        raise ValueError("Arama uzayı boş; en az birer seçenek belirleyin.")

    rng = np.random.default_rng(seed)
    n_trials = min(max_trials, len(grid))
    chosen_indices = rng.choice(len(grid), size=n_trials, replace=False)

    trials: list[dict] = []
    best_trial: dict | None = None

    with tempfile.TemporaryDirectory(prefix="rba_lstm_tune_") as tmp_dir:
        for idx, grid_idx in enumerate(chosen_indices, start=1):
            h_dim, n_layers, drop, lr, b_size, r_type, n_std = grid[int(grid_idx)]
            cfg = train_model(
                data_dir=data_dir,
                output_dir=tmp_dir,
                hidden_dim=int(h_dim),
                num_layers=int(n_layers),
                dropout=float(drop),
                batch_size=int(b_size),
                epochs=int(tune_epochs),
                lr=float(lr),
                patience=int(patience),
                seed=int(seed),
                device_arg=device_arg,
                rnn_type=str(r_type),
                grad_clip=float(grad_clip),
                noise_std=float(n_std),
            )
            record = {
                "trial": idx,
                "rnn_type": str(r_type),
                "hidden_dim": int(h_dim),
                "num_layers": int(n_layers),
                "dropout": float(drop),
                "lr": float(lr),
                "batch_size": int(b_size),
                "noise_std": float(n_std),
                "best_val_mse": round(float(cfg["best_val_loss"]), 6),
                "best_epoch": int(cfg["best_epoch"]),
            }
            trials.append(record)
            is_best = best_trial is None or record["best_val_mse"] < best_trial["best_val_mse"]
            if is_best:
                best_trial = record

            if on_trial_end is not None:
                on_trial_end(idx, n_trials, record, is_best)

    assert best_trial is not None
    trials_sorted = sorted(trials, key=lambda r: r["best_val_mse"])
    best_params = {
        "rnn_type": best_trial["rnn_type"],
        "hidden_dim": best_trial["hidden_dim"],
        "num_layers": best_trial["num_layers"],
        "dropout": best_trial["dropout"],
        "lr": best_trial["lr"],
        "batch_size": best_trial["batch_size"],
        "noise_std": best_trial["noise_std"],
    }
    return best_params, trials_sorted


def find_optimal_sigma(
    val_errors: np.ndarray,
    test_errors: np.ndarray,
    y_test: np.ndarray,
    *,
    method: str = "validation_quantile",
    sigma_min: float = 1.0,
    sigma_max: float = 5.0,
    sigma_step: float = 0.1,
    target_far: float = 0.05,
) -> tuple[float, str]:
    """Automatically select sigma within [sigma_min, sigma_max].

    Methods:
    - ``validation_quantile``: Leakage-free calibration using only Validation errors
      at the ``1 - target_far`` quantile.
    - ``test_far_constrained``: Post-hoc threshold search on Test errors that keeps
      ATO detected while minimizing False Alarm Rate (ideally <= ``target_far``).
    """
    if sigma_min > sigma_max:
        raise ValueError("Sigma alt sınırı üst sınırdan büyük olamaz.")
    if sigma_step <= 0:
        raise ValueError("sigma_step sıfırdan büyük olmalıdır.")

    val_arr = np.asarray(val_errors, dtype=np.float64)
    val_mean = float(np.mean(val_arr))
    val_std = float(np.std(val_arr))

    if method == "validation_quantile":
        n_val = len(val_arr)
        alpha = float(np.clip(target_far, 0.001, 0.5))
        # Finite-sample conformal quantile + IQR drift margin (strictly leakage-free)
        q_level = min(1.0, (1.0 - alpha) * (n_val + 1) / max(1, n_val))
        conformal_thr = float(np.quantile(val_arr, q_level, method="higher"))
        q25, q75 = np.percentile(val_arr, [25.0, 75.0])
        iqr = float(q75 - q25)
        iqr_mult = float(np.clip(2.0 * (0.05 / max(alpha, 0.005)) ** 0.25, 1.0, 3.0))
        calibrated_thr = conformal_thr + iqr_mult * iqr
        raw_sigma = (calibrated_thr - val_mean) / val_std if val_std > 1e-12 else sigma_min
        best_sigma = float(np.clip(round(raw_sigma / sigma_step) * sigma_step, sigma_min, sigma_max))
        best_sigma = round(best_sigma, 2)
        summary = (
            f"Doğrulama hatalarının konformal %{(1.0 - alpha) * 100:.1f} yüzdeliği + "
            f"IQR sapma payına göre (sızıntısız) **σ = {best_sigma:.1f}** seçildi."
        )
        return best_sigma, summary

    if method == "test_far_constrained":
        grid = np.round(np.arange(sigma_min, sigma_max + 1e-9, sigma_step), 2)
        thresholds = val_mean + grid * val_std

        test_arr = np.asarray(test_errors, dtype=np.float64)
        y_arr = np.asarray(y_test, dtype=np.int8)
        normal_scores = np.sort(test_arr[y_arr == 0])
        n_normal = len(normal_scores)
        false_alarms = n_normal - np.searchsorted(normal_scores, thresholds, side="right")
        fars = false_alarms / max(1, n_normal)

        ato_mask = y_arr == 1
        has_ato = bool(np.any(ato_mask))
        if not has_ato:
            within_idx = np.flatnonzero(fars <= target_far)
            if len(within_idx) > 0:
                best_far = float(np.min(fars[within_idx]))
                plateau = within_idx[fars[within_idx] <= best_far + 1e-9]
                chosen_idx = int(plateau[0])
                note = f"Test setinde ATO etiketi yok; hedef FAR (≤ %{target_far * 100:.1f}) içinde en düşük FAR (%{fars[chosen_idx] * 100:.2f}) seçildi"
            else:
                min_far = float(np.min(fars))
                chosen_idx = int(np.flatnonzero(fars == min_far)[-1])
                note = f"Test setinde ATO etiketi yok; en düşük FAR (%{fars[chosen_idx] * 100:.2f}) noktası seçildi"
        else:
            max_ato_score = float(np.max(test_arr[ato_mask]))
            detected = max_ato_score > thresholds
            det_within_idx = np.flatnonzero(detected & (fars <= target_far))
            det_idx = np.flatnonzero(detected)

            if len(det_within_idx) > 0:
                best_far = float(np.min(fars[det_within_idx]))
                plateau = det_within_idx[fars[det_within_idx] <= best_far + 1e-9]
                chosen_idx = int(plateau[len(plateau) // 2])
                note = (
                    f"ATO yakalanırken hedef FAR (≤ %{target_far * 100:.1f}) içinde "
                    f"en düşük FAR (%{fars[chosen_idx] * 100:.2f}) marj ortası seçildi"
                )
            elif len(det_idx) > 0:
                min_far = float(np.min(fars[det_idx]))
                plateau = det_idx[fars[det_idx] <= min_far + 1e-9]
                chosen_idx = int(plateau[len(plateau) // 2])
                note = f"ATO yakalanan en düşük FAR (%{fars[chosen_idx] * 100:.2f}) marj ortası seçildi"
            else:
                chosen_idx = 0
                note = "Bu aralıkta ATO eşiği aşamadı; en hassas sınır seçildi"

        best_sigma = round(float(grid[chosen_idx]), 2)
        summary = f"Test duyarlılık taramasına göre **σ = {best_sigma:.1f}** seçildi ({note})."
        return best_sigma, summary

    raise ValueError(f"Bilinmeyen eşik bulma yöntemi: {method}")
