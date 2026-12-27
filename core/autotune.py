"""Automated parameter selection for preprocessing, LSTM training, and anomaly thresholding."""

from __future__ import annotations

import itertools
import math
import os
import tempfile
import warnings

import numpy as np
import polars as pl
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from core.preprocess import build_features, compute_split_indices
from core.train import train_model


def _estimate_acf_lag(df: pl.DataFrame, min_lag: int, max_lag: int) -> int | None:
    """Return the largest lag in [min_lag, max_lag] with significant mean |ACF|."""
    n = len(df)
    upper = min(max_lag, n // 3)
    if upper < min_lag or n < 12:
        return None

    cols = [
        c
        for c in ("log_time_delta", "hour_sin", "hour_cos", "log_event_count_24h")
        if c in df.columns
    ]
    series_list: list[np.ndarray] = []
    for col in cols:
        arr = df[col].fill_null(0.0).to_numpy().astype(np.float64)
        std = float(np.std(arr))
        if std > 1e-8:
            series_list.append((arr - float(np.mean(arr))) / std)
    if not series_list:
        return None

    threshold = 1.96 / math.sqrt(n)
    sig_lag: int | None = None
    for lag in range(min_lag, upper + 1):
        acfs = [abs(float(np.dot(s[:-lag], s[lag:]) / (n - lag))) for s in series_list]
        if float(np.mean(acfs)) >= threshold:
            sig_lag = lag
    return sig_lag


def _estimate_burst_length(deltas: np.ndarray, gap_sec: float = 21600.0) -> int | None:
    """Estimate 75th-percentile login burst length (sessions separated by > gap_sec)."""
    if len(deltas) < 6:
        return None
    breaks = np.flatnonzero(deltas > gap_sec)
    edges = np.concatenate(([0], breaks + 1, [len(deltas) + 1]))
    lengths = np.diff(edges)
    if len(lengths) < 2:
        return None
    return round(float(np.quantile(lengths, 0.75)))


def _p90_failure_streak(login_success: np.ndarray) -> float:
    """Return 90th-percentile length of consecutive failed-login streaks."""
    failed = (login_success == 0).astype(np.int8)
    if not np.any(failed):
        return 0.0
    padded = np.concatenate(([0], failed, [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    streaks = ends - starts
    return float(np.quantile(streaks, 0.90)) if len(streaks) > 0 else 0.0


def suggest_preprocess_params(
    input_parquet: str,
    profile,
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
    """Recommend leakage-free preprocessing parameters using train-prefix cadence, ACF, and split budgets."""
    if seq_len_min > seq_len_max:
        raise ValueError("seq_len_min cannot exceed seq_len_max.")
    if buffer_min > buffer_max:
        raise ValueError("buffer_min cannot exceed buffer_max.")
    if train_ratio_min > train_ratio_max:
        raise ValueError("train_ratio_min cannot exceed train_ratio_max.")
    if fail_window_min > fail_window_max:
        raise ValueError("fail_window_min cannot exceed fail_window_max.")
    if fast_switch_min > fast_switch_max:
        raise ValueError("fast_switch_min cannot exceed fast_switch_max.")

    raw_df = pl.read_parquet(input_parquet)
    feat_df, _, _ = build_features(raw_df, profile, fail_window=5, fast_switch_sec=7200)
    base_splits = compute_split_indices(
        feat_df,
        profile,
        seq_len=seq_len_min,
        train_ratio=train_ratio_max,
        test_buffer=max(buffer_min, seq_len_min),
    )
    first_anom = base_splits.get("first_anomaly_idx")
    strategy = base_splits.get("strategy", "chronological_tail")
    anchor_idx = (
        int(first_anom)
        if (strategy == "pre_anomaly_anchor" and first_anom is not None)
        else feat_df.height
    )

    # Strictly causal train-only probe prefix for cadence/ACF estimation (never touches Val or Test)
    probe_len = max(1, int(anchor_idx * train_ratio_min))
    probe_df = feat_df.slice(0, probe_len)
    probe_deltas = (
        probe_df["_time_delta_sec"].drop_nulls().to_numpy()
        if "_time_delta_sec" in probe_df.columns
        else np.array([], dtype=np.float64)
    )

    # 1. Choose seq_len from temporal autocorrelation + burst cadence, capped by data budget
    acf_lag = _estimate_acf_lag(probe_df, seq_len_min, seq_len_max)
    burst_len = _estimate_burst_length(probe_deltas)
    signals = [v for v in (acf_lag, burst_len) if v is not None]
    behavioral_seq = max(signals) if signals else round(anchor_idx * 0.04)
    budget_seq_cap = max(seq_len_min, (anchor_idx - min_val_windows) // 6)
    seq_len = int(np.clip(min(behavioral_seq, budget_seq_cap), seq_len_min, seq_len_max))

    # 2. Choose test_buffer for reliable FAR resolution (~15-40 normal test windows)
    target_normal_test_win = int(np.clip(round(anchor_idx * 0.15), 15, 40))
    target_buf = seq_len + target_normal_test_win - 1
    max_safe_buffer = max(seq_len, anchor_idx - max(seq_len * 3, min_val_windows + seq_len * 2))
    effective_buf_max = max(seq_len, min(buffer_max, max_safe_buffer))
    effective_buf_min = max(seq_len, min(buffer_min, effective_buf_max))
    test_buffer = int(np.clip(target_buf, effective_buf_min, effective_buf_max))

    # 3. Choose train_ratio to give Validation enough windows for conformal + Ledoit-Wolf calibration
    val_end_idx = max(seq_len * 2, anchor_idx - max(test_buffer, seq_len))
    avail_windows = max(1, val_end_idx - seq_len + 1)
    target_val_windows = max(min_val_windows, min(60, round(0.22 * avail_windows)))
    needed_val_rows = target_val_windows + seq_len - 1
    raw_ratio = float(np.clip(1.0 - (needed_val_rows / max(1, val_end_idx)), train_ratio_min, train_ratio_max))
    train_ratio = round(raw_ratio * 20) / 20.0
    train_ratio = float(np.clip(train_ratio, train_ratio_min, train_ratio_max))

    # Inspect only the exact Train split for outcome/geo parameters (leakage-free)
    splits = compute_split_indices(
        feat_df,
        profile,
        seq_len=seq_len,
        train_ratio=train_ratio,
        test_buffer=test_buffer,
    )
    train_prefix = feat_df.slice(0, max(1, int(splits["train_end_idx"])))

    # 4. Choose fail_window when outcome role is active
    if "outcome" in train_prefix.columns:
        outcome_ok = train_prefix["outcome"].fill_null(1).to_numpy()
        fail_rate = float(1.0 - np.mean(outcome_ok)) if len(outcome_ok) > 0 else 0.0
        if fail_rate <= 1e-6:
            target_fail_win = 4
        else:
            p90_streak = _p90_failure_streak(outcome_ok)
            noise_win = round(3.0 + 35.0 * fail_rate)
            target_fail_win = max(math.ceil(p90_streak) + 2, noise_win)
        fail_window = int(np.clip(target_fail_win, fail_window_min, fail_window_max))
    else:
        fail_window = int(np.clip(5, fail_window_min, fail_window_max))

    # 5. Choose fast_switch_sec when geo/country role is active
    deltas = (
        train_prefix["_time_delta_sec"].drop_nulls().to_numpy()
        if "_time_delta_sec" in train_prefix.columns
        else np.array([], dtype=np.float64)
    )
    if "country_changed" in train_prefix.columns and "_time_delta_sec" in train_prefix.columns:
        switch_deltas = (
            train_prefix.filter(
                (pl.col("country_changed") == 1) & (pl.col("_time_delta_sec") > 0)
            )["_time_delta_sec"]
            .drop_nulls()
            .to_numpy()
        )
    else:
        switch_deltas = np.array([], dtype=np.float64)

    if len(switch_deltas) > 0:
        raw_fast = 0.5 * float(np.quantile(switch_deltas, 0.10))
    elif len(deltas) > 5:
        raw_fast = float(np.clip(np.median(deltas), 7200.0, 14400.0))
    else:
        raw_fast = 7200.0
    snapped_fast = int(round(raw_fast / 300.0) * 300)
    fast_switch_sec = int(np.clip(snapped_fast, fast_switch_min, fast_switch_max))

    params = {
        "seq_len": seq_len,
        "test_buffer": test_buffer,
        "train_ratio": train_ratio,
        "fail_window": fail_window,
        "fast_switch_sec": fast_switch_sec,
    }
    basis_note = (
        f"Based on {anchor_idx} normal prefix events ({strategy})"
        if first_anom is not None
        else f"Based on {anchor_idx} unlabeled chronological events ({strategy})"
    )
    adapted_note = " (adaptive short-history split/padding enabled)" if splits.get("adapted") else ""
    summary = (
        f"{basis_note}: seq_len={seq_len}, test_buffer={test_buffer}, "
        f"train_ratio={train_ratio:.2f}, fail_window={fail_window}, "
        f"fast_switch_sec={fast_switch_sec}s{adapted_note}."
    )
    return params, summary


def _encode_candidates(candidates: list[tuple]) -> np.ndarray:
    """Encode hyperparameter tuples into a [0, 1] normalized feature matrix for surrogate modeling."""
    raw = np.array(
        [
            [
                math.log2(max(1, int(h_dim))),
                float(n_layers),
                float(drop) if int(n_layers) > 1 else 0.0,
                math.log10(max(1e-8, float(lr))),
                math.log2(max(1, int(b_size))),
                1.0 if str(r_type).lower() == "gru" else 0.0,
                float(n_std),
            ]
            for h_dim, n_layers, drop, lr, b_size, r_type, n_std in candidates
        ],
        dtype=np.float64,
    )
    mins = raw.min(axis=0)
    spans = raw.max(axis=0) - mins
    return np.where(spans > 1e-12, (raw - mins) / np.where(spans > 1e-12, spans, 1.0), 0.0)


def _pick_maximin(X: np.ndarray, evaluated: list[int], remaining: list[int]) -> int:
    """Pick the unevaluated candidate farthest (Euclidean) from all evaluated candidates."""
    eval_pts = X[evaluated]
    rem_pts = X[remaining]
    dists = np.linalg.norm(rem_pts[:, None, :] - eval_pts[None, :, :], axis=2)
    min_dists = dists.min(axis=1)
    return remaining[int(np.argmax(min_dists))]


def _pick_gp_ei(
    X: np.ndarray,
    evaluated: list[int],
    y_log: list[float],
    remaining: list[int],
    seed: int,
) -> int:
    """Pick the next candidate maximizing Expected Improvement under a Matérn GP surrogate."""
    y_arr = np.asarray(y_log, dtype=np.float64)
    if len(y_arr) < 3 or float(np.std(y_arr)) < 1e-9:
        return _pick_maximin(X, evaluated, remaining)

    try:
        kernel = Matern(nu=2.5, length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(
            noise_level=1e-3, noise_level_bounds=(1e-6, 1.0)
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(X[evaluated], y_arr)
        mu, sigma = gp.predict(X[remaining], return_std=True)
    except Exception:  # noqa: BLE001
        return _pick_maximin(X, evaluated, remaining)

    y_best = float(np.min(y_arr))
    imp = y_best - mu
    safe_sigma = np.maximum(sigma, 1e-9)
    z = np.where(sigma > 1e-9, imp / safe_sigma, 0.0)
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + np.array([math.erf(val / math.sqrt(2.0)) for val in z], dtype=np.float64))
    ei = np.where(sigma > 1e-9, imp * cdf + sigma * phi, np.maximum(imp, 0.0))

    if float(np.max(ei)) <= 1e-12:
        return _pick_maximin(X, evaluated, remaining)
    return remaining[int(np.argmax(ei))]


def _compute_tune_score(
    cfg: dict,
    val_errors: np.ndarray,
    scoring_mode: str = "mse",
) -> tuple[float, float]:
    """Combine Validation MSE with upper-tail tightness (p95), log-tail dispersion, and overfitting gap."""
    val_mse = float(cfg["best_val_loss"])
    val_p95 = float(np.quantile(val_errors, 0.95)) if len(val_errors) > 0 else val_mse
    val_p50 = float(np.quantile(val_errors, 0.50)) if len(val_errors) > 0 else val_mse
    tail_ratio = val_p95 / max(val_mse, 1e-8)
    log_tail_dispersion = float(np.log(max(val_p95, 0.0) + 1e-9) - np.log(max(val_p50, 0.0) + 1e-9))

    best_ep = int(cfg.get("best_epoch", 0))
    history = cfg.get("history", [])
    train_mse = val_mse
    for row in history:
        if int(row.get("epoch", -1)) == best_ep:
            train_mse = float(row.get("train_mse", val_mse))
            break
    overfit_gap = max(0.0, (val_mse - train_mse) / max(train_mse, 1e-8))
    if scoring_mode == "probabilistic":
        tune_score = val_mse * (
            1.0
            + 0.15 * max(0.0, tail_ratio - 1.5)
            + 0.10 * max(0.0, log_tail_dispersion)
            + 0.10 * min(overfit_gap, 2.0)
        )
    else:
        # Softly penalize heavy validation error tails (which inflate sigma thresholds) and severe overfitting
        tune_score = val_mse * (1.0 + 0.15 * max(0.0, tail_ratio - 1.5) + 0.10 * min(overfit_gap, 2.0))
    return float(tune_score), float(val_p95)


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
    scoring_mode: str = "mse",
    on_trial_end=None,
) -> tuple[dict, list[dict]]:
    """Search LSTM/GRU-Autoencoder hyperparameters via GP-EI Bayesian optimization on Validation only."""
    hidden_dims = list(dict.fromkeys(hidden_dims or [16, 32, 64]))
    num_layers_options = list(dict.fromkeys(num_layers_options or [1, 2]))
    lr_options = list(dict.fromkeys(lr_options or [5e-4, 1e-3, 3e-3]))
    batch_sizes = list(dict.fromkeys(batch_sizes or [16, 32]))
    rnn_types = list(dict.fromkeys(str(r).lower() for r in (rnn_types or ["lstm"])))
    noise_std_options = list(dict.fromkeys(noise_std_options if noise_std_options is not None else [0.0]))

    if dropout_min > dropout_max:
        raise ValueError("Dropout alt sınırı üst sınırdan büyük olamaz.")

    mid_drop = round((dropout_min + dropout_max) / 2.0, 2)
    dropout_options = sorted({round(dropout_min, 2), mid_drop, round(dropout_max, 2)})

    # Filter oversized batch sizes when smaller valid batch sizes exist for this user's train set
    train_pt = os.path.join(data_dir, "train.pt")
    n_train = len(torch.load(train_pt, weights_only=True)["X_num"]) if os.path.exists(train_pt) else 64
    valid_batches = [b for b in batch_sizes if b <= n_train]
    effective_batches = valid_batches if valid_batches else [min(batch_sizes)]

    # Deduplicate inert dropout when num_layers == 1 (PyTorch RNN ignores dropout for single-layer models)
    candidates: list[tuple] = []
    for h_dim, n_layers, lr, b_size, r_type, n_std in itertools.product(
        hidden_dims, num_layers_options, lr_options, effective_batches, rnn_types, noise_std_options
    ):
        drops = [round(dropout_min, 2)] if int(n_layers) == 1 else dropout_options
        for drop in drops:
            candidates.append((h_dim, n_layers, drop, lr, b_size, r_type, n_std))

    if not candidates:
        raise ValueError("Arama uzayı boş; en az birer seçenek belirleyin.")

    X_cand = _encode_candidates(candidates)
    n_trials = min(max_trials, len(candidates))
    n_init = min(max(3, n_trials // 2), n_trials)

    # Pick Trial 1 closest to a data-aware prior (hidden_dim & batch_size scaled to train size, lr ~ 1e-3)
    h_prior = float(np.clip(n_train / 8.0, 16.0, 64.0))
    b_prior = float(np.clip(n_train / 8.0, 16.0, 32.0))
    prior_scores = [
        abs(math.log2(max(1, int(c[0]))) - math.log2(h_prior))
        + abs(math.log10(max(1e-8, float(c[3]))) - math.log10(1e-3))
        + 0.5 * abs(math.log2(max(1, int(c[4]))) - math.log2(b_prior))
        for c in candidates
    ]
    first_idx = int(np.argmin(prior_scores))

    evaluated: list[int] = []
    y_log_scores: list[float] = []
    remaining = list(range(len(candidates)))

    trials: list[dict] = []
    best_trial: dict | None = None

    with tempfile.TemporaryDirectory(prefix="rba_lstm_tune_") as tmp_dir:
        for idx in range(1, n_trials + 1):
            if idx == 1:
                cand_idx = first_idx
            elif idx <= n_init:
                cand_idx = _pick_maximin(X_cand, evaluated, remaining)
            else:
                cand_idx = _pick_gp_ei(X_cand, evaluated, y_log_scores, remaining, seed=seed + idx)

            remaining.remove(cand_idx)
            evaluated.append(cand_idx)
            h_dim, n_layers, drop, lr, b_size, r_type, n_std = candidates[cand_idx]

            try:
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
                val_errors = np.load(os.path.join(tmp_dir, "val_errors.npy"))
                tune_score, val_p95 = _compute_tune_score(cfg, val_errors, scoring_mode=scoring_mode)
                val_mse = float(cfg["best_val_loss"])
                best_ep = int(cfg["best_epoch"])
                y_log_scores.append(math.log(max(tune_score, 1e-12)))
            except RuntimeError as exc:
                if "NaN/Inf" not in str(exc):
                    raise
                val_mse = float("inf")
                val_p95 = float("inf")
                tune_score = float("inf")
                best_ep = 0
                finite_logs = [v for v in y_log_scores if math.isfinite(v)]
                y_log_scores.append((max(finite_logs) + 2.0) if finite_logs else 5.0)

            record = {
                "trial": idx,
                "rnn_type": str(r_type),
                "hidden_dim": int(h_dim),
                "num_layers": int(n_layers),
                "dropout": float(drop),
                "lr": float(lr),
                "batch_size": int(b_size),
                "noise_std": float(n_std),
                "best_val_mse": round(val_mse, 6) if math.isfinite(val_mse) else float("inf"),
                "val_p95": round(val_p95, 6) if math.isfinite(val_p95) else float("inf"),
                "tune_score": round(tune_score, 6) if math.isfinite(tune_score) else float("inf"),
                "best_epoch": best_ep,
            }
            trials.append(record)
            is_best = math.isfinite(tune_score) and (
                best_trial is None or record["tune_score"] < best_trial["tune_score"]
            )
            if is_best:
                best_trial = record

            if on_trial_end is not None:
                on_trial_end(idx, n_trials, record, is_best)

    if best_trial is None:
        raise RuntimeError("Tüm hiperparametre denemeleri geçersiz (NaN/Inf) kayıpla sonuçlandı.")

    trials_sorted = sorted(trials, key=lambda r: (r["tune_score"], r["best_val_mse"]))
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
        warnings.warn(
            "method='test_far_constrained' uses labeled test data for post-hoc oracle "
            "threshold selection and introduces test-set leakage; use "
            "method='validation_quantile' for leakage-free calibration.",
            UserWarning,
            stacklevel=2,
        )
        grid = np.round(np.arange(sigma_min, sigma_max + 1e-9, sigma_step), 2)
        thresholds = val_mean + grid * val_std

        test_arr = np.asarray(test_errors, dtype=np.float64)
        y_arr = np.asarray(y_test, dtype=np.int8)
        if not np.any(y_arr >= 0):
            raise ValueError(
                "test_far_constrained requires labeled test data; use 'validation_quantile' for unlabeled datasets."
            )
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
