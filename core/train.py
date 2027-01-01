"""Training loop and device resolution for the LSTM-Autoencoder."""

from __future__ import annotations

import json
import os
import random
from collections.abc import Callable

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from torch import nn
from torch.utils.data import DataLoader

from core.model import LSTMAutoencoder, RBADataset
from core.registry import allocate_version_dir, commit_version, compute_meta_hash
from core.schema import atomic_write_json
from core.scoring import FeatureEqualizer, OneOfNScoreModel, ScoreNormalizer


def _fit_mahalanobis_stats(val_residuals: np.ndarray, reg_eps: float = 1e-5) -> dict[str, np.ndarray]:
    """Fit mean, Ledoit-Wolf regularized covariance, precision, and validation Mahalanobis scores."""
    res = np.asarray(val_residuals, dtype=np.float64)
    n_samples, n_features = res.shape
    mu = np.mean(res, axis=0)
    centered = res - mu

    if n_samples >= 2:
        try:
            lw = LedoitWolf(assume_centered=True).fit(centered)
            cov = lw.covariance_ + reg_eps * np.eye(n_features, dtype=np.float64)
        except Exception:  # noqa: BLE001
            cov = np.cov(centered, rowvar=False)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]], dtype=np.float64)
            cov = cov + reg_eps * np.eye(n_features, dtype=np.float64)
    else:
        cov = np.eye(n_features, dtype=np.float64)

    precision = np.linalg.pinv(cov)
    val_mahalanobis = np.einsum("ij,jk,ik->i", centered, precision, centered)
    val_mahalanobis = np.maximum(val_mahalanobis, 0.0)
    return {
        "mu": mu,
        "cov": cov,
        "precision": precision,
        "val_mahalanobis": val_mahalanobis,
    }


def _fit_oof_mahalanobis_stats(
    residuals: np.ndarray,
    n_folds: int,
    reg_eps: float = 1e-5,
) -> dict[str, np.ndarray]:
    """Fit full-data Mahalanobis parameters with K-fold out-of-fold validation distances.

    Uses contiguous (non-shuffled) folds over normal residuals only so validation
    calibration scores are strictly out-of-fold without touching test data.
    """
    res = np.asarray(residuals, dtype=np.float64)
    n_samples = res.shape[0]
    k = int(n_folds)
    if k < 2 or n_samples < k:
        return _fit_mahalanobis_stats(res, reg_eps=reg_eps)

    full_stats = _fit_mahalanobis_stats(res, reg_eps=reg_eps)
    oof_scores = np.zeros(n_samples, dtype=np.float64)
    indices = np.arange(n_samples)
    for fold_idx in np.array_split(indices, k):
        mask = np.ones(n_samples, dtype=bool)
        mask[fold_idx] = False
        fold_stats = _fit_mahalanobis_stats(res[mask], reg_eps=reg_eps)
        diff = res[fold_idx] - fold_stats["mu"]
        dists = np.einsum("ij,jk,ik->i", diff, fold_stats["precision"], diff)
        oof_scores[fold_idx] = np.maximum(dists, 0.0)

    full_stats["val_mahalanobis"] = oof_scores
    full_stats["oof_folds"] = np.array(k, dtype=np.int64)
    return full_stats


def available_devices() -> list[str]:
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    devices.append("cpu")
    return devices


def resolve_device(device_arg: str) -> torch.device:
    available = available_devices()
    if device_arg == "auto":
        return torch.device(available[0])

    if device_arg == "cuda" and not torch.cuda.is_available():
        alts = ", ".join(f"'{d}'" for d in ["auto", *available])
        raise RuntimeError(
            "CUDA bu sistemde kullanılamıyor (uyumlu NVIDIA GPU bulunamadı veya PyTorch CUDA desteğiyle kurulmamış). "
            f"Kullanılabilir seçenekler: {alts}."
        )
    if device_arg == "mps" and not torch.backends.mps.is_available():
        alts = ", ".join(f"'{d}'" for d in ["auto", *available])
        raise RuntimeError(
            "Apple Silicon GPU (MPS) bu sistemde kullanılamıyor. "
            f"Kullanılabilir seçenekler: {alts}."
        )
    return torch.device(device_arg)


def train_model(
    data_dir: str = "artifacts/processed",
    output_dir: str = "artifacts/model",
    hidden_dim: int = 32,
    num_layers: int = 2,
    dropout: float = 0.2,
    batch_size: int = 32,
    epochs: int = 50,
    lr: float = 1e-3,
    patience: int = 5,
    seed: int = 42,
    device_arg: str = "auto",
    rnn_type: str = "lstm",
    grad_clip: float = 1.0,
    noise_std: float = 0.0,
    use_lr_scheduler: bool = True,
    use_cat_heads: bool = False,
    transfer_encoder_state: bool = False,
    cat_loss_weight: float = 0.2,
    oof_mahalanobis_folds: int = 0,
    on_epoch_end: Callable[[int, int, float, float, bool], None] | None = None,
    version_note: str | None = None,
) -> dict:
    if epochs < 1:
        raise ValueError(f"epochs en az 1 olmalıdır (verilen: {epochs}).")

    os.makedirs(output_dir, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = resolve_device(device_arg)

    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_data = torch.load(os.path.join(data_dir, "train.pt"), weights_only=True)
    val_data = torch.load(os.path.join(data_dir, "val.pt"), weights_only=True)
    if len(train_data["X_num"]) == 0:
        raise ValueError("train.pt contains 0 windows; cannot train model.")
    if len(val_data["X_num"]) == 0:
        raise ValueError("val.pt contains 0 windows; cannot train model.")

    train_loader = DataLoader(
        RBADataset(train_data["X_num"], train_data["X_cat"]),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        RBADataset(val_data["X_num"], val_data["X_cat"]),
        batch_size=batch_size,
        shuffle=False,
    )

    model = LSTMAutoencoder(
        num_dim=len(meta["num_cols"]),
        cat_dims=meta["cat_dims"],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        rnn_type=rnn_type,
        use_cat_heads=use_cat_heads,
        transfer_encoder_state=transfer_encoder_state,
    ).to(device)

    criterion = nn.MSELoss()
    cat_criterion = nn.CrossEntropyLoss() if use_cat_heads and len(meta["cat_dims"]) > 0 else None
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
        )
        if use_lr_scheduler
        else None
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_errors = None
    best_val_last_residuals = None
    patience_counter = 0
    stopped_early = False
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_num, batch_cat in train_loader:
            batch_num, batch_cat = batch_num.to(device), batch_cat.to(device)
            optimizer.zero_grad()
            num_in = batch_num + noise_std * torch.randn_like(batch_num) if noise_std > 0.0 else batch_num
            if cat_criterion is not None:
                recon, cat_logits = model.forward_with_cat(num_in, batch_cat)
                num_loss = criterion(recon, batch_num)
                cat_loss = sum(
                    cat_criterion(logits.reshape(-1, logits.size(-1)), batch_cat[:, :, i].reshape(-1))
                    for i, logits in enumerate(cat_logits)
                ) / float(len(cat_logits))
                loss = num_loss + float(cat_loss_weight) * cat_loss
            else:
                recon = model(num_in, batch_cat)
                loss = criterion(recon, batch_num)
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_loss += loss.item() * batch_num.size(0)

        model.eval()
        val_loss = 0.0
        val_errors = []
        val_last_residuals = []
        with torch.no_grad():
            for batch_num, batch_cat in val_loader:
                batch_num, batch_cat = batch_num.to(device), batch_cat.to(device)
                recon = model(batch_num, batch_cat)
                loss = criterion(recon, batch_num)
                val_loss += loss.item() * batch_num.size(0)
                err = torch.mean((recon - batch_num) ** 2, dim=[1, 2])
                val_errors.extend(err.cpu().numpy())
                last_res = (recon[:, -1, :] - batch_num[:, -1, :]).cpu().numpy()
                val_last_residuals.append(last_res)

        train_loss /= len(train_data["X_num"])
        val_loss /= len(val_data["X_num"])
        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append({
            "epoch": epoch,
            "train_mse": float(train_loss),
            "val_mse": float(val_loss),
            "lr": current_lr,
        })

        if scheduler is not None:
            scheduler.step(val_loss)

        is_best = bool(np.isfinite(val_loss) and val_loss < best_val_loss)
        if is_best:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_val_errors = np.array(val_errors, dtype=np.float64)
            best_val_last_residuals = np.concatenate(val_last_residuals, axis=0)
            patience_counter = 0
        else:
            patience_counter += 1

        if on_epoch_end is not None:
            on_epoch_end(epoch, epochs, float(train_loss), float(val_loss), is_best)

        if not is_best and patience_counter >= patience:
            stopped_early = True
            break

    if best_val_errors is None or best_state_dict is None:
        raise RuntimeError(
            "Doğrulama kaybı tüm epoch'larda geçersiz (NaN/Inf) oldu; model kaydedilmedi."
        )

    data_meta_hash = compute_meta_hash(meta)
    version_id, version_dir = allocate_version_dir(output_dir)

    torch.save(best_state_dict, os.path.join(version_dir, "best_model.pt"))
    np.save(os.path.join(version_dir, "val_errors.npy"), best_val_errors)
    stats_payload: dict[str, np.ndarray] = {}
    if best_val_last_residuals is not None:
        if oof_mahalanobis_folds >= 2:
            maha_stats = _fit_oof_mahalanobis_stats(best_val_last_residuals, n_folds=oof_mahalanobis_folds)
        else:
            maha_stats = _fit_mahalanobis_stats(best_val_last_residuals)
        stats_payload.update(maha_stats)
        equalizer = FeatureEqualizer().fit(best_val_last_residuals ** 2)
        stats_payload["val_feat_log_mean"] = equalizer.val_feat_log_mean
        stats_payload["val_feat_log_std"] = equalizer.val_feat_log_std
    if stats_payload:
        np.savez(os.path.join(version_dir, "val_error_stats.npz"), **stats_payload)

    one_of_n_model = OneOfNScoreModel().fit(best_val_errors)
    score_normalizer = ScoreNormalizer().fit(best_val_errors, n_train=len(train_data["X_num"]))

    train_config = {
        "version_id": version_id,
        "data_meta_hash": data_meta_hash,
        "profile_id": meta.get("profile_id"),
        "profile_hash": meta.get("profile_hash"),
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "rnn_type": model.rnn_type,
        "num_dim": len(meta["num_cols"]),
        "num_cols": list(meta["num_cols"]),
        "cat_dims": list(meta["cat_dims"]),
        "seq_len": meta.get("seq_len"),
        "grad_clip": float(grad_clip),
        "noise_std": float(noise_std),
        "use_lr_scheduler": bool(use_lr_scheduler),
        "use_cat_heads": bool(use_cat_heads),
        "transfer_encoder_state": bool(transfer_encoder_state),
        "cat_loss_weight": float(cat_loss_weight),
        "oof_mahalanobis_folds": int(oof_mahalanobis_folds),
        "batch_size": batch_size,
        "lr": lr,
        "patience": patience,
        "seed": seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "best_val_loss": best_val_loss,
        "history": history,
        "one_of_n_model": one_of_n_model.to_dict(),
        "score_normalizer": score_normalizer.to_dict(),
    }
    atomic_write_json(os.path.join(version_dir, "model_config.json"), train_config)

    commit_version(
        output_dir,
        version_id,
        train_config,
        data_meta_hash=data_meta_hash,
        note=version_note,
    )

    return train_config
