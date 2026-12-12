import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
from collections.abc import Callable
from torch.utils.data import DataLoader

try:
    from src.model import LSTMAutoencoder, RBADataset
except ImportError:
    from model import LSTMAutoencoder, RBADataset


def parse_args():
    parser = argparse.ArgumentParser(description="LSTM-Autoencoder eğitimi")
    parser.add_argument("--data-dir", type=str, default="artifacts/processed", help="İşlenmiş tensör klasörü")
    parser.add_argument("--output-dir", type=str, default="artifacts/model", help="Model çıktılarının kaydedileceği klasör")
    parser.add_argument("--hidden-dim", type=int, default=32, help="LSTM gizli katman boyutu")
    parser.add_argument("--num-layers", type=int, default=2, help="LSTM katman sayısı")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout oranı")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch boyutu")
    parser.add_argument("--epochs", type=int, default=50, help="Maksimum epoch sayısı")
    parser.add_argument("--lr", type=float, default=1e-3, help="Öğrenme oranı")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping sabır sayısı")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Çalıştırma cihazı")
    return parser.parse_args()


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "cuda")
    if torch.backends.mps.is_available():
        devices.insert(0, "mps")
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
    on_epoch_end: Callable[[int, int, float, float, bool], None] | None = None,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = resolve_device(device_arg)

    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_data = torch.load(os.path.join(data_dir, "train.pt"), weights_only=True)
    val_data = torch.load(os.path.join(data_dir, "val.pt"), weights_only=True)

    train_loader = DataLoader(RBADataset(train_data["X_num"], train_data["X_cat"]), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(RBADataset(val_data["X_num"], val_data["X_cat"]), batch_size=batch_size, shuffle=False)

    model = LSTMAutoencoder(
        num_dim=len(meta["num_cols"]),
        cat_dims=meta["cat_dims"],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_errors = None
    patience_counter = 0
    stopped_early = False
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_num, batch_cat in train_loader:
            batch_num, batch_cat = batch_num.to(device), batch_cat.to(device)
            optimizer.zero_grad()
            recon = model(batch_num, batch_cat)
            loss = criterion(recon, batch_num)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_num.size(0)

        model.eval()
        val_loss = 0.0
        val_errors = []
        with torch.no_grad():
            for batch_num, batch_cat in val_loader:
                batch_num, batch_cat = batch_num.to(device), batch_cat.to(device)
                recon = model(batch_num, batch_cat)
                loss = criterion(recon, batch_num)
                val_loss += loss.item() * batch_num.size(0)
                err = torch.mean((recon - batch_num) ** 2, dim=[1, 2])
                val_errors.extend(err.cpu().numpy())

        train_loss /= len(train_data["X_num"])
        val_loss /= len(val_data["X_num"])
        history.append({"epoch": epoch, "train_mse": float(train_loss), "val_mse": float(val_loss)})

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_val_errors = np.array(val_errors)
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))
        else:
            patience_counter += 1

        if on_epoch_end is not None:
            on_epoch_end(epoch, epochs, float(train_loss), float(val_loss), is_best)

        if not is_best and patience_counter >= patience:
            stopped_early = True
            break

    np.save(os.path.join(output_dir, "val_errors.npy"), best_val_errors)
    train_config = {
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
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
    }
    with open(os.path.join(output_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(train_config, f, indent=2)

    return train_config


def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Eğitim cihazı: {device}")

    def log_epoch(epoch: int, total: int, train_loss: float, val_loss: float, _is_best: bool) -> None:
        print(f"Epoch {epoch:02d}/{total} | Train MSE: {train_loss:.5f} | Val MSE: {val_loss:.5f}")

    config = train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        device_arg=args.device,
        on_epoch_end=log_epoch,
    )
    if config["stopped_early"]:
        print(f"Early stopping tetiklendi (Epoch {config['epochs_run']}).")
    print(f"En iyi model ve doğrulama hataları kaydedildi -> {args.output_dir}")


if __name__ == "__main__":
    main()

