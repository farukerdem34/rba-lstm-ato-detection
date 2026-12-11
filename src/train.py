import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    print(f"Eğitim cihazı: {device}")

    with open(os.path.join(args.data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_data = torch.load(os.path.join(args.data_dir, "train.pt"), weights_only=True)
    val_data = torch.load(os.path.join(args.data_dir, "val.pt"), weights_only=True)

    train_loader = DataLoader(RBADataset(train_data["X_num"], train_data["X_cat"]), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(RBADataset(val_data["X_num"], val_data["X_cat"]), batch_size=args.batch_size, shuffle=False)

    model = LSTMAutoencoder(
        num_dim=len(meta["num_cols"]),
        cat_dims=meta["cat_dims"],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_val_errors = None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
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
        print(f"Epoch {epoch:02d}/{args.epochs} | Train MSE: {train_loss:.5f} | Val MSE: {val_loss:.5f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_errors = np.array(val_errors)
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping tetiklendi (Epoch {epoch}).")
                break

    np.save(os.path.join(args.output_dir, "val_errors.npy"), best_val_errors)
    train_config = {
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "best_val_loss": best_val_loss,
    }
    with open(os.path.join(args.output_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(train_config, f, indent=2)

    print(f"En iyi model ve doğrulama hataları kaydedildi -> {args.output_dir}")


if __name__ == "__main__":
    main()

