import argparse
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from model import LSTMAutoencoder, RBADataset


def parse_args():
    parser = argparse.ArgumentParser(description="Test seti anomali değerlendirmesi ve görselleştirme")
    parser.add_argument("--data-dir", type=str, default="artifacts/processed", help="İşlenmiş tensör klasörü")
    parser.add_argument("--model-dir", type=str, default="artifacts/model", help="Eğitilmiş model klasörü")
    parser.add_argument("--batch-size", type=int, default=32, help="Değerlendirme batch boyutu")
    parser.add_argument("--sigma", type=float, default=3.0, help="Eşik için standart sapma katsayısı (mean + sigma * std)")
    parser.add_argument("--plot-path", type=str, default="artifacts/anomaly_scores.png", help="Grafiğin kaydedileceği yol")
    parser.add_argument("--no-show", action="store_true", help="Grafik penceresini açmadan sadece diske kaydet")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(os.path.join(args.data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(args.model_dir, "model_config.json"), "r", encoding="utf-8") as f:
        mcfg = json.load(f)

    test_data = torch.load(os.path.join(args.data_dir, "test.pt"), weights_only=True)
    val_errors = np.load(os.path.join(args.model_dir, "val_errors.npy"))

    model = LSTMAutoencoder(
        num_dim=len(meta["num_cols"]),
        cat_dims=meta["cat_dims"],
        hidden_dim=mcfg["hidden_dim"],
        num_layers=mcfg["num_layers"],
        dropout=mcfg["dropout"],
    )
    model.load_state_dict(torch.load(os.path.join(args.model_dir, "best_model.pt"), map_location="cpu", weights_only=True))
    model.eval()

    test_loader = DataLoader(RBADataset(test_data["X_num"], test_data["X_cat"]), batch_size=args.batch_size, shuffle=False)

    test_errors = []
    with torch.no_grad():
        for batch_num, batch_cat in test_loader:
            recon = model(batch_num, batch_cat)
            err = torch.mean((recon - batch_num) ** 2, dim=[1, 2])
            test_errors.extend(err.numpy())

    test_errors = np.array(test_errors)
    y_test = test_data["y"].numpy()

    threshold = float(np.mean(val_errors) + args.sigma * np.std(val_errors))
    preds = (test_errors > threshold).astype(int)
    far = np.sum((preds == 1) & (y_test == 0)) / max(1, np.sum(y_test == 0))

    print(f"Belirlenen Anomali Eşiği (Mean + {args.sigma}*Std): {threshold:.4f}")
    print(f"Yanlış Alarm Oranı (FAR): %{far * 100:.2f}")

    ato_indices = np.where(y_test == 1)[0]
    if len(ato_indices) > 0:
        ato_idx = ato_indices[0]
        ato_score = test_errors[ato_idx]
        rank = int(np.sum(test_errors > ato_score) + 1)
        print("\n--- ATO TESPİT SONUÇLARI ---")
        print(f"ATO Penceresi İndeksi   : {ato_idx}")
        print(f"ATO Penceresi Skoru     : {ato_score:.4f}")
        print(f"ATO Sıralaması (Rank)   : {rank} / {len(test_errors)}")
        print(f"Eşiği Geçti mi?         : {'Evet' if ato_score > threshold else 'Hayır'}")

        if len(np.unique(y_test)) > 1:
            print(f"ROC-AUC                 : {roc_auc_score(y_test, test_errors):.4f}")
            print(f"PR-AUC                  : {average_precision_score(y_test, test_errors):.4f}")
    else:
        print("Test setinde ATO etiketi bulunamadı.")

    os.makedirs(os.path.dirname(args.plot_path) or ".", exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(test_errors, label="Reconstruction Error", color="blue", alpha=0.7)
    plt.axhline(threshold, color="red", linestyle="--", label=f"Anomaly Threshold ({args.sigma}σ)")
    if len(ato_indices) > 0:
        plt.scatter(ato_indices[0], test_errors[ato_indices[0]], color="red", s=100, label="ATO Event", zorder=5)
    plt.title("Test Seti Anomali Skorları")
    plt.xlabel("Zaman Adımı (Pencere İndeksi)")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)
    plt.savefig(args.plot_path, dpi=150, bbox_inches="tight")
    print(f"\nGrafik kaydedildi -> {args.plot_path}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()

