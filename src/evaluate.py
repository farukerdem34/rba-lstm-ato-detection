import argparse
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

try:
    from src.model import LSTMAutoencoder, RBADataset
except ImportError:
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


def compute_test_errors(
    data_dir: str = "artifacts/processed",
    model_dir: str = "artifacts/model",
    batch_size: int = 32,
) -> dict:
    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
        mcfg = json.load(f)

    test_data = torch.load(os.path.join(data_dir, "test.pt"), weights_only=True)
    val_errors = np.load(os.path.join(model_dir, "val_errors.npy"))

    model = LSTMAutoencoder(
        num_dim=len(meta["num_cols"]),
        cat_dims=meta["cat_dims"],
        hidden_dim=mcfg["hidden_dim"],
        num_layers=mcfg["num_layers"],
        dropout=mcfg["dropout"],
    )
    model.load_state_dict(
        torch.load(os.path.join(model_dir, "best_model.pt"), map_location="cpu", weights_only=True)
    )
    model.eval()

    test_loader = DataLoader(RBADataset(test_data["X_num"], test_data["X_cat"]), batch_size=batch_size, shuffle=False)

    test_errors = []
    with torch.no_grad():
        for batch_num, batch_cat in test_loader:
            recon = model(batch_num, batch_cat)
            err = torch.mean((recon - batch_num) ** 2, dim=[1, 2])
            test_errors.extend(err.numpy())

    return {
        "test_errors": np.array(test_errors, dtype=np.float64),
        "val_errors": np.array(val_errors, dtype=np.float64),
        "y_test": test_data["y"].numpy().astype(int),
        "meta": meta,
        "model_config": mcfg,
    }


def evaluate_predictions(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    sigma: float = 3.0,
) -> dict:
    val_mean = float(np.mean(val_errors))
    val_std = float(np.std(val_errors))
    threshold = float(val_mean + sigma * val_std)
    preds = (test_errors > threshold).astype(int)

    normal_count = int(np.sum(y_test == 0))
    false_alarms = int(np.sum((preds == 1) & (y_test == 0)))
    far = false_alarms / max(1, normal_count)

    ato_indices = np.where(y_test == 1)[0]
    has_ato = len(ato_indices) > 0
    ato_idx = int(ato_indices[0]) if has_ato else None
    ato_score = float(test_errors[ato_idx]) if ato_idx is not None else None
    rank = int(np.sum(test_errors > ato_score) + 1) if ato_score is not None else None
    detected = bool(ato_score > threshold) if ato_score is not None else False

    has_both_classes = len(np.unique(y_test)) > 1
    roc_auc = float(roc_auc_score(y_test, test_errors)) if has_both_classes else None
    pr_auc = float(average_precision_score(y_test, test_errors)) if has_both_classes else None

    return {
        "sigma": sigma,
        "val_mean": val_mean,
        "val_std": val_std,
        "threshold": threshold,
        "preds": preds,
        "normal_count": normal_count,
        "false_alarms": false_alarms,
        "far": float(far),
        "flagged_count": int(np.sum(preds == 1)),
        "total_windows": int(len(test_errors)),
        "ato_indices": ato_indices.tolist(),
        "ato_idx": ato_idx,
        "ato_score": ato_score,
        "rank": rank,
        "detected": detected,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def main():
    args = parse_args()

    eval_bundle = compute_test_errors(args.data_dir, args.model_dir, batch_size=args.batch_size)
    test_errors = eval_bundle["test_errors"]
    val_errors = eval_bundle["val_errors"]
    y_test = eval_bundle["y_test"]

    metrics = evaluate_predictions(test_errors, val_errors, y_test, sigma=args.sigma)
    threshold = metrics["threshold"]

    print(f"Belirlenen Anomali Eşiği (Mean + {args.sigma}*Std): {threshold:.4f}")
    print(f"Yanlış Alarm Oranı (FAR): %{metrics['far'] * 100:.2f}")

    if metrics["ato_idx"] is not None:
        print("\n--- ATO TESPİT SONUÇLARI ---")
        print(f"ATO Penceresi İndeksi   : {metrics['ato_idx']}")
        print(f"ATO Penceresi Skoru     : {metrics['ato_score']:.4f}")
        print(f"ATO Sıralaması (Rank)   : {metrics['rank']} / {metrics['total_windows']}")
        print(f"Eşiği Geçti mi?         : {'Evet' if metrics['detected'] else 'Hayır'}")

        if metrics["roc_auc"] is not None:
            print(f"ROC-AUC                 : {metrics['roc_auc']:.4f}")
            print(f"PR-AUC                  : {metrics['pr_auc']:.4f}")
    else:
        print("Test setinde ATO etiketi bulunamadı.")

    os.makedirs(os.path.dirname(args.plot_path) or ".", exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(test_errors, label="Reconstruction Error", color="blue", alpha=0.7)
    plt.axhline(threshold, color="red", linestyle="--", label=f"Anomaly Threshold ({args.sigma}σ)")
    if metrics["ato_idx"] is not None:
        plt.scatter(metrics["ato_idx"], metrics["ato_score"], color="red", s=100, label="ATO Event", zorder=5)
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

