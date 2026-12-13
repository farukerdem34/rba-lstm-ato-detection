"""CLI command for training the LSTM-Autoencoder on normal login windows."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.train import resolve_device, train_model


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=str, default="artifacts/processed", help="Directory containing processed tensors")
    parser.add_argument("--output-dir", type=str, default="artifacts/model", help="Output directory for model artifacts")
    parser.add_argument("--hidden-dim", type=int, default=32, help="RNN hidden layer dimension")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of stacked RNN layers")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Compute device")
    parser.add_argument("--rnn-type", type=str, default="lstm", choices=["lstm", "gru"], help="RNN backbone type (lstm or gru)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clipping limit (0 to disable)")
    parser.add_argument("--noise-std", type=float, default=0.0, help="Gaussian noise std for denoising training (0 to disable)")
    parser.add_argument("--no-lr-scheduler", action="store_true", help="Disable ReduceLROnPlateau learning rate scheduler")
    parser.add_argument("--note", type=str, default=None, help="Optional release note stored in model registry")


def run(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    print(f"Training device: {device}")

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
        rnn_type=args.rnn_type,
        grad_clip=args.grad_clip,
        noise_std=args.noise_std,
        use_lr_scheduler=not args.no_lr_scheduler,
        on_epoch_end=log_epoch,
        version_note=args.note,
    )
    if config["stopped_early"]:
        print(f"Early stopping triggered (Epoch {config['epochs_run']}).")
    print(
        f"Saved version {config['version_id']} (val MSE={config['best_val_loss']:.5f}) -> {args.output_dir}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the LSTM-Autoencoder on normal login windows")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
