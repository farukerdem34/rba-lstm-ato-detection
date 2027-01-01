"""PyTorch dataset and LSTM-Autoencoder model definitions."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import Dataset


class RBADataset(Dataset):
    def __init__(self, X_num: torch.Tensor, X_cat: torch.Tensor):
        self.X_num = X_num
        self.X_cat = X_cat

    def __len__(self) -> int:
        return len(self.X_num)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X_num[idx], self.X_cat[idx]


class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        num_dim: int,
        cat_dims: list[int],
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = "lstm",
        *,
        use_cat_heads: bool = False,
        transfer_encoder_state: bool = False,
    ):
        super().__init__()
        rnn_key = rnn_type.lower()
        if rnn_key not in ("lstm", "gru"):
            raise ValueError(f"Desteklenmeyen rnn_type: {rnn_type!r}. 'lstm' veya 'gru' olmalıdır.")
        self.rnn_type = rnn_key
        self.use_cat_heads = bool(use_cat_heads)
        self.transfer_encoder_state = bool(transfer_encoder_state)
        self.cat_dims = list(cat_dims)

        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=sz, embedding_dim=min(16, (sz + 1) // 2))
            for sz in cat_dims
        ])
        emb_total_dim = sum(e.embedding_dim for e in self.embeddings)
        self.input_dim = num_dim + emb_total_dim

        rnn_dropout = dropout if num_layers > 1 else 0.0
        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        self.encoder = rnn_cls(
            self.input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
        )
        self.decoder = rnn_cls(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
        )
        self.reconstruct_num = nn.Linear(hidden_dim, num_dim)
        if self.use_cat_heads:
            self.cat_heads = nn.ModuleList([
                nn.Linear(hidden_dim, sz) for sz in cat_dims
            ])

    def _encode_decode(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if len(self.embeddings) > 0:
            emb_out = [emb(x_cat[:, :, i]) for i, emb in enumerate(self.embeddings)]
            x_emb = torch.cat(emb_out, dim=-1)
            x = torch.cat([x_num, x_emb], dim=-1)
        else:
            x = x_num

        if self.rnn_type == "lstm":
            _, (hn, cn) = self.encoder(x)
            latent = hn[-1].unsqueeze(1).repeat(1, x.size(1), 1)
            dec_out, _ = self.decoder(latent, (hn, cn)) if self.transfer_encoder_state else self.decoder(latent)
        else:
            _, hn = self.encoder(x)
            latent = hn[-1].unsqueeze(1).repeat(1, x.size(1), 1)
            dec_out, _ = self.decoder(latent, hn) if self.transfer_encoder_state else self.decoder(latent)
        return dec_out

    def forward_with_cat(
        self,
        x_num: torch.Tensor,
        x_cat: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return (reconstructed_num, cat_logits_list); cat_logits_list is empty when use_cat_heads=False."""
        dec_out = self._encode_decode(x_num, x_cat)
        recon_num = self.reconstruct_num(dec_out)
        if self.use_cat_heads:
            return recon_num, [head(dec_out) for head in self.cat_heads]
        return recon_num, []

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        dec_out = self._encode_decode(x_num, x_cat)
        return self.reconstruct_num(dec_out)
