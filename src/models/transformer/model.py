"""Temporal Transformer encoder for directional prediction.

CAUSAL MASK is mandatory: each position can only attend to earlier positions.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor
from torchmetrics.classification import MulticlassAccuracy, MulticlassAUROC, MulticlassF1Score

try:
    import lightning as pl  # noqa: N812
except ImportError:
    import pytorch_lightning as pl  # type: ignore[no-redef]  # noqa: N812


class _SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.pe[:, : x.size(1)]  # type: ignore[index]
        return self.dropout(x)


class _AttentionPooling(nn.Module):
    """Learnable attention pooling over the time dimension."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attn = nn.Linear(d_model, 1)

    def forward(self, x: Tensor) -> Tensor:
        weights = self.attn(x).softmax(dim=1)  # (B, T, 1)
        return (weights * x).sum(dim=1)  # (B, d_model)


class TemporalTransformer(pl.LightningModule):
    """Causal Transformer encoder for multi-class direction prediction.

    Architecture:
        - Linear input projection (n_features → d_model)
        - Sinusoidal positional encoding
        - N encoder layers with causal self-attention (triu mask)
        - Learnable attention pooling
        - Linear classification head

    The causal mask (upper-triangular) ensures position t can only attend
    to positions 0..t, preventing any lookahead.

    Args:
        n_features: Number of input features per time step.
        n_classes: Number of output classes (default 3).
        d_model: Transformer hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of encoder layers.
        d_ff: Feed-forward hidden dimension.
        dropout: Dropout probability.
        lr: Peak learning rate.
        warmup_steps: Linear warmup steps before cosine decay.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 3,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 256,
        dropout: float = 0.1,
        lr: float = 1e-4,
        warmup_steps: int = 500,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = _SinusoidalPositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pool = _AttentionPooling(d_model)
        self.head = nn.Linear(d_model, n_classes)

        self.criterion = nn.CrossEntropyLoss()
        self._accuracy = MulticlassAccuracy(num_classes=n_classes)
        self._auroc = MulticlassAUROC(num_classes=n_classes)
        self._f1 = MulticlassF1Score(num_classes=n_classes, average="macro")

    def _causal_mask(self, seq_len: int) -> Tensor:
        """Generate upper-triangular causal mask (additive -inf for future positions).

        Args:
            seq_len: Sequence length T.

        Returns:
            Boolean mask tensor of shape (T, T). True means "mask this position".
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=self.device), diagonal=1).bool()
        return mask

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass with causal mask.

        Args:
            x: Input tensor of shape (batch, seq_len, n_features).

        Returns:
            Logits tensor of shape (batch, n_classes).
        """
        x = self.input_proj(x)  # (B, T, d_model)
        x = self.pos_enc(x)
        mask = self._causal_mask(x.size(1))  # (T, T)
        x = self.encoder(x, mask=mask, is_causal=True)  # (B, T, d_model)
        pooled = self.pool(x)  # (B, d_model)
        return self.head(pooled)  # (B, n_classes)

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        preds = logits.softmax(dim=-1)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_acc", self._accuracy(preds, y), on_epoch=True)
        self.log("val_f1", self._f1(preds, y), on_epoch=True)

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)  # type: ignore[union-attr]
        warmup = self.hparams.warmup_steps  # type: ignore[union-attr]

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step) / max(1, warmup)
            return max(
                1e-7,
                0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, 10000 - warmup))),
            )

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
