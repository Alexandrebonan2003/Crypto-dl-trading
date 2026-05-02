"""LSTM classifier for directional prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torchmetrics.classification import MulticlassAccuracy, MulticlassAUROC, MulticlassF1Score

try:
    import lightning as pl  # noqa: N812
except ImportError:
    import pytorch_lightning as pl  # type: ignore[no-redef]  # noqa: N812


class LSTMDirectionClassifier(pl.LightningModule):
    """Two-layer LSTM classifier for multi-class direction prediction.

    Architecture:
        - LSTM(input_size, hidden_size, n_layers, dropout)
        - LayerNorm on final hidden state
        - Linear head → n_classes logits

    Args:
        n_features: Number of input features per time step.
        n_classes: Number of output classes (default 3: down/flat/up).
        hidden_size: LSTM hidden dimension.
        n_layers: Number of stacked LSTM layers.
        dropout: Dropout probability between LSTM layers.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 3,
        hidden_size: int = 128,
        n_layers: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, n_classes)
        self.criterion = nn.CrossEntropyLoss()

        self._accuracy = MulticlassAccuracy(num_classes=n_classes)
        self._auroc = MulticlassAUROC(num_classes=n_classes)
        self._f1 = MulticlassF1Score(num_classes=n_classes, average="macro")

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, n_features).

        Returns:
            Logits tensor of shape (batch, n_classes).
        """
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # (batch, hidden_size)
        out = self.norm(last_hidden)
        return self.head(out)  # (batch, n_classes)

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
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,  # type: ignore[union-attr]
            weight_decay=self.hparams.weight_decay,  # type: ignore[union-attr]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=50, eta_min=1e-6
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
