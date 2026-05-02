"""Simple multi-seed ensemble classifier for direction prediction."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor


class EnsembleClassifier:
    """Soft-voting ensemble over multiple model instances.

    Aggregates softmax probability outputs across member models via
    mean, median, or majority vote. All members must share the same
    output dimension (n_classes).

    Args:
        models: List of callable models that accept a Tensor (B, T, F)
            and return logits (B, n_classes). Typically LightningModule
            instances in eval mode.
        aggregation: How to combine member outputs — ``"mean"`` (default),
            ``"median"``, or ``"vote"`` (hard majority vote from argmax).
        n_classes: Number of output classes (default 3).
    """

    def __init__(
        self,
        models: list[Callable[[Tensor], Tensor]],
        aggregation: Literal["mean", "median", "vote"] = "mean",
        n_classes: int = 3,
    ) -> None:
        if not models:
            raise ValueError("models list must not be empty")
        self._models = models
        self._aggregation = aggregation
        self._n_classes = n_classes

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, x: Tensor) -> Tensor:
        """Aggregate softmax probabilities across all member models.

        Args:
            x: Input tensor of shape (B, T, F).

        Returns:
            Aggregated probability tensor of shape (B, n_classes).
        """
        proba_list: list[Tensor] = []
        for model in self._models:
            with torch.no_grad():
                logits = model(x)
            proba_list.append(torch.softmax(logits, dim=-1))

        stacked = torch.stack(proba_list, dim=0)  # (M, B, C)

        if self._aggregation == "mean":
            return stacked.mean(dim=0)
        elif self._aggregation == "median":
            return stacked.median(dim=0).values
        elif self._aggregation == "vote":
            votes = stacked.argmax(dim=-1)  # (M, B)
            result = torch.zeros(x.size(0), self._n_classes, dtype=torch.float32)
            for b in range(x.size(0)):
                for cls in range(self._n_classes):
                    result[b, cls] = (votes[:, b] == cls).float().mean()
            return result
        else:
            raise ValueError(f"Unknown aggregation: {self._aggregation!r}")

    def predict(self, x: Tensor) -> Tensor:
        """Return predicted class indices (argmax of aggregated probas).

        Args:
            x: Input tensor of shape (B, T, F).

        Returns:
            Class indices tensor of shape (B,).
        """
        return self.predict_proba(x).argmax(dim=-1)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Save ensemble state (member state dicts + config) to disk.

        Args:
            path: Directory path. Member weights saved as ``member_{i}.pt``;
                config saved as ``ensemble_config.json``.
        """
        path.mkdir(parents=True, exist_ok=True)
        for i, model in enumerate(self._models):
            if hasattr(model, "state_dict"):
                torch.save(model.state_dict(), path / f"member_{i}.pt")
        config = {
            "aggregation": self._aggregation,
            "n_classes": self._n_classes,
            "n_members": len(self._models),
        }
        with open(path / "ensemble_config.json", "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load_config(cls, path: Path) -> dict:
        """Load ensemble config from disk (without model weights).

        Args:
            path: Directory path written by :meth:`save`.

        Returns:
            Config dict with ``aggregation``, ``n_classes``, ``n_members``.
        """
        with open(path / "ensemble_config.json") as f:
            return json.load(f)
