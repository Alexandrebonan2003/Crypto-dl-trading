"""Tests for LSTM direction classifier."""

from __future__ import annotations

import pytest
import torch

from src.config.constants import DEFAULT_SEED
from src.models.lstm.model import LSTMDirectionClassifier


@pytest.fixture
def model() -> LSTMDirectionClassifier:
    return LSTMDirectionClassifier(n_features=10, n_classes=3, hidden_size=32, n_layers=2)


def test_forward_shape(model: LSTMDirectionClassifier) -> None:
    """Input (B, T, F) → output (B, n_classes)."""
    x = torch.randn(4, 64, 10)
    out = model(x)
    assert out.shape == (4, 3)


def test_reproducibility_same_seed() -> None:
    """Two forward passes with same seed produce identical output."""
    torch.manual_seed(DEFAULT_SEED)
    model1 = LSTMDirectionClassifier(n_features=8, n_classes=3, hidden_size=32)
    x = torch.randn(2, 16, 8)

    torch.manual_seed(DEFAULT_SEED)
    model2 = LSTMDirectionClassifier(n_features=8, n_classes=3, hidden_size=32)

    model1.eval()
    model2.eval()
    with torch.no_grad():
        out1 = model1(x)
        out2 = model2(x)

    assert torch.allclose(out1, out2, atol=1e-5)


def test_training_step_runs(model: LSTMDirectionClassifier) -> None:
    """training_step executes without error and returns finite loss."""
    model.train()
    x = torch.randn(4, 16, 10)
    y = torch.randint(0, 3, (4,))
    loss = model.training_step((x, y), batch_idx=0)
    assert loss.isfinite()


def test_output_different_inputs(model: LSTMDirectionClassifier) -> None:
    """Model produces different outputs for different inputs."""
    model.eval()
    with torch.no_grad():
        out1 = model(torch.zeros(2, 16, 10))
        out2 = model(torch.ones(2, 16, 10))
    assert not torch.allclose(out1, out2)
