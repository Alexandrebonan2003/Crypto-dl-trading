"""Tests for EnsembleClassifier."""

from __future__ import annotations

import pytest
import torch

from src.config.constants import DEFAULT_SEED
from src.models.ensemble import EnsembleClassifier
from src.models.lstm.model import LSTMDirectionClassifier


def _make_lstm(seed: int = DEFAULT_SEED) -> LSTMDirectionClassifier:
    torch.manual_seed(seed)
    m = LSTMDirectionClassifier(n_features=8, n_classes=3, hidden_size=32, n_layers=1, dropout=0.0)
    m.eval()
    return m


def test_mean_aggregation_correct() -> None:
    """Mean ensemble output equals manual average of softmax probas."""
    torch.manual_seed(DEFAULT_SEED)
    m1 = _make_lstm(42)
    m2 = _make_lstm(1337)
    ensemble = EnsembleClassifier([m1, m2], aggregation="mean")

    x = torch.randn(4, 16, 8)
    with torch.no_grad():
        p1 = torch.softmax(m1(x), dim=-1)
        p2 = torch.softmax(m2(x), dim=-1)
        expected = (p1 + p2) / 2.0

    result = ensemble.predict_proba(x)
    assert torch.allclose(result, expected, atol=1e-6)


def test_median_aggregation_correct() -> None:
    """Median ensemble over three members."""
    m1, m2, m3 = _make_lstm(42), _make_lstm(1337), _make_lstm(7)
    ensemble = EnsembleClassifier([m1, m2, m3], aggregation="median")

    x = torch.randn(2, 8, 8)
    with torch.no_grad():
        probs = torch.stack([
            torch.softmax(m(x), dim=-1) for m in [m1, m2, m3]
        ])
        expected = probs.median(dim=0).values

    result = ensemble.predict_proba(x)
    assert torch.allclose(result, expected, atol=1e-6)


def test_vote_aggregation_sums_to_one() -> None:
    """Vote aggregation probabilities sum to 1 per sample."""
    m1, m2, m3 = _make_lstm(42), _make_lstm(1337), _make_lstm(7)
    ensemble = EnsembleClassifier([m1, m2, m3], aggregation="vote", n_classes=3)

    x = torch.randn(4, 16, 8)
    result = ensemble.predict_proba(x)
    sums = result.sum(dim=-1)
    assert torch.allclose(sums, torch.ones(4), atol=1e-6)


def test_members_diverge() -> None:
    """Different seeds produce different outputs (ensemble is not degenerate)."""
    torch.manual_seed(DEFAULT_SEED)
    m1 = _make_lstm(42)
    m2 = _make_lstm(1337)
    m3 = _make_lstm(7)

    x = torch.randn(2, 8, 8)
    with torch.no_grad():
        out1 = m1(x)
        out2 = m2(x)
        out3 = m3(x)

    assert not torch.allclose(out1, out2, atol=1e-4), "Seeds 42 and 1337 produced identical output"
    assert not torch.allclose(out1, out3, atol=1e-4), "Seeds 42 and 7 produced identical output"


def test_predict_returns_class_indices() -> None:
    """predict() returns shape (B,) with values in [0, n_classes)."""
    m1, m2 = _make_lstm(42), _make_lstm(1337)
    ensemble = EnsembleClassifier([m1, m2])

    x = torch.randn(6, 16, 8)
    preds = ensemble.predict(x)

    assert preds.shape == (6,)
    assert preds.min().item() >= 0
    assert preds.max().item() < 3


def test_empty_models_raises() -> None:
    """EnsembleClassifier with empty models list raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        EnsembleClassifier(models=[])


def test_save_and_load_config(tmp_path) -> None:
    """save() writes config; load_config() reads it back correctly."""
    m1, m2, m3 = _make_lstm(42), _make_lstm(1337), _make_lstm(7)
    ensemble = EnsembleClassifier([m1, m2, m3], aggregation="median", n_classes=3)
    ensemble.save(tmp_path / "ensemble")

    config = EnsembleClassifier.load_config(tmp_path / "ensemble")
    assert config["aggregation"] == "median"
    assert config["n_classes"] == 3
    assert config["n_members"] == 3
