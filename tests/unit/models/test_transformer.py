"""Tests for Temporal Transformer — including critical causal mask test."""

from __future__ import annotations

import pytest
import torch

from src.config.constants import DEFAULT_SEED
from src.models.transformer.model import TemporalTransformer


@pytest.fixture
def model() -> TemporalTransformer:
    return TemporalTransformer(
        n_features=8, n_classes=3, d_model=32, n_heads=4, n_layers=2, d_ff=64
    )


def test_forward_shape(model: TemporalTransformer) -> None:
    """Input (B, T, F) → output (B, n_classes)."""
    x = torch.randn(4, 16, 8)
    out = model(x)
    assert out.shape == (4, 3)


def test_causal_mask() -> None:
    """CRITICAL: future data injection must not affect outputs at earlier positions.

    Replace tokens at positions > t with random noise → outputs at positions ≤ t
    (specifically, the final output which uses attention pooling) must be unchanged.

    We test this by checking that the encoder hidden states at position 0..t are
    identical whether or not positions t+1..T are noise.
    """
    torch.manual_seed(DEFAULT_SEED)
    model = TemporalTransformer(
        n_features=8, n_classes=3, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0
    )
    model.eval()

    batch, seq_len, n_feat = 2, 10, 8
    x = torch.randn(batch, seq_len, n_feat)

    # Split point: check encoder output at 0..t-1 unchanged when t..T-1 is noise.
    split_t = 5

    x_clean = x.clone()
    x_noisy = x.clone()
    x_noisy[:, split_t:, :] = torch.randn(batch, seq_len - split_t, n_feat)

    with torch.no_grad():
        # Get encoder hidden states directly (before pooling)
        h_clean = model.input_proj(x_clean)
        h_clean = model.pos_enc(h_clean)
        mask = model._causal_mask(seq_len)
        h_clean = model.encoder(h_clean, mask=mask, is_causal=True)

        h_noisy = model.input_proj(x_noisy)
        h_noisy = model.pos_enc(h_noisy)
        h_noisy = model.encoder(h_noisy, mask=mask, is_causal=True)

    # Positions 0..split_t-1 must be identical
    assert torch.allclose(
        h_clean[:, :split_t, :],
        h_noisy[:, :split_t, :],
        atol=1e-5,
    ), "CAUSAL MASK VIOLATION: future tokens affect past positions!"


def test_positional_encoding_distinct(model: TemporalTransformer) -> None:
    """Positional encoding vectors at different positions must be different."""
    pe = model.pos_enc.pe  # (1, max_len, d_model)
    assert pe is not None
    # Compare consecutive positions
    for i in range(5):
        assert not torch.allclose(pe[0, i], pe[0, i + 1], atol=1e-6), (
            f"PE at position {i} and {i+1} are identical"
        )


def test_training_step_runs(model: TemporalTransformer) -> None:
    """training_step executes without error and returns finite loss."""
    model.train()
    x = torch.randn(4, 16, 8)
    y = torch.randint(0, 3, (4,))
    loss = model.training_step((x, y), batch_idx=0)
    assert loss.isfinite()


def test_reproducibility_same_seed() -> None:
    """Two models initialized with same seed produce identical outputs."""
    torch.manual_seed(DEFAULT_SEED)
    m1 = TemporalTransformer(
        n_features=8, n_classes=3, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0
    )
    x = torch.randn(2, 8, 8)

    torch.manual_seed(DEFAULT_SEED)
    m2 = TemporalTransformer(
        n_features=8, n_classes=3, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0
    )

    m1.eval()
    m2.eval()
    with torch.no_grad():
        out1 = m1(x)
        out2 = m2(x)

    assert torch.allclose(out1, out2, atol=1e-5)
