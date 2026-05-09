"""Unit tests for Monte Carlo bootstrap validation."""
from __future__ import annotations

import numpy as np
import pytest

from src.validation.monte_carlo import (
    BootstrapReport,
    block_bootstrap_returns,
    bootstrap_trade_sequence,
)


def _make_noisy_trending_equity(
    n: int = 500, drift: float = 0.002, vol: float = 0.01, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rets = drift + vol * rng.standard_normal(n - 1)
    eq = np.empty(n)
    eq[0] = 10_000.0
    eq[1:] = 10_000.0 * np.cumprod(1.0 + rets)
    return eq


def _make_noisy_declining_equity(
    n: int = 500, drift: float = -0.002, vol: float = 0.01, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rets = drift + vol * rng.standard_normal(n - 1)
    eq = np.empty(n)
    eq[0] = 10_000.0
    eq[1:] = 10_000.0 * np.cumprod(1.0 + rets)
    eq = np.clip(eq, 1.0, None)
    return eq


class TestBlockBootstrapReturns:
    def test_output_is_bootstrap_report(self) -> None:
        eq = _make_noisy_trending_equity()
        report = block_bootstrap_returns(eq, n_simulations=100, seed=42)
        assert isinstance(report, BootstrapReport)
        assert report.method == "block_bootstrap"

    def test_n_simulations_matches(self) -> None:
        eq = _make_noisy_trending_equity()
        n = 500
        report = block_bootstrap_returns(eq, n_simulations=n, seed=42)
        assert report.n_simulations == n
        assert len(report.sharpe_distribution) == n
        assert len(report.maxdd_distribution) == n

    def test_quantile_monotonicity(self) -> None:
        eq = _make_noisy_trending_equity()
        r = block_bootstrap_returns(eq, n_simulations=1000, seed=42)
        assert r.sharpe_p5 <= r.sharpe_p25 <= r.sharpe_p50
        assert r.sharpe_p50 <= r.sharpe_p75 <= r.sharpe_p95
        assert r.maxdd_p5 <= r.maxdd_p25 <= r.maxdd_p50
        assert r.maxdd_p50 <= r.maxdd_p75 <= r.maxdd_p95

    def test_positive_trend_gate_passes(self) -> None:
        eq = _make_noisy_trending_equity(n=500, drift=0.003, vol=0.01)
        r = block_bootstrap_returns(eq, n_simulations=2000, seed=42)
        assert r.gate_pass is True
        assert r.sharpe_p5 > 0.0

    def test_declining_trend_gate_fails(self) -> None:
        eq = _make_noisy_declining_equity(n=500, drift=-0.003, vol=0.01)
        r = block_bootstrap_returns(eq, n_simulations=2000, seed=42)
        assert r.gate_pass is False

    def test_reproducibility(self) -> None:
        eq = _make_noisy_trending_equity()
        r1 = block_bootstrap_returns(eq, n_simulations=500, seed=7)
        r2 = block_bootstrap_returns(eq, n_simulations=500, seed=7)
        np.testing.assert_array_equal(r1.sharpe_distribution, r2.sharpe_distribution)
        np.testing.assert_array_equal(r1.maxdd_distribution, r2.maxdd_distribution)

    def test_different_seeds_differ(self) -> None:
        eq = _make_noisy_trending_equity()
        r1 = block_bootstrap_returns(eq, n_simulations=500, seed=1)
        r2 = block_bootstrap_returns(eq, n_simulations=500, seed=2)
        assert not np.array_equal(r1.sharpe_distribution, r2.sharpe_distribution)

    def test_maxdd_always_non_positive(self) -> None:
        eq = _make_noisy_trending_equity()
        r = block_bootstrap_returns(eq, n_simulations=500, seed=42)
        assert float(r.maxdd_distribution.max()) <= 0.0

    def test_short_equity_returns_zeros(self) -> None:
        eq = np.array([10_000.0, 10_100.0])  # shorter than block_size + 2
        r = block_bootstrap_returns(eq, block_size=5, n_simulations=100, seed=42)
        assert r.sharpe_p50 == 0.0
        assert r.gate_pass is False

    def test_prob_sharpe_bounds(self) -> None:
        eq = _make_noisy_trending_equity(n=300, drift=0.002)
        r = block_bootstrap_returns(eq, n_simulations=1000, seed=42)
        assert 0.0 <= r.prob_sharpe_gt_0 <= 1.0
        assert 0.0 <= r.prob_sharpe_gt_1 <= 1.0

    def test_prob_sharpe_consistent_with_distribution(self) -> None:
        eq = _make_noisy_trending_equity()
        r = block_bootstrap_returns(eq, n_simulations=1000, seed=42)
        expected_gt0 = float(np.mean(r.sharpe_distribution > 0.0))
        assert abs(r.prob_sharpe_gt_0 - expected_gt0) < 1e-9


class TestBootstrapTradeSequence:
    def test_output_is_bootstrap_report(self) -> None:
        pnls = np.array([50.0, 80.0, -30.0, 60.0, 40.0] * 10)
        r = bootstrap_trade_sequence(
            pnls, initial_cash=10_000.0, total_days=365.0, n_simulations=100
        )
        assert isinstance(r, BootstrapReport)
        assert r.method == "trade_bootstrap"

    def test_n_simulations_matches(self) -> None:
        pnls = np.array([100.0, -50.0, 80.0] * 5)
        n = 300
        r = bootstrap_trade_sequence(
            pnls, initial_cash=10_000.0, total_days=365.0, n_simulations=n
        )
        assert r.n_simulations == n
        assert len(r.sharpe_distribution) == n

    def test_all_positive_pnls_gate_passes(self) -> None:
        pnls = np.full(30, 100.0)
        r = bootstrap_trade_sequence(
            pnls, initial_cash=10_000.0, total_days=365.0, n_simulations=2000, seed=42
        )
        assert r.prob_sharpe_gt_0 == pytest.approx(1.0, abs=0.01)
        assert r.gate_pass is True

    def test_empty_pnls_returns_zeros(self) -> None:
        r = bootstrap_trade_sequence(
            [], initial_cash=10_000.0, total_days=365.0, n_simulations=100
        )
        assert r.sharpe_p50 == 0.0
        assert r.gate_pass is False

    def test_maxdd_always_non_positive(self) -> None:
        pnls = np.array([50.0, -30.0, 80.0, -20.0, 60.0] * 8)
        r = bootstrap_trade_sequence(
            pnls, initial_cash=10_000.0, total_days=365.0, n_simulations=500, seed=42
        )
        assert float(r.maxdd_distribution.max()) <= 0.0

    def test_quantile_monotonicity(self) -> None:
        pnls = np.array([50.0, -30.0, 100.0] * 15)
        r = bootstrap_trade_sequence(
            pnls, initial_cash=10_000.0, total_days=365.0, n_simulations=1000, seed=42
        )
        assert r.sharpe_p5 <= r.sharpe_p25 <= r.sharpe_p50
        assert r.sharpe_p50 <= r.sharpe_p75 <= r.sharpe_p95

    def test_reproducibility(self) -> None:
        pnls = np.array([40.0, -20.0, 70.0] * 10)
        r1 = bootstrap_trade_sequence(
            pnls, initial_cash=10_000.0, total_days=365.0, n_simulations=300, seed=99
        )
        r2 = bootstrap_trade_sequence(
            pnls, initial_cash=10_000.0, total_days=365.0, n_simulations=300, seed=99
        )
        np.testing.assert_array_equal(r1.sharpe_distribution, r2.sharpe_distribution)

    def test_sequence_accepts_list_input(self) -> None:
        pnls = [50.0, -30.0, 80.0] * 5
        r = bootstrap_trade_sequence(
            pnls, initial_cash=10_000.0, total_days=365.0, n_simulations=100
        )
        assert isinstance(r, BootstrapReport)
