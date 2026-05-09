"""Monte Carlo validation via bootstrap resampling.

Two complementary bootstrap methods are provided:

block_bootstrap_returns
    Resamples consecutive blocks of daily equity-curve returns.
    Preserves short-range autocorrelation (block_size=5 ≈ 1 week for D1 data).
    This is the *primary* method: directly comparable to the walk-forward Sharpe
    because both operate on the same daily equity series.

bootstrap_trade_sequence
    Resamples individual trade net PnLs with replacement.
    Captures uncertainty from the small number of completed trades.
    Sharpe is annualised using the empirical trade frequency.

Gate criterion (V2-P4): block-bootstrap P5 Sharpe > 0 per asset.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Report dataclass
# ---------------------------------------------------------------------------


@dataclass
class BootstrapReport:
    """Results of one Monte Carlo run (one method × one asset).

    Attributes:
        n_simulations: Number of synthetic paths generated.
        method: ``"block_bootstrap"`` or ``"trade_bootstrap"``.
        sharpe_p5 … sharpe_p95: Sharpe ratio percentiles.
        maxdd_p5 … maxdd_p95: MaxDD percentiles (all ≤ 0;
            P5 = worst/most negative, P95 = mildest/closest to 0).
        prob_sharpe_gt_0: Fraction of paths with Sharpe > 0.
        prob_sharpe_gt_1: Fraction of paths with Sharpe > 1.
        gate_pass: True when ``sharpe_p5 > 0``.
        sharpe_distribution: Full array of per-path Sharpe values.
        maxdd_distribution: Full array of per-path MaxDD values.
    """

    n_simulations: int
    method: str
    # Sharpe quantiles
    sharpe_p5: float
    sharpe_p25: float
    sharpe_p50: float
    sharpe_p75: float
    sharpe_p95: float
    # MaxDD quantiles (all ≤ 0)
    maxdd_p5: float
    maxdd_p25: float
    maxdd_p50: float
    maxdd_p75: float
    maxdd_p95: float
    # Probabilities
    prob_sharpe_gt_0: float
    prob_sharpe_gt_1: float
    # Gate
    gate_pass: bool  # sharpe_p5 > 0
    # Full distributions
    sharpe_distribution: np.ndarray = field(repr=False)
    maxdd_distribution: np.ndarray = field(repr=False)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _annualised_sharpe(equity: np.ndarray) -> float:
    """Annualised Sharpe ratio from a daily equity series (365-day convention)."""
    if len(equity) < 3:
        return 0.0
    rets = np.diff(equity) / np.where(equity[:-1] > 0.0, equity[:-1], 1.0)
    std = float(rets.std())
    if std < 1e-10:
        return 0.0
    return float(rets.mean() / std * np.sqrt(365.0))


def _max_drawdown(equity: np.ndarray) -> float:
    """Maximum drawdown from peak — always ≤ 0."""
    if len(equity) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / np.where(peak > 0.0, peak, 1.0)
    return float(dd.min())


def _build_report(
    method: str,
    n_simulations: int,
    sharpe_dist: np.ndarray,
    maxdd_dist: np.ndarray,
) -> BootstrapReport:
    pct = np.percentile
    p5_sharpe = float(pct(sharpe_dist, 5))
    return BootstrapReport(
        n_simulations=n_simulations,
        method=method,
        sharpe_p5=p5_sharpe,
        sharpe_p25=float(pct(sharpe_dist, 25)),
        sharpe_p50=float(pct(sharpe_dist, 50)),
        sharpe_p75=float(pct(sharpe_dist, 75)),
        sharpe_p95=float(pct(sharpe_dist, 95)),
        maxdd_p5=float(pct(maxdd_dist, 5)),
        maxdd_p25=float(pct(maxdd_dist, 25)),
        maxdd_p50=float(pct(maxdd_dist, 50)),
        maxdd_p75=float(pct(maxdd_dist, 75)),
        maxdd_p95=float(pct(maxdd_dist, 95)),
        prob_sharpe_gt_0=float(np.mean(sharpe_dist > 0.0)),
        prob_sharpe_gt_1=float(np.mean(sharpe_dist > 1.0)),
        gate_pass=p5_sharpe > 0.0,
        sharpe_distribution=sharpe_dist,
        maxdd_distribution=maxdd_dist,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def block_bootstrap_returns(
    equity_curve: np.ndarray,
    block_size: int = 5,
    n_simulations: int = 10_000,
    seed: int = 42,
) -> BootstrapReport:
    """Block bootstrap of daily equity-curve returns (primary method).

    Shuffles the return series in consecutive blocks of ``block_size`` bars to
    preserve short-range autocorrelation.  Each synthetic path has the same
    length as the original series.  Sharpe is annualised identically to the
    walk-forward calculation (daily bars, sqrt(365) convention).

    Args:
        equity_curve: 1-D array of daily equity values (length N).
        block_size: Number of consecutive return bars per block (D1 default: 5,
            corresponding to approximately one calendar week).
        n_simulations: Number of synthetic equity paths to generate.
        seed: Integer seed for the numpy default_rng generator.

    Returns:
        :class:`BootstrapReport` with Sharpe and MaxDD distributions.
    """
    rng = np.random.default_rng(seed)
    n = len(equity_curve)

    if n < block_size + 2:
        zeros = np.zeros(n_simulations)
        return _build_report("block_bootstrap", n_simulations, zeros, zeros)

    rets = np.diff(equity_curve) / np.where(
        equity_curve[:-1] > 0.0, equity_curve[:-1], 1.0
    )
    n_rets = len(rets)
    n_blocks_needed = int(np.ceil(n_rets / block_size))
    # Valid block start positions: [0, n_rets - block_size]
    n_blocks_avail = n_rets - block_size + 1
    initial_val = float(equity_curve[0])

    sharpe_dist = np.empty(n_simulations)
    maxdd_dist = np.empty(n_simulations)

    for i in range(n_simulations):
        starts = rng.integers(0, n_blocks_avail, size=n_blocks_needed)
        sim_rets = np.concatenate(
            [rets[s: s + block_size] for s in starts]
        )[:n_rets]

        sim_eq = np.empty(n_rets + 1)
        sim_eq[0] = initial_val
        sim_eq[1:] = initial_val * np.cumprod(1.0 + sim_rets)

        sharpe_dist[i] = _annualised_sharpe(sim_eq)
        maxdd_dist[i] = _max_drawdown(sim_eq)

    return _build_report("block_bootstrap", n_simulations, sharpe_dist, maxdd_dist)


def bootstrap_trade_sequence(
    net_pnls: np.ndarray | Sequence[float],
    initial_cash: float,
    total_days: float,
    n_simulations: int = 10_000,
    seed: int = 42,
) -> BootstrapReport:
    """Bootstrap of individual trade net PnL sequence (supplementary method).

    Resamples completed trade PnLs with replacement and rebuilds a per-trade
    equity curve.  Sharpe is annualised using the observed trade frequency so
    that results are broadly comparable across strategies with different activity.

    Note: this method is most informative when ``len(net_pnls)`` is large
    (≥ 30).  With very few trades the distribution will be wide, reflecting
    the genuine statistical uncertainty of a low-frequency strategy.

    Args:
        net_pnls: 1-D sequence of completed-trade net PnLs.
        initial_cash: Starting portfolio value (for return normalisation).
        total_days: Calendar length of the backtest period in days
            (used to compute annualised trade frequency).
        n_simulations: Number of synthetic paths.
        seed: Integer seed for reproducibility.

    Returns:
        :class:`BootstrapReport` with Sharpe and MaxDD distributions.
    """
    pnls = np.asarray(net_pnls, dtype=float)
    n_trades = len(pnls)

    if n_trades == 0:
        zeros = np.zeros(n_simulations)
        return _build_report("trade_bootstrap", n_simulations, zeros, zeros)

    # Annualise: sqrt(trades_per_year)
    trades_per_year = n_trades * 365.0 / max(total_days, 1.0)
    ann_factor = np.sqrt(trades_per_year)

    rng = np.random.default_rng(seed)
    sharpe_dist = np.empty(n_simulations)
    maxdd_dist = np.empty(n_simulations)

    for i in range(n_simulations):
        idx = rng.integers(0, n_trades, size=n_trades)
        sampled = pnls[idx]

        eq = np.empty(n_trades + 1)
        eq[0] = initial_cash
        eq[1:] = initial_cash + np.cumsum(sampled)
        # Clamp to avoid division by zero in degenerate paths
        eq = np.clip(eq, 1.0, None)

        rets = np.diff(eq) / eq[:-1]
        std = float(rets.std())
        sharpe_dist[i] = (
            float(rets.mean() / std) * ann_factor if std > 1e-10 else 0.0
        )
        maxdd_dist[i] = _max_drawdown(eq)

    return _build_report("trade_bootstrap", n_simulations, sharpe_dist, maxdd_dist)
