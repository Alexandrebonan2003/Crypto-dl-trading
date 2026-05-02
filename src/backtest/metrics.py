"""Performance metrics for backtest results."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

from src.backtest.engine import BacktestResult


@dataclass
class PerformanceReport:
    """Summary of backtest performance metrics.

    All returns and ratios are based on net-of-cost equity.
    """

    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_start: datetime | None
    max_drawdown_end: datetime | None
    calmar_ratio: float
    profit_factor: float
    win_rate: float
    n_trades: int


def total_return(ec: pl.DataFrame) -> float:
    """Compute total return from an equity curve.

    Args:
        ec: DataFrame with 'equity' column, sorted by time.

    Returns:
        Total return as a decimal (e.g. 0.15 = 15%).
    """
    equities = ec["equity"].to_numpy()
    if len(equities) < 2:
        return 0.0
    return float(equities[-1] / equities[0] - 1.0)


def cagr(ec: pl.DataFrame, freq_per_year: int = 8760) -> float:
    """Compute Compound Annual Growth Rate.

    Args:
        ec: DataFrame with 'equity' column.
        freq_per_year: Number of bars per year (8760 for hourly).

    Returns:
        CAGR as a decimal.
    """
    equities = ec["equity"].to_numpy()
    n = len(equities)
    if n < 2:
        return 0.0
    years = n / freq_per_year
    ratio = equities[-1] / equities[0]
    if ratio <= 0 or years <= 0:
        return 0.0
    return float(ratio ** (1.0 / years) - 1.0)


def sharpe_ratio(ec: pl.DataFrame, freq_per_year: int = 8760, rf: float = 0.0) -> float:
    """Compute annualised Sharpe ratio.

    Args:
        ec: DataFrame with 'equity' column.
        freq_per_year: Bars per year for annualisation.
        rf: Risk-free rate per bar (default 0).

    Returns:
        Sharpe ratio. Returns 0 if std dev is zero.
    """
    equities = ec["equity"].to_numpy()
    if len(equities) < 2:
        return 0.0
    rets = np.diff(equities) / equities[:-1] - rf
    std = rets.std()
    if std == 0.0:
        return 0.0
    return float(rets.mean() / std * np.sqrt(freq_per_year))


def sortino_ratio(ec: pl.DataFrame, freq_per_year: int = 8760) -> float:
    """Compute annualised Sortino ratio (penalises downside only).

    Args:
        ec: DataFrame with 'equity' column.
        freq_per_year: Bars per year for annualisation.

    Returns:
        Sortino ratio. Returns 0 if downside std is zero.
    """
    equities = ec["equity"].to_numpy()
    if len(equities) < 2:
        return 0.0
    rets = np.diff(equities) / equities[:-1]
    downside = rets[rets < 0]
    if len(downside) == 0:
        return float("inf")
    downside_std = np.sqrt(np.mean(downside**2))
    if downside_std == 0.0:
        return 0.0
    return float(rets.mean() / downside_std * np.sqrt(freq_per_year))


def max_drawdown(ec: pl.DataFrame) -> tuple[float, datetime | None, datetime | None]:
    """Compute maximum drawdown and the peak/trough timestamps.

    Args:
        ec: DataFrame with 'equity' and 'ts' columns.

    Returns:
        Tuple of (max_drawdown_pct, peak_ts, trough_ts).
        max_drawdown_pct is a non-negative decimal (e.g. 0.20 = 20% DD).
    """
    equities = ec["equity"].to_numpy()
    timestamps = ec["ts"].to_list()

    if len(equities) < 2:
        return 0.0, None, None

    max_dd = 0.0
    dd_peak_idx = 0
    dd_trough_idx = 0

    running_peak = equities[0]
    running_peak_idx = 0

    for i in range(1, len(equities)):
        if equities[i] > running_peak:
            running_peak = equities[i]
            running_peak_idx = i
        else:
            dd = (running_peak - equities[i]) / running_peak
            if dd > max_dd:
                max_dd = dd
                dd_peak_idx = running_peak_idx
                dd_trough_idx = i

    peak_ts = timestamps[dd_peak_idx] if max_dd > 0 else None
    trough_ts = timestamps[dd_trough_idx] if max_dd > 0 else None
    return float(max_dd), peak_ts, trough_ts


def calmar_ratio(ec: pl.DataFrame, freq_per_year: int = 8760) -> float:
    """Compute Calmar ratio = CAGR / max drawdown.

    Args:
        ec: DataFrame with 'equity' and 'ts' columns.
        freq_per_year: Bars per year.

    Returns:
        Calmar ratio. Returns 0 if max drawdown is zero.
    """
    c = cagr(ec, freq_per_year)
    mdd, _, _ = max_drawdown(ec)
    if mdd == 0.0:
        return 0.0
    return float(c / mdd)


def profit_factor(trades: list) -> float:
    """Compute profit factor = gross wins / gross losses.

    Args:
        trades: List of Trade objects with pnl_net property.

    Returns:
        Profit factor. Returns nan if no closed trades (not applicable).
        Returns inf if closed trades exist but no losing trades.
    """
    closed = [t for t in trades if t.pnl_net is not None]
    if not closed:
        return float("nan")
    gross_win = sum(t.pnl_net for t in closed if t.pnl_net > 0)
    gross_loss = sum(abs(t.pnl_net) for t in closed if t.pnl_net <= 0)
    if gross_loss == 0.0:
        return float("inf") if gross_win > 0 else float("nan")
    return float(gross_win / gross_loss)


def win_rate(trades: list) -> float:
    """Compute win rate = fraction of winning closed trades.

    Args:
        trades: List of Trade objects.

    Returns:
        Win rate in [0, 1], or nan if no closed trades (not applicable).
    """
    closed = [t for t in trades if t.pnl_net is not None]
    if not closed:
        return float("nan")
    wins = sum(1 for t in closed if t.pnl_net > 0)
    return float(wins / len(closed))


def compute_all(result: BacktestResult, freq_per_year: int = 8760) -> PerformanceReport:
    """Compute all performance metrics from a BacktestResult.

    Args:
        result: Completed backtest result.
        freq_per_year: Bars per year (8760 for H1).

    Returns:
        A PerformanceReport with all metrics.
    """
    ec = result.equity_curve
    trades = result.trades

    tr = total_return(ec)
    c = cagr(ec, freq_per_year)
    sr = sharpe_ratio(ec, freq_per_year)
    srt = sortino_ratio(ec, freq_per_year)
    mdd, mdd_start, mdd_end = max_drawdown(ec)
    cal = calmar_ratio(ec, freq_per_year)
    pf = profit_factor(trades)
    wr = win_rate(trades)
    n = len([t for t in trades if t.status == "closed"])

    return PerformanceReport(
        total_return=tr,
        cagr=c,
        sharpe_ratio=sr,
        sortino_ratio=srt,
        max_drawdown=mdd,
        max_drawdown_start=mdd_start,
        max_drawdown_end=mdd_end,
        calmar_ratio=cal,
        profit_factor=pf,
        win_rate=wr,
        n_trades=n,
    )
