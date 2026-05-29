"""Regime-based performance analysis for V2-P4 validation.

Evaluates a :class:`~src.strategies.funding_carry.strategy.FundingCarryResult`
across predefined calendar regimes to identify which market conditions drive
positive or negative strategy performance.

Default regimes (2021-2026):
  bull_2021            2021-01-01 → 2021-12-31  Bull market / high funding
  bear_2022            2022-01-01 → 2022-12-31  Bear market / low or negative funding
  range_2023           2023-01-01 → 2023-10-31  Sideways / moderate funding
  recovery_2024_2025   2023-11-01 → 2024-12-31  Recovery / rising funding
  latest_2025_2026     2025-01-01 → 2026-05-01  Latest period

Gate criterion (V2-P4): strategy positive in >= gate_threshold regimes (default 3 of 5).

Trade assignment: trades are assigned to regimes by ``exit_date``.  The
``entry_date`` field in :class:`TradeRecord` is not used because the
:class:`FundingCarryEngine` does not persist the actual open timestamp
(``_entry_date_of_pair`` always returns an empty string).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from src.strategies.funding_carry.strategy import FundingCarryResult, TradeRecord

# ---------------------------------------------------------------------------
# Regime definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegimeDef:
    """A named calendar window for regime analysis.

    Args:
        name: Short identifier used as dict key in results.
        start: First date of the window (inclusive).
        end: Last date of the window (inclusive).
        description: Human-readable label (market context).
    """

    name: str
    start: date
    end: date
    description: str


#: Default five-regime partition covering 2021-2026.
DEFAULT_REGIMES: list[RegimeDef] = [
    RegimeDef(
        "bull_2021", date(2021, 1, 1), date(2021, 12, 31),
        "Bull market / high funding",
    ),
    RegimeDef(
        "bear_2022", date(2022, 1, 1), date(2022, 12, 31),
        "Bear market / low or negative funding",
    ),
    RegimeDef(
        "range_2023", date(2023, 1, 1), date(2023, 10, 31),
        "Sideways / moderate funding",
    ),
    RegimeDef(
        "recovery_2024_2025", date(2023, 11, 1), date(2024, 12, 31),
        "Recovery / rising funding",
    ),
    RegimeDef(
        "latest_2025_2026", date(2025, 1, 1), date(2026, 5, 1),
        "Latest period 2025-2026",
    ),
]

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class RegimeResult:
    """Performance summary for one strategy × one regime.

    Attributes:
        regime: Regime name matching :attr:`RegimeDef.name`.
        description: Human-readable market context label.
        start: Regime start date.
        end: Regime end date.
        n_days: Trading days with equity data inside the window.
        total_return_pct: ``(equity_end − equity_start) / equity_start × 100``.
        sharpe: Annualised Sharpe on daily equity returns (sqrt-365 convention).
        max_dd_pct: Peak-to-trough drawdown within the regime (%, negative).
        n_trades: Trades whose ``exit_date`` falls in this regime.
        funding_income_usd: Funding collected by in-regime trades.
        fees_usd: Entry + exit fees for in-regime trades.
        hit_rate_pct: Percent of in-regime trades with ``net_pnl > 0``.
            ``nan`` when ``n_trades == 0``.
        pct_positive_funding: Percent of in-regime trades where funding was
            net positive.  ``nan`` when ``n_trades == 0``.
        avg_hold_days: Mean holding period for in-regime trades (days).
        beta_vs_btc: Daily-return beta of strategy vs BTC within the regime.
            ``nan`` when fewer than 5 overlapping days are available.
        is_positive: ``True`` when ``total_return_pct > 0``.
    """

    regime: str
    description: str
    start: date
    end: date
    n_days: int
    total_return_pct: float
    sharpe: float
    max_dd_pct: float
    n_trades: int
    funding_income_usd: float
    fees_usd: float
    hit_rate_pct: float
    pct_positive_funding: float
    avg_hold_days: float
    beta_vs_btc: float
    is_positive: bool


@dataclass
class RegimeAnalysisResult:
    """Full regime breakdown for one symbol.

    Attributes:
        symbol: Asset symbol (e.g. ``"BTC/USDT"``).
        regimes: Per-regime results ordered by the input ``regime_defs``.
        n_regimes_positive: Count of regimes where ``is_positive`` is True.
        n_regimes_total: Total number of regimes evaluated.
        gate_pass: ``True`` when ``n_regimes_positive >= gate_threshold``.
        gate_threshold: Minimum positive regimes required to pass.
    """

    symbol: str
    regimes: list[RegimeResult]
    n_regimes_positive: int
    n_regimes_total: int
    gate_pass: bool
    gate_threshold: int = 3


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _sharpe(eq: np.ndarray) -> float:
    """Annualised Sharpe on daily equity (sqrt-365 convention)."""
    if len(eq) < 3:
        return 0.0
    rets = np.diff(eq) / np.where(eq[:-1] > 0.0, eq[:-1], 1.0)
    std = float(rets.std())
    if std < 1e-10:
        return 0.0
    return float(rets.mean() / std * np.sqrt(365.0))


def _max_dd_pct(eq: np.ndarray) -> float:
    """Maximum drawdown within the window as a negative percentage."""
    if len(eq) < 2:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.where(peak > 0.0, peak, 1.0)
    return float(dd.min() * 100.0)


def _beta(
    daily_pnl: np.ndarray,
    equity: np.ndarray,
    btc_ret: np.ndarray,
) -> float:
    """Beta of strategy daily returns vs BTC within the regime."""
    n = min(len(daily_pnl), len(btc_ret), len(equity))
    if n < 5:
        return float("nan")
    s_ret = daily_pnl[:n] / np.where(equity[:n] > 0.0, equity[:n], 1.0)
    b_ret = btc_ret[:n]
    cov = np.cov(s_ret, b_ret)
    if cov[1, 1] < 1e-12:
        return 0.0
    return float(cov[0, 1] / cov[1, 1])


def _filter_trades(trades: list[TradeRecord], rd: RegimeDef) -> list[TradeRecord]:
    """Return trades whose exit_date falls within [rd.start, rd.end].

    Trades with an unparseable or missing exit_date are silently skipped.
    Regime assignment is by exit date because entry_date is not persisted by
    the engine (always an empty string).
    """
    result = []
    for t in trades:
        raw = (t.exit_date or "").strip()[:10]
        if len(raw) < 10:
            continue
        try:
            exit_d = date.fromisoformat(raw)
        except ValueError:
            continue
        if rd.start <= exit_d <= rd.end:
            result.append(t)
    return result


def _build_btc_ret_map(df_btc_d1: pl.DataFrame) -> dict[date, float]:
    """Build a {date → daily_return} lookup from BTC D1 OHLCV."""
    btc_sorted = (
        df_btc_d1
        .sort("ts")
        .with_columns(
            pl.col("ts").dt.date().alias("_d"),
            (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("_ret"),
        )
    )
    mapping: dict[date, float] = {}
    for row in btc_sorted.to_dicts():
        if row["_ret"] is not None:
            mapping[row["_d"]] = float(row["_ret"])
    return mapping


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_by_regime(
    result: FundingCarryResult,
    df_btc_d1: pl.DataFrame,
    regime_defs: list[RegimeDef] | None = None,
    gate_threshold: int = 3,
) -> RegimeAnalysisResult:
    """Evaluate funding carry strategy performance by market regime.

    Args:
        result: Full-period :class:`FundingCarryResult` from
            :meth:`FundingCarryEngine.run`.
        df_btc_d1: BTC/USDT D1 OHLCV DataFrame with ``ts`` (datetime UTC)
            and ``close`` columns, used for beta computation.
        regime_defs: List of :class:`RegimeDef` windows to evaluate.
            Defaults to :data:`DEFAULT_REGIMES` (5 regimes, 2021-2026).
        gate_threshold: Minimum number of regimes where the strategy must
            be positive for :attr:`RegimeAnalysisResult.gate_pass` to be
            ``True``.

    Returns:
        :class:`RegimeAnalysisResult` with per-regime performance breakdown.
    """
    if regime_defs is None:
        regime_defs = DEFAULT_REGIMES

    ec = result.equity_curve.sort("ts").with_columns(
        pl.col("ts").dt.date().alias("_d")
    )
    btc_ret_map = _build_btc_ret_map(df_btc_d1)

    regime_results: list[RegimeResult] = []

    for rd in regime_defs:
        slice_ec = ec.filter(
            (pl.col("_d") >= rd.start) & (pl.col("_d") <= rd.end)
        )

        if len(slice_ec) < 2:
            regime_results.append(
                RegimeResult(
                    regime=rd.name,
                    description=rd.description,
                    start=rd.start,
                    end=rd.end,
                    n_days=0,
                    total_return_pct=0.0,
                    sharpe=0.0,
                    max_dd_pct=0.0,
                    n_trades=0,
                    funding_income_usd=0.0,
                    fees_usd=0.0,
                    hit_rate_pct=float("nan"),
                    pct_positive_funding=float("nan"),
                    avg_hold_days=0.0,
                    beta_vs_btc=float("nan"),
                    is_positive=False,
                )
            )
            continue

        eq = slice_ec["equity"].to_numpy()
        daily_pnl = slice_ec["daily_pnl"].to_numpy()
        dates_list: list[date] = slice_ec["_d"].to_list()

        eq_start = float(eq[0])
        eq_end = float(eq[-1])
        total_ret = (eq_end - eq_start) / max(eq_start, 1.0) * 100.0

        btc_arr = np.array([btc_ret_map.get(d, 0.0) for d in dates_list])
        beta = _beta(daily_pnl, eq, btc_arr)

        regime_trades = _filter_trades(result.trades, rd)
        n = len(regime_trades)

        funding_income = sum(t.funding_income for t in regime_trades)
        fees = sum(t.entry_cost + t.exit_cost for t in regime_trades)
        n_winners = sum(1 for t in regime_trades if t.net_pnl > 0)
        n_pos_fund = sum(1 for t in regime_trades if t.funding_was_positive)
        holds = [t.hold_days for t in regime_trades]

        hit_rate = (n_winners / n * 100.0) if n > 0 else float("nan")
        pct_pos_fund = (n_pos_fund / n * 100.0) if n > 0 else float("nan")
        avg_hold = float(np.mean(holds)) if holds else 0.0

        sh = _sharpe(eq)
        mdd = _max_dd_pct(eq)

        regime_results.append(
            RegimeResult(
                regime=rd.name,
                description=rd.description,
                start=rd.start,
                end=rd.end,
                n_days=len(slice_ec),
                total_return_pct=round(total_ret, 3),
                sharpe=round(sh, 3),
                max_dd_pct=round(mdd, 3),
                n_trades=n,
                funding_income_usd=round(funding_income, 2),
                fees_usd=round(fees, 2),
                hit_rate_pct=round(hit_rate, 1) if not np.isnan(hit_rate) else float("nan"),
                pct_positive_funding=(
                    round(pct_pos_fund, 1) if not np.isnan(pct_pos_fund) else float("nan")
                ),
                avg_hold_days=round(avg_hold, 1),
                beta_vs_btc=round(beta, 3) if not np.isnan(beta) else float("nan"),
                is_positive=total_ret > 0,
            )
        )

    n_positive = sum(1 for r in regime_results if r.is_positive)
    return RegimeAnalysisResult(
        symbol=result.symbol,
        regimes=regime_results,
        n_regimes_positive=n_positive,
        n_regimes_total=len(regime_results),
        gate_pass=n_positive >= gate_threshold,
        gate_threshold=gate_threshold,
    )
