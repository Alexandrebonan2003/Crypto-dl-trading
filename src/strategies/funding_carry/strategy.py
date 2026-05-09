"""Funding carry strategy: D1 delta-neutral backtest.

Architecture
------------
For each symbol in the universe (BTC/USDT, ETH/USDT by default):
  1. Load D1 OHLCV + aligned funding features.
  2. Aggregate 8h raw funding rates to daily sums.
  3. Iterate D1 bars bar-by-bar:
     - Generate signal from ``FundingCarrySignalGenerator``.
     - On entry (with 1-bar execution delay): open a ``PerpSpotPair``.
     - Each day in position: collect that day's funding.
     - On exit: close the pair, record ``PairPnL``.
  4. Build equity curve, compute performance metrics.

All execution uses next-day open (1-bar delay) to avoid lookahead.
Funding income is collected at each day's close using that day's sum of
three 8h payments.

Cost model (per round trip, per leg = notional):
    spot taker:   7.5 bps
    perp taker:   4.0 bps
    slippage:     2.0 bps per leg (×4 = 8 bps total)
    Total:       ~23.5 bps round-trip
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl
from loguru import logger

from src.strategies.funding_carry.perp_spot_pair import PerpSpotPair, PerpSpotPairConfig
from src.strategies.funding_carry.signal import (
    FundingCarrySignalConfig,
    FundingCarrySignalGenerator,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class FundingCarryConfig:
    """Top-level configuration for the funding carry strategy.

    Args:
        signal: Signal generator parameters.
        pair: Pair cost/risk parameters.
        symbols: Symbols to trade (default BTC + ETH).
        capital_per_pair_usd: Notional allocated to each open pair.
        max_open_pairs: Maximum simultaneous pairs (≤ len(symbols)).
        initial_cash_usd: Starting portfolio cash.
        daily_dd_stop_pct: Daily drawdown stop — if portfolio equity drops more
            than this fraction from the prior day's close, no new entries.
    """

    signal: FundingCarrySignalConfig = field(default_factory=FundingCarrySignalConfig)
    pair: PerpSpotPairConfig = field(default_factory=PerpSpotPairConfig)
    symbols: list[str] = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT"])
    capital_per_pair_usd: float = 5_000.0
    max_open_pairs: int = 2
    initial_cash_usd: float = 10_000.0
    daily_dd_stop_pct: float = 0.04


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class TradeRecord:
    """Record of one completed round-trip carry trade."""

    symbol: str
    entry_date: str
    exit_date: str
    hold_days: int
    notional_usd: float
    funding_income: float
    entry_cost: float
    exit_cost: float
    spot_pnl: float
    perp_pnl: float
    net_pnl: float
    funding_was_positive: bool
    n_positive_funding_days: int
    exit_reason: str


@dataclass
class FundingCarryResult:
    """Full backtest result for one symbol × one period."""

    symbol: str
    equity_curve: pl.DataFrame  # columns: date, equity, daily_pnl
    trades: list[TradeRecord]
    total_funding_income: float
    total_fees: float
    n_trades: int
    n_positive_funding_trades: int
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class FundingCarryEngine:
    """D1 simulation engine for the funding carry strategy.

    Args:
        config: Strategy configuration.
    """

    def __init__(self, config: FundingCarryConfig | None = None) -> None:
        self.config = config or FundingCarryConfig()
        self._sig_gen = FundingCarrySignalGenerator(config.signal if config else None)

    def run(
        self,
        symbol: str,
        df_d1: pl.DataFrame,
        df_daily_funding: pl.DataFrame,
    ) -> FundingCarryResult:
        """Run the carry backtest for one symbol.

        Args:
            symbol: Asset symbol string (e.g. ``"BTC/USDT"``).
            df_d1: D1 OHLCV DataFrame.  Must contain columns:
                ``ts`` (datetime UTC), ``open``, ``close``,
                ``funding_rate`` (last 8h rate), ``funding_zscore_30d``.
            df_daily_funding: Daily aggregated funding DataFrame.  Must contain:
                ``date`` (Date), ``daily_rate_sum`` (sum of 3 × 8h rates).

        Returns:
            :class:`FundingCarryResult` with equity curve and trade list.
        """
        cfg = self.config
        pair_cfg = cfg.pair
        sig_cfg = cfg.signal

        # --- Align daily funding to D1 dates --------------------------------
        df_d1 = df_d1.sort("ts")
        df_daily_funding = df_daily_funding.sort("date")

        # Join daily funding sum onto D1 grid (match by date)
        df_d1 = df_d1.with_columns(
            pl.col("ts").dt.date().alias("_date")
        ).join(
            df_daily_funding.rename({"date": "_date"}),
            on="_date",
            how="left",
        ).drop("_date")

        rows = df_d1.to_dicts()
        n = len(rows)

        cash = cfg.initial_cash_usd
        pair = PerpSpotPair(pair_cfg)
        trades: list[TradeRecord] = []

        equity_rows: list[dict[str, Any]] = []
        prev_equity = cash
        pending_entry: dict[str, Any] | None = None
        pending_exit: dict[str, Any] | None = None
        current_exit_reason = ""

        for i, row in enumerate(rows):
            ts = row["ts"]
            open_px = float(row.get("open") or 0)
            close_px = float(row.get("close") or 0)
            daily_rate_sum = float(row.get("daily_rate_sum") or 0.0)
            funding_rate = float(row.get("funding_rate") or 0.0)
            funding_zscore = float(row.get("funding_zscore_30d") or 0.0)

            if close_px <= 0:
                equity_rows.append({"ts": ts, "equity": cash, "daily_pnl": 0.0})
                continue

            day_pnl = 0.0

            # --- Execute pending entry (1-bar delay) -------------------------
            if pending_entry is not None and open_px > 0:
                notional = cfg.capital_per_pair_usd
                entry_cost = pair.open(
                    symbol=symbol,
                    notional_usd=notional,
                    entry_spot_price=open_px,
                )
                cash -= entry_cost
                day_pnl -= entry_cost
                pending_entry = None
                logger.debug(
                    "{} | {} | pair opened notional={:.0f} at {:.2f}, cost={:.2f}",
                    symbol, ts, notional, open_px, entry_cost,
                )

            # --- Execute pending exit (1-bar delay) --------------------------
            if pending_exit is not None and open_px > 0 and pair.is_open:
                result = pair.close(exit_spot_price=open_px)
                legs_pnl = (
                    result.spot_pnl + result.perp_pnl
                    + result.funding_income - result.exit_cost
                )
                cash += legs_pnl
                day_pnl += legs_pnl
                trades.append(TradeRecord(
                    symbol=symbol,
                    entry_date=str(pending_exit.get("entry_date", "")),
                    exit_date=str(ts)[:10],
                    hold_days=result.hold_days,
                    notional_usd=result.funding_income + result.entry_cost + result.exit_cost
                        - result.spot_pnl - result.perp_pnl + result.net_pnl,
                    funding_income=result.funding_income,
                    entry_cost=result.entry_cost,
                    exit_cost=result.exit_cost,
                    spot_pnl=result.spot_pnl,
                    perp_pnl=result.perp_pnl,
                    net_pnl=result.net_pnl,
                    funding_was_positive=result.funding_was_positive,
                    n_positive_funding_days=result.n_positive_funding_days,
                    exit_reason=current_exit_reason,
                ))
                pending_exit = None
                current_exit_reason = ""
                logger.debug(
                    "{} | {} | pair closed net_pnl={:.2f} hold={}d funding={:.2f}",
                    symbol, ts, result.net_pnl, result.hold_days, result.funding_income,
                )

            # --- Collect funding if in position ------------------------------
            if pair.is_open:
                income = pair.collect_funding(daily_rate_sum)
                cash += income
                day_pnl += income

            # --- Daily DD stop -----------------------------------------------
            equity_now = cash
            dd_today = (prev_equity - equity_now) / max(prev_equity, 1.0)
            halt_new_entry = dd_today > cfg.daily_dd_stop_pct

            # --- Generate signal for tomorrow's execution -------------------
            if i < n - 1:  # no signal on last bar
                sig = self._sig_gen.generate(
                    symbol=symbol,
                    funding_rate=funding_rate,
                    funding_zscore=funding_zscore,
                    in_position=pair.is_open,
                    days_in_position=pair.days_held,
                )

                if sig.exit and pair.is_open and pending_exit is None:
                    pending_exit = {
                        "entry_date": _entry_date_of_pair(trades, pair),
                    }
                    current_exit_reason = sig.reason

                elif (
                    sig.enter
                    and not pair.is_open
                    and pending_entry is None
                    and not halt_new_entry
                    and cash >= cfg.capital_per_pair_usd * 0.5
                ):
                    pending_entry = {"ts": ts}

            equity_rows.append({"ts": ts, "equity": cash, "daily_pnl": day_pnl})
            prev_equity = cash

        # --- Close any open position at end of period ----------------------
        if pair.is_open and len(rows) > 0:
            last_px = float(rows[-1].get("close") or rows[-1].get("open") or 0)
            if last_px > 0:
                result = pair.close(exit_spot_price=last_px)
                cash += result.spot_pnl + result.perp_pnl + result.funding_income - result.exit_cost
                trades.append(TradeRecord(
                    symbol=symbol,
                    entry_date="",
                    exit_date=str(rows[-1]["ts"])[:10],
                    hold_days=result.hold_days,
                    notional_usd=cfg.capital_per_pair_usd,
                    funding_income=result.funding_income,
                    entry_cost=result.entry_cost,
                    exit_cost=result.exit_cost,
                    spot_pnl=result.spot_pnl,
                    perp_pnl=result.perp_pnl,
                    net_pnl=result.net_pnl,
                    funding_was_positive=result.funding_was_positive,
                    n_positive_funding_days=result.n_positive_funding_days,
                    exit_reason="end_of_period",
                ))

        equity_df = pl.DataFrame(equity_rows).with_columns(
            pl.col("ts").cast(pl.Datetime("us", "UTC"))
        )

        total_funding = sum(t.funding_income for t in trades)
        total_fees = sum(t.entry_cost + t.exit_cost for t in trades)
        n_pos = sum(1 for t in trades if t.funding_was_positive)

        return FundingCarryResult(
            symbol=symbol,
            equity_curve=equity_df,
            trades=trades,
            total_funding_income=total_funding,
            total_fees=total_fees,
            n_trades=len(trades),
            n_positive_funding_trades=n_pos,
            metadata={
                "initial_cash": cfg.initial_cash_usd,
                "capital_per_pair_usd": cfg.capital_per_pair_usd,
                "signal_config": {
                    "entry_funding_threshold": sig_cfg.entry_funding_threshold,
                    "entry_zscore_threshold": sig_cfg.entry_zscore_threshold,
                    "exit_funding_threshold": sig_cfg.exit_funding_threshold,
                    "exit_zscore_threshold": sig_cfg.exit_zscore_threshold,
                    "max_hold_days": sig_cfg.max_hold_days,
                },
            },
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _entry_date_of_pair(trades: list[TradeRecord], pair: PerpSpotPair) -> str:
    """Estimate entry date from open position state (for trade record)."""
    # Not stored directly; we use a placeholder — the backtest script resolves this.
    return ""


def build_daily_funding(df_funding_8h: pl.DataFrame) -> pl.DataFrame:
    """Aggregate 8h funding data to daily sums for backtest use.

    Args:
        df_funding_8h: Raw funding DataFrame with ``ts`` (8h UTC) and
            ``funding_rate``.

    Returns:
        DataFrame with ``date`` (Date) and ``daily_rate_sum`` (sum of 3 rates).
    """
    return (
        df_funding_8h
        .with_columns(pl.col("ts").dt.date().alias("date"))
        .group_by("date")
        .agg(pl.col("funding_rate").sum().alias("daily_rate_sum"))
        .sort("date")
    )
