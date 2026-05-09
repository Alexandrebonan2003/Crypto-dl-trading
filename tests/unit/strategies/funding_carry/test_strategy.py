"""Integration tests for FundingCarryEngine."""
from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from src.strategies.funding_carry.perp_spot_pair import PerpSpotPairConfig
from src.strategies.funding_carry.signal import FundingCarrySignalConfig
from src.strategies.funding_carry.strategy import (
    FundingCarryConfig,
    FundingCarryEngine,
    build_daily_funding,
)


def _make_d1(
    n_days: int = 60,
    funding_rate: float = 0.0005,
    zscore: float = 2.0,
    start_price: float = 50_000.0,
) -> pl.DataFrame:
    """Synthetic D1 DataFrame with constant price and elevated funding."""
    base = datetime(2023, 1, 1, tzinfo=UTC)
    rows = []
    for i in range(n_days):
        ts = base + timedelta(days=i)
        rows.append({
            "ts": ts,
            "open": start_price,
            "high": start_price * 1.01,
            "low": start_price * 0.99,
            "close": start_price,
            "volume": 1e9,
            "funding_rate": funding_rate,
            "funding_zscore_30d": zscore,
        })
    return pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))


def _make_daily_funding(n_days: int = 60, rate_8h: float = 0.0005) -> pl.DataFrame:
    """Synthetic daily funding (3 payments / day summed)."""
    base = date(2023, 1, 1)
    rows = [
        {"date": base + timedelta(days=i), "daily_rate_sum": rate_8h * 3}
        for i in range(n_days)
    ]
    return pl.DataFrame(rows)


@pytest.fixture()
def engine() -> FundingCarryEngine:
    cfg = FundingCarryConfig(
        signal=FundingCarrySignalConfig(
            entry_funding_threshold=0.0001,
            entry_zscore_threshold=1.0,
            exit_funding_threshold=0.0,
            exit_zscore_threshold=0.0,
            max_hold_days=21,
        ),
        pair=PerpSpotPairConfig(
            spot_taker_fee_bps=7.5,
            perp_taker_fee_bps=4.0,
            slippage_bps=2.0,
        ),
        capital_per_pair_usd=5_000.0,
        initial_cash_usd=10_000.0,
    )
    return FundingCarryEngine(cfg)


def test_enters_on_high_funding(engine: FundingCarryEngine) -> None:
    df_d1 = _make_d1(n_days=60, funding_rate=0.0005, zscore=2.0)
    df_fund = _make_daily_funding(60, 0.0005)
    result = engine.run("BTC/USDT", df_d1, df_fund)
    assert result.n_trades >= 1, "Should have at least one carry trade"


def test_no_entry_when_funding_low(engine: FundingCarryEngine) -> None:
    df_d1 = _make_d1(n_days=60, funding_rate=0.00002, zscore=0.3)
    df_fund = _make_daily_funding(60, 0.00002)
    result = engine.run("BTC/USDT", df_d1, df_fund)
    assert result.n_trades == 0, "Should not trade with low funding"


def test_time_stop_closes_position(engine: FundingCarryEngine) -> None:
    """With very high funding (always enter) and max_hold=21, position should close."""
    df_d1 = _make_d1(n_days=60, funding_rate=0.001, zscore=3.0)
    df_fund = _make_daily_funding(60, 0.001)
    result = engine.run("BTC/USDT", df_d1, df_fund)
    # All trades (except possibly last) should be closed by time stop
    for t in result.trades:
        assert t.hold_days <= 22  # time_stop=21, +1 for execution delay tolerance


def test_equity_curve_has_correct_length(engine: FundingCarryEngine) -> None:
    df_d1 = _make_d1(n_days=40)
    df_fund = _make_daily_funding(40)
    result = engine.run("BTC/USDT", df_d1, df_fund)
    assert len(result.equity_curve) == 40


def test_funding_income_positive_when_short_and_positive_rate(
    engine: FundingCarryEngine,
) -> None:
    df_d1 = _make_d1(n_days=40, funding_rate=0.0005, zscore=2.0)
    df_fund = _make_daily_funding(40, 0.0005)
    result = engine.run("BTC/USDT", df_d1, df_fund)
    if result.n_trades > 0:
        assert result.total_funding_income > 0


def test_build_daily_funding_sums_three_payments() -> None:
    rows = []
    base = datetime(2023, 1, 1, tzinfo=UTC)
    for hour in [0, 8, 16]:
        rows.append({"ts": base + timedelta(hours=hour), "funding_rate": 0.0001})
    for hour in [0, 8, 16]:
        rows.append({"ts": base + timedelta(days=1, hours=hour), "funding_rate": 0.0002})
    df = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))
    daily = build_daily_funding(df)
    assert len(daily) == 2
    day1 = daily.filter(pl.col("date") == date(2023, 1, 1))["daily_rate_sum"][0]
    assert abs(day1 - 0.0003) < 1e-9  # 3 × 0.0001
    day2 = daily.filter(pl.col("date") == date(2023, 1, 2))["daily_rate_sum"][0]
    assert abs(day2 - 0.0006) < 1e-9  # 3 × 0.0002


def test_delta_neutral_constant_price_pnl_is_near_zero(engine: FundingCarryEngine) -> None:
    """With constant price, net PnL per trade ≈ funding − fees."""
    df_d1 = _make_d1(n_days=30, funding_rate=0.001, zscore=3.0, start_price=50_000.0)
    df_fund = _make_daily_funding(30, 0.001)
    result = engine.run("BTC/USDT", df_d1, df_fund)
    for t in result.trades:
        # Price legs should approximately cancel
        price_pnl = t.spot_pnl + t.perp_pnl
        assert abs(price_pnl) < 0.01  # near zero (floating point only)
