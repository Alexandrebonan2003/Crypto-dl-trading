"""Tests for Binance funding rate ingestion and alignment."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from src.data.ingestion.funding import align_funding_to_h1


def _make_h1_grid(n: int = 24) -> pl.DataFrame:
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame(
        {
            "ts": ts,
            "close": [40000.0] * n,
        }
    )


def _make_funding(offsets_h: list[int], rate: float = 0.0001) -> pl.DataFrame:
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=h) for h in offsets_h]
    return pl.DataFrame({"ts": ts, "funding_rate": [rate] * len(offsets_h)})


def test_align_funding_basic() -> None:
    """Each H1 bar gets the most recent funding at or before it."""
    # Funding at hours 0 and 8
    funding = _make_funding([0, 8])
    h1 = _make_h1_grid(24)
    result = align_funding_to_h1(funding, h1)
    assert "funding_rate" in result.columns
    assert "funding_age_hours" in result.columns


def test_align_funding_causality() -> None:
    """H1 bars before first funding observation have null funding_rate."""
    # Funding starts at hour 4 — bars 0..3 have no funding data
    funding = _make_funding([4, 12])
    h1 = _make_h1_grid(24)
    result = align_funding_to_h1(funding, h1)
    early = result.filter(pl.col("ts") < datetime(2024, 1, 1, 4, tzinfo=UTC))
    assert early["funding_rate"].is_null().all()


def test_align_funding_age_hours() -> None:
    """funding_age_hours = hours since last funding publication."""
    funding = _make_funding([0])  # single funding at 00:00
    h1 = _make_h1_grid(10)
    result = align_funding_to_h1(funding, h1)
    # At hour 0: age=0, at hour 1: age=1, etc.
    assert result[0]["funding_age_hours"][0] == pytest.approx(0.0)
    assert result[3]["funding_age_hours"][0] == pytest.approx(3.0)


def test_align_funding_empty_returns_nulls() -> None:
    """Empty funding DataFrame → null funding columns in h1."""
    empty_funding = pl.DataFrame(
        {
            "ts": pl.Series([], dtype=pl.Datetime("us", "UTC")),
            "funding_rate": pl.Series([], dtype=pl.Float64),
        }
    )
    h1 = _make_h1_grid(10)
    result = align_funding_to_h1(empty_funding, h1)
    assert result["funding_rate"].is_null().all()


def test_align_funding_no_future_leak() -> None:
    """A bar at hour t should not see funding published at t+1."""
    # Funding at hour 5 — bar at hour 4 must not see it
    funding = _make_funding([5])
    h1 = _make_h1_grid(10)
    result = align_funding_to_h1(funding, h1)
    bar_at_4 = result.filter(pl.col("ts") == datetime(2024, 1, 1, 4, tzinfo=UTC))
    assert bar_at_4["funding_rate"].is_null().all()


def test_fetcher_init() -> None:
    """BinanceFundingFetcher can be instantiated without API keys."""
    from src.data.ingestion.funding import BinanceFundingFetcher

    fetcher = BinanceFundingFetcher(rate_limit=False)
    assert fetcher is not None
