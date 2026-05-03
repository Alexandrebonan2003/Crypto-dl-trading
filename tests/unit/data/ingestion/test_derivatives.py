"""Tests for Binance derivatives ingestion (OI + LSR)."""
from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import patch

import polars as pl
import pytest

from src.data.exceptions import DataIntegrityError
from src.data.ingestion.derivatives import (
    BinanceDerivativesFetcher,
    _assert_lsr_invariants,
    _assert_oi_invariants,
    _to_symbol,
    align_derivatives_to_d1,
)


def _make_oi_rows(n: int = 5) -> list[dict]:
    base_ms = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
    day_ms = 86_400_000
    return [
        {
            "timestamp": base_ms + i * day_ms,
            "sumOpenInterest": str(10_000.0 + i * 100),
            "sumOpenInterestValue": str(500_000_000.0 + i * 1_000_000),
        }
        for i in range(n)
    ]


def _make_lsr_rows(n: int = 5) -> list[dict]:
    base_ms = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
    day_ms = 86_400_000
    return [
        {
            "timestamp": base_ms + i * day_ms,
            "longShortRatio": "1.5",
            "longAccount": "0.6",
            "shortAccount": "0.4",
        }
        for i in range(n)
    ]


class TestToSymbol:
    def test_slash_format(self) -> None:
        assert _to_symbol("BTC/USDT") == "BTCUSDT"

    def test_perp_format(self) -> None:
        assert _to_symbol("BTC/USDT:USDT") == "BTCUSDT"

    def test_already_clean(self) -> None:
        assert _to_symbol("ETHUSDT") == "ETHUSDT"


class TestBinanceDerivativesFetcher:
    def test_fetch_oi_returns_correct_columns(self) -> None:
        with patch.object(BinanceDerivativesFetcher, "_get", return_value=_make_oi_rows(3)):
            with BinanceDerivativesFetcher() as fetcher:
                df = fetcher.fetch_open_interest(
                    "BTC/USDT",
                    since=datetime(2022, 1, 1, tzinfo=UTC),
                    until=datetime(2022, 1, 10, tzinfo=UTC),
                )
        assert "ts" in df.columns
        assert "open_interest" in df.columns
        assert "open_interest_value" in df.columns
        assert len(df) == 3

    def test_fetch_oi_empty_response_returns_empty(self) -> None:
        with patch.object(BinanceDerivativesFetcher, "_get", return_value=[]):
            with BinanceDerivativesFetcher() as fetcher:
                df = fetcher.fetch_open_interest(
                    "BTC/USDT",
                    since=datetime(2022, 1, 1, tzinfo=UTC),
                )
        assert df.is_empty()
        assert "open_interest" in df.columns

    def test_fetch_lsr_returns_correct_columns(self) -> None:
        with patch.object(BinanceDerivativesFetcher, "_get", return_value=_make_lsr_rows(4)):
            with BinanceDerivativesFetcher() as fetcher:
                df = fetcher.fetch_long_short_ratio(
                    "ETH/USDT",
                    since=datetime(2022, 1, 1, tzinfo=UTC),
                    until=datetime(2022, 1, 10, tzinfo=UTC),
                )
        assert "long_short_ratio" in df.columns
        assert "long_account" in df.columns
        assert "short_account" in df.columns
        assert len(df) == 4

    def test_fetch_lsr_empty_response_returns_empty(self) -> None:
        with patch.object(BinanceDerivativesFetcher, "_get", return_value=[]):
            with BinanceDerivativesFetcher() as fetcher:
                df = fetcher.fetch_long_short_ratio(
                    "SOL/USDT",
                    since=datetime(2022, 1, 1, tzinfo=UTC),
                )
        assert df.is_empty()

    def test_fetch_oi_ts_is_utc(self) -> None:
        with patch.object(BinanceDerivativesFetcher, "_get", return_value=_make_oi_rows(2)):
            with BinanceDerivativesFetcher() as fetcher:
                df = fetcher.fetch_open_interest(
                    "BTC/USDT",
                    since=datetime(2022, 1, 1, tzinfo=UTC),
                    until=datetime(2022, 1, 5, tzinfo=UTC),
                )
        assert df["ts"].dtype == pl.Datetime("us", "UTC")


class TestInvariants:
    def test_oi_positive_passes(self) -> None:
        df = pl.DataFrame({"open_interest": [100.0, 200.0], "open_interest_value": [1e6, 2e6]})
        _assert_oi_invariants(df, "BTC/USDT")  # no raise

    def test_oi_zero_raises(self) -> None:
        df = pl.DataFrame({"open_interest": [0.0, 100.0], "open_interest_value": [0.0, 1e6]})
        with pytest.raises(DataIntegrityError):
            _assert_oi_invariants(df, "BTC/USDT")

    def test_lsr_sum_to_one_passes(self) -> None:
        df = pl.DataFrame({"long_account": [0.6], "short_account": [0.4]})
        _assert_lsr_invariants(df, "BTC/USDT")  # no raise

    def test_lsr_bad_sum_raises(self) -> None:
        df = pl.DataFrame({"long_account": [0.8], "short_account": [0.8]})
        with pytest.raises(DataIntegrityError):
            _assert_lsr_invariants(df, "BTC/USDT")


class TestAlignDerivativesToD1:
    def _make_d1(self, n: int = 5) -> pl.DataFrame:
        from datetime import date, timedelta

        start = date(2022, 1, 1)
        dates = [start + timedelta(days=i) for i in range(n)]
        return pl.DataFrame(
            {
                "date": pl.Series(dates, dtype=pl.Date),
                "close": pl.Series([100.0 + i for i in range(n)], dtype=pl.Float64),
            }
        )

    def _make_deriv(self, n: int = 5) -> pl.DataFrame:
        base = datetime(2022, 1, 1, tzinfo=UTC)
        from datetime import timedelta

        return pl.DataFrame(
            {
                "ts": pl.Series(
                    [base + timedelta(days=i) for i in range(n)],
                    dtype=pl.Datetime("us", "UTC"),
                ),
                "open_interest": pl.Series([10_000.0 + i * 100 for i in range(n)]),
            }
        )

    def test_output_has_oi_column(self) -> None:
        df_d1 = self._make_d1()
        df_deriv = self._make_deriv()
        out = align_derivatives_to_d1(df_deriv, df_d1, ["open_interest"])
        assert "open_interest" in out.columns
        assert "deriv_age_days" in out.columns

    def test_empty_deriv_returns_nulls(self) -> None:
        df_d1 = self._make_d1()
        empty = pl.DataFrame(
            {
                "ts": pl.Series([], dtype=pl.Datetime("us", "UTC")),
                "open_interest": pl.Series([], dtype=pl.Float64),
            }
        )
        out = align_derivatives_to_d1(empty, df_d1, ["open_interest"])
        assert "open_interest" in out.columns
        assert out["open_interest"].is_null().all()

    def test_causal_no_lookahead(self) -> None:
        """Truncating the derivative series shouldn't change past values."""
        df_d1 = self._make_d1(10)
        df_deriv = self._make_deriv(10)
        full_out = align_derivatives_to_d1(df_deriv, df_d1, ["open_interest"])
        trunc_out = align_derivatives_to_d1(df_deriv[:5], df_d1[:5], ["open_interest"])
        assert full_out["open_interest"][:5].to_list() == trunc_out["open_interest"].to_list()
