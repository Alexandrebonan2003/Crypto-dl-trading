"""Paper trading data feed for the Funding Carry strategy.

Two concrete implementations are provided:

``OfflineFeed``
    Reads historical D1 OHLCV + funding parquet files already on disk.
    Useful for replay and back-testing the paper infrastructure.

``MockFeed``
    Returns synthetic bar snapshots with no file I/O.  Used in unit tests
    so that no API keys or real data are required.

A third ``LiveFeed`` stub is defined to document the interface that a real
Binance WebSocket connector would implement.  It raises ``NotImplementedError``
so it cannot accidentally be called in tests.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
from loguru import logger

# ---------------------------------------------------------------------------
# Snapshot data class
# ---------------------------------------------------------------------------


@dataclass
class BarSnapshot:
    """Market data snapshot for one symbol at one D1 bar.

    Args:
        symbol: Asset identifier (e.g. ``"BTC/USDT"``).
        ts: Bar timestamp in UTC (midnight = start of day).
        spot_price: Spot close price (USD).
        perp_price: Perp mark price at bar close.  Equals ``spot_price`` when no
            live data is available (basis assumed zero).
        funding_rate_8h: Latest 8h funding rate (fraction, e.g. 0.00015).
        funding_zscore_30d: 30-day z-score of the 8h funding rate.
        basis_bps: ``(perp_price / spot_price − 1) × 10_000`` (bps).
    """

    symbol: str
    ts: datetime
    spot_price: float
    perp_price: float
    funding_rate_8h: float
    funding_zscore_30d: float
    basis_bps: float = 0.0

    @property
    def annualized_funding(self) -> float:
        """Approximate annual carry = funding_rate_8h × 3 × 365."""
        return self.funding_rate_8h * 3 * 365


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class DataFeed(ABC):
    """Abstract D1 data feed for paper trading.

    Each concrete subclass must implement :meth:`snapshots` which yields one
    :class:`BarSnapshot` per symbol per D1 bar.
    """

    @abstractmethod
    def snapshots(
        self,
        symbols: list[str],
        start: date | None = None,
        end: date | None = None,
    ) -> Iterator[BarSnapshot]:
        """Yield bar snapshots in chronological order.

        Args:
            symbols: Symbols to stream.
            start: Inclusive start date (UTC).
            end: Exclusive end date (UTC).

        Yields:
            :class:`BarSnapshot` instances ordered by (ts, symbol).
        """


# ---------------------------------------------------------------------------
# Offline / replay feed
# ---------------------------------------------------------------------------


class OfflineFeed(DataFeed):
    """Reads historical D1 parquet files for replay.

    Expected directory layout::

        feature_store_root/
            symbol=BTC_USDT/features_v2.parquet   (or features.parquet)
        funding_root/
            BTC_USDT.parquet   # columns: ts, funding_rate

    Args:
        feature_store_root: Path to ``data/processed/feature_store/``.
        funding_root: Path to ``data/processed/funding/``.
    """

    def __init__(self, feature_store_root: Path, funding_root: Path) -> None:
        self._fs_root = feature_store_root
        self._funding_root = funding_root

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_features(self, symbol: str) -> pl.DataFrame:
        safe = symbol.replace("/", "_")
        for fname in ("features_v2.parquet", "features.parquet"):
            path = self._fs_root / f"symbol={safe}" / fname
            if path.exists():
                return pl.read_parquet(path)
        raise FileNotFoundError(
            f"No feature parquet found for {symbol} under {self._fs_root}"
        )

    def _load_funding(self, symbol: str) -> pl.DataFrame:
        safe = symbol.replace("/", "_")
        # Files are stored as e.g. BTC_USDT_funding.parquet
        path = self._funding_root / f"{safe}_funding.parquet"
        if not path.exists():
            logger.warning(f"Funding file not found for {symbol}: {path}")
            return pl.DataFrame({"ts": [], "funding_rate": []})
        df = pl.read_parquet(path)
        if "ts" not in df.columns:
            raise ValueError(f"Funding parquet for {symbol} missing 'ts' column")
        return df

    def _build_daily_funding_zscore(self, df_funding: pl.DataFrame) -> pl.DataFrame:
        """Aggregate 8h funding to daily and compute 30d z-score (causal)."""
        if df_funding.is_empty():
            return pl.DataFrame({"date": [], "funding_rate_8h": [], "funding_zscore_30d": []})

        df = (
            df_funding
            .with_columns(pl.col("ts").dt.date().alias("date"))
            .group_by("date")
            .agg(pl.col("funding_rate").mean().alias("funding_rate_8h"))
            .sort("date")
        )
        # Rolling 30-day z-score (causal: shift(1) before rolling)
        shifted = df["funding_rate_8h"].shift(1)
        roll_mean = shifted.rolling_mean(window_size=30)
        roll_std = shifted.rolling_std(window_size=30)
        zscore = (df["funding_rate_8h"] - roll_mean) / roll_std.fill_null(1.0)
        return df.with_columns(zscore.alias("funding_zscore_30d"))

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def snapshots(
        self,
        symbols: list[str],
        start: date | None = None,
        end: date | None = None,
    ) -> Iterator[BarSnapshot]:
        """Yield bar snapshots in chronological order across all symbols.

        All bars are collected first, then sorted by ``(ts, symbol)`` so
        multi-symbol replays are strictly monotone in calendar time.
        """
        all_snaps: list[BarSnapshot] = []

        for symbol in symbols:
            try:
                df_feat = self._load_features(symbol)
            except FileNotFoundError as exc:
                logger.error(f"Skipping {symbol}: {exc}")
                continue

            df_funding = self._load_funding(symbol)
            df_fz = self._build_daily_funding_zscore(df_funding)
            fz_map: dict[date, tuple[float, float]] = {}
            for row in df_fz.iter_rows(named=True):
                fz_map[row["date"]] = (row["funding_rate_8h"], row["funding_zscore_30d"])

            ts_col = "ts" if "ts" in df_feat.columns else "date"
            if ts_col not in df_feat.columns:
                logger.warning(f"No ts/date column in features for {symbol}")
                continue

            df_feat = df_feat.sort(ts_col)
            for row in df_feat.iter_rows(named=True):
                raw_ts = row[ts_col]
                if isinstance(raw_ts, datetime):
                    bar_date = raw_ts.date()
                    bar_ts = raw_ts.replace(tzinfo=UTC) if raw_ts.tzinfo is None else raw_ts
                else:
                    bar_date = raw_ts
                    bar_ts = datetime(raw_ts.year, raw_ts.month, raw_ts.day, tzinfo=UTC)

                if start and bar_date < start:
                    continue
                if end and bar_date >= end:
                    continue

                spot = float(row.get("close", 0.0) or 0.0)
                funding_rate, zscore = fz_map.get(bar_date, (0.0, 0.0))

                all_snaps.append(BarSnapshot(
                    symbol=symbol,
                    ts=bar_ts,
                    spot_price=spot,
                    perp_price=spot,  # basis=0 without live perp data
                    funding_rate_8h=funding_rate,
                    funding_zscore_30d=zscore,
                    basis_bps=0.0,
                ))

        # Yield in strict chronological order: sort by (ts, symbol)
        all_snaps.sort(key=lambda s: (s.ts, s.symbol))
        yield from all_snaps


# ---------------------------------------------------------------------------
# Mock feed (for tests)
# ---------------------------------------------------------------------------


class MockFeed(DataFeed):
    """Deterministic synthetic feed for unit tests.

    Generates ``n_bars`` bars per symbol with configurable funding behaviour.
    No file I/O or network access.

    Args:
        n_bars: Number of D1 bars to produce per symbol.
        funding_rate: Constant 8h funding rate (default 0.0002 → above threshold).
        funding_zscore: Constant z-score (default 2.0 → above threshold).
        spot_price: Starting spot price.
        basis_bps: Constant basis in bps.
    """

    def __init__(
        self,
        n_bars: int = 30,
        funding_rate: float = 0.0002,
        funding_zscore: float = 2.0,
        spot_price: float = 50_000.0,
        basis_bps: float = 0.0,
    ) -> None:
        self._n_bars = n_bars
        self._funding_rate = funding_rate
        self._funding_zscore = funding_zscore
        self._spot_price = spot_price
        self._basis_bps = basis_bps

    def snapshots(
        self,
        symbols: list[str],
        start: date | None = None,
        end: date | None = None,
    ) -> Iterator[BarSnapshot]:
        from datetime import timedelta

        origin = datetime(2024, 1, 1, tzinfo=UTC)
        all_snaps: list[BarSnapshot] = []
        for symbol in symbols:
            for i in range(self._n_bars):
                ts = origin + i * timedelta(days=1)
                if start and ts.date() < start:
                    continue
                if end and ts.date() >= end:
                    continue
                all_snaps.append(BarSnapshot(
                    symbol=symbol,
                    ts=ts,
                    spot_price=self._spot_price,
                    perp_price=self._spot_price * (1 + self._basis_bps / 10_000),
                    funding_rate_8h=self._funding_rate,
                    funding_zscore_30d=self._funding_zscore,
                    basis_bps=self._basis_bps,
                ))
        # Yield in strict chronological order: sort by (ts, symbol)
        all_snaps.sort(key=lambda s: (s.ts, s.symbol))
        yield from all_snaps


# ---------------------------------------------------------------------------
# Live feed stub
# ---------------------------------------------------------------------------


class LiveFeed(DataFeed):
    """Stub for a future Binance WebSocket / REST live feed.

    This class is intentionally not implemented.  It documents the interface
    that a live connector would satisfy without introducing any network
    dependency.  API keys must come from ``Settings`` (environment variables),
    never from source code.
    """

    def snapshots(
        self,
        symbols: list[str],
        start: date | None = None,
        end: date | None = None,
    ) -> Iterator[BarSnapshot]:
        raise NotImplementedError(
            "LiveFeed is a stub.  Implement a Binance REST/WebSocket connector "
            "and load API keys from Settings (environment variables only)."
        )
