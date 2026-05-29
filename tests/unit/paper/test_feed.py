"""Unit tests for src/paper/feed.py."""
from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from src.paper.feed import BarSnapshot, LiveFeed, MockFeed, OfflineFeed

# ---------------------------------------------------------------------------
# BarSnapshot
# ---------------------------------------------------------------------------


class TestBarSnapshot:
    def test_annualized_funding(self) -> None:
        snap = BarSnapshot(
            symbol="BTC/USDT",
            ts=datetime(2024, 1, 1, tzinfo=UTC),
            spot_price=50_000.0,
            perp_price=50_000.0,
            funding_rate_8h=0.0002,
            funding_zscore_30d=2.0,
        )
        expected = 0.0002 * 3 * 365
        assert abs(snap.annualized_funding - expected) < 1e-9

    def test_basis_bps_default(self) -> None:
        snap = BarSnapshot(
            symbol="ETH/USDT",
            ts=datetime(2024, 1, 1, tzinfo=UTC),
            spot_price=3_000.0,
            perp_price=3_000.0,
            funding_rate_8h=0.0001,
            funding_zscore_30d=1.0,
        )
        assert snap.basis_bps == 0.0


# ---------------------------------------------------------------------------
# MockFeed
# ---------------------------------------------------------------------------


class TestMockFeed:
    def test_yields_n_bars_per_symbol(self) -> None:
        feed = MockFeed(n_bars=10)
        snaps = list(feed.snapshots(["BTC/USDT", "ETH/USDT"]))
        assert len(snaps) == 20  # 10 per symbol

    def test_single_symbol(self) -> None:
        feed = MockFeed(n_bars=5)
        snaps = list(feed.snapshots(["BTC/USDT"]))
        assert len(snaps) == 5
        assert all(s.symbol == "BTC/USDT" for s in snaps)

    def test_chronological_order(self) -> None:
        feed = MockFeed(n_bars=7)
        snaps = list(feed.snapshots(["BTC/USDT"]))
        dates = [s.ts for s in snaps]
        assert dates == sorted(dates)

    def test_funding_rate_applied(self) -> None:
        feed = MockFeed(n_bars=3, funding_rate=0.0003)
        snaps = list(feed.snapshots(["BTC/USDT"]))
        assert all(s.funding_rate_8h == 0.0003 for s in snaps)

    def test_funding_zscore_applied(self) -> None:
        feed = MockFeed(n_bars=3, funding_zscore=3.5)
        snaps = list(feed.snapshots(["BTC/USDT"]))
        assert all(s.funding_zscore_30d == 3.5 for s in snaps)

    def test_date_filter_start(self) -> None:
        feed = MockFeed(n_bars=30)
        cutoff = date(2024, 1, 15)
        snaps = list(feed.snapshots(["BTC/USDT"], start=cutoff))
        assert all(s.ts.date() >= cutoff for s in snaps)

    def test_date_filter_end(self) -> None:
        feed = MockFeed(n_bars=30)
        cutoff = date(2024, 1, 15)
        snaps = list(feed.snapshots(["BTC/USDT"], end=cutoff))
        assert all(s.ts.date() < cutoff for s in snaps)

    def test_basis_bps_propagated(self) -> None:
        feed = MockFeed(n_bars=3, basis_bps=10.0)
        snaps = list(feed.snapshots(["BTC/USDT"]))
        assert all(abs(s.basis_bps - 10.0) < 1e-9 for s in snaps)

    def test_perp_price_reflects_basis(self) -> None:
        feed = MockFeed(n_bars=1, spot_price=50_000.0, basis_bps=10.0)
        snap = next(feed.snapshots(["BTC/USDT"]))
        expected_perp = 50_000.0 * (1 + 10.0 / 10_000)
        assert abs(snap.perp_price - expected_perp) < 1e-3

    def test_zero_bars_empty(self) -> None:
        feed = MockFeed(n_bars=0)
        snaps = list(feed.snapshots(["BTC/USDT"]))
        assert len(snaps) == 0


# ---------------------------------------------------------------------------
# LiveFeed stub
# ---------------------------------------------------------------------------


class TestMockFeedMultiSymbol:
    def test_multi_symbol_chronological_order(self) -> None:
        """MockFeed with multiple symbols must yield sorted by (ts, symbol)."""
        feed = MockFeed(n_bars=5)
        snaps = list(feed.snapshots(["ETH/USDT", "BTC/USDT"]))
        assert len(snaps) == 10
        for i in range(1, len(snaps)):
            prev = (snaps[i - 1].ts, snaps[i - 1].symbol)
            curr = (snaps[i].ts, snaps[i].symbol)
            assert curr >= prev, f"Out of order at {i}: {prev} vs {curr}"

    def test_multi_symbol_same_ts_sorted_by_symbol(self) -> None:
        """On the same day, symbols should be alphabetically ordered."""
        feed = MockFeed(n_bars=1)
        snaps = list(feed.snapshots(["ETH/USDT", "BTC/USDT"]))
        # Both on 2024-01-01; BTC < ETH alphabetically
        assert snaps[0].symbol == "BTC/USDT"
        assert snaps[1].symbol == "ETH/USDT"


# ---------------------------------------------------------------------------
# OfflineFeed
# ---------------------------------------------------------------------------


def _make_features_parquet(tmp_path: Path, symbol: str, n_days: int = 5) -> Path:
    """Write a minimal features_v2.parquet for OfflineFeed to load."""
    safe = symbol.replace("/", "_")
    sym_dir = tmp_path / f"symbol={safe}"
    sym_dir.mkdir(parents=True, exist_ok=True)
    dates = [datetime(2024, 1, i + 1, tzinfo=UTC) for i in range(n_days)]
    df = pl.DataFrame({
        "ts": dates,
        "close": [float(100 + i) for i in range(n_days)],
    })
    path = sym_dir / "features_v2.parquet"
    df.write_parquet(path)
    return path


def _make_funding_parquet(tmp_path: Path, symbol: str, n_days: int = 5) -> Path:
    """Write a minimal _funding.parquet for OfflineFeed to load."""
    safe = symbol.replace("/", "_")
    funding_dir = tmp_path / "funding"
    funding_dir.mkdir(parents=True, exist_ok=True)
    # 3 payments per day (8h interval)
    records = []
    for d in range(n_days):
        for h in range(0, 24, 8):
            records.append({
                "ts": datetime(2024, 1, d + 1, h, tzinfo=UTC),
                "funding_rate": 0.0002,
            })
    df = pl.DataFrame(records)
    path = funding_dir / f"{safe}_funding.parquet"
    df.write_parquet(path)
    return path


class TestOfflineFeed:
    def test_funding_filename_suffix(self, tmp_path: Path) -> None:
        """OfflineFeed must load '{safe}_funding.parquet', not '{safe}.parquet'."""
        symbol = "BTC/USDT"
        _make_features_parquet(tmp_path / "features", symbol, n_days=3)
        _make_funding_parquet(tmp_path, symbol, n_days=3)

        feed = OfflineFeed(
            feature_store_root=tmp_path / "features",
            funding_root=tmp_path / "funding",
        )
        snaps = list(feed.snapshots([symbol]))
        assert len(snaps) == 3
        # With correctly loaded funding, rate should be non-zero
        assert all(s.funding_rate_8h > 0.0 for s in snaps), (
            "funding_rate_8h is 0 — _funding.parquet suffix not loading correctly"
        )

    def test_multi_symbol_chronological_order(self, tmp_path: Path) -> None:
        """OfflineFeed with 2 symbols must yield sorted by (ts, symbol)."""
        for sym in ["BTC/USDT", "ETH/USDT"]:
            _make_features_parquet(tmp_path / "features", sym, n_days=5)
            _make_funding_parquet(tmp_path, sym, n_days=5)

        feed = OfflineFeed(
            feature_store_root=tmp_path / "features",
            funding_root=tmp_path / "funding",
        )
        snaps = list(feed.snapshots(["BTC/USDT", "ETH/USDT"]))
        assert len(snaps) == 10
        for i in range(1, len(snaps)):
            prev = (snaps[i - 1].ts, snaps[i - 1].symbol)
            curr = (snaps[i].ts, snaps[i].symbol)
            assert curr >= prev, f"Out of order at index {i}: {prev} vs {curr}"

    def test_missing_funding_file_falls_back_to_zero(self, tmp_path: Path) -> None:
        """If _funding.parquet is absent, feed yields zero funding without crashing."""
        symbol = "BTC/USDT"
        _make_features_parquet(tmp_path / "features", symbol, n_days=3)
        # Deliberately do NOT write the funding parquet

        feed = OfflineFeed(
            feature_store_root=tmp_path / "features",
            funding_root=tmp_path / "funding",
        )
        snaps = list(feed.snapshots([symbol]))
        assert len(snaps) == 3
        assert all(s.funding_rate_8h == 0.0 for s in snaps)


# ---------------------------------------------------------------------------
# LiveFeed stub
# ---------------------------------------------------------------------------


class TestLiveFeedStub:
    def test_raises_not_implemented(self) -> None:
        feed = LiveFeed()
        with pytest.raises(NotImplementedError):
            list(feed.snapshots(["BTC/USDT"]))
