"""Unit tests for src/paper/inference.py."""
from __future__ import annotations

from datetime import UTC, datetime

from src.paper.feed import BarSnapshot
from src.paper.inference import Action, LiveInferenceService
from src.portfolio.allocator import AllocatorConfig
from src.portfolio.risk_overlay import RiskOverlayConfig
from src.strategies.funding_carry.signal import FundingCarrySignalConfig

SYMBOL = "BTC/USDT"
BASE_TS = datetime(2024, 1, 1, tzinfo=UTC)

SIGNAL_CFG = FundingCarrySignalConfig(
    entry_funding_threshold=0.00015,
    entry_zscore_threshold=1.5,
    exit_funding_threshold=0.0,
    exit_zscore_threshold=0.0,
    max_hold_days=21,
)

ALLOC_CFG = AllocatorConfig(
    max_notional_per_pair_pct=0.40,
    max_total_exposure_pct=0.80,
    max_open_pairs=2,
    allowed_strategies=("funding_carry",),
    cash_buffer_pct=0.10,
)

OVERLAY_CFG = RiskOverlayConfig(
    max_notional_per_pair_usd=5_000.0,
    min_funding_edge_net_bps=50.0,
    max_basis_buffer_bps=25.0,
    daily_drawdown_halt_pct=0.04,
    weekly_drawdown_halt_pct=0.10,
    total_drawdown_halt_pct=0.20,
)


def _make_service(equity: float = 10_000.0) -> LiveInferenceService:
    return LiveInferenceService(
        signal_config=SIGNAL_CFG,
        allocator_config=ALLOC_CFG,
        overlay_config=OVERLAY_CFG,
        equity=equity,
    )


def _make_snap(
    symbol: str = SYMBOL,
    funding_rate: float = 0.0002,
    zscore: float = 2.0,
    basis_bps: float = 0.0,
) -> BarSnapshot:
    return BarSnapshot(
        symbol=symbol,
        ts=BASE_TS,
        spot_price=50_000.0,
        perp_price=50_000.0,
        funding_rate_8h=funding_rate,
        funding_zscore_30d=zscore,
        basis_bps=basis_bps,
    )


# ---------------------------------------------------------------------------
# No signal cases
# ---------------------------------------------------------------------------


class TestNoTrade:
    def test_funding_too_low(self) -> None:
        svc = _make_service()
        snap = _make_snap(funding_rate=0.00005, zscore=2.0)
        dec = svc.infer(snap)
        assert dec.action == Action.NO_TRADE
        assert "no_signal" in dec.reason

    def test_zscore_too_low(self) -> None:
        svc = _make_service()
        snap = _make_snap(funding_rate=0.0002, zscore=0.5)
        dec = svc.infer(snap)
        assert dec.action == Action.NO_TRADE

    def test_both_below_threshold(self) -> None:
        svc = _make_service()
        snap = _make_snap(funding_rate=0.00001, zscore=0.1)
        dec = svc.infer(snap)
        assert dec.action == Action.NO_TRADE

    def test_no_trade_has_zero_notional(self) -> None:
        svc = _make_service()
        snap = _make_snap(funding_rate=0.00001, zscore=0.1)
        dec = svc.infer(snap)
        assert dec.notional_usd == 0.0


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------


class TestEnter:
    def test_valid_signal_enters(self) -> None:
        svc = _make_service()
        snap = _make_snap(funding_rate=0.0002, zscore=2.0)
        dec = svc.infer(snap)
        assert dec.action == Action.ENTER

    def test_enter_positive_notional(self) -> None:
        svc = _make_service()
        snap = _make_snap()
        dec = svc.infer(snap)
        assert dec.notional_usd > 0

    def test_enter_notional_capped(self) -> None:
        svc = _make_service(equity=10_000.0)
        snap = _make_snap()
        dec = svc.infer(snap)
        assert dec.notional_usd <= 10_000.0 * 0.40

    def test_enter_positive_expected_edge(self) -> None:
        svc = _make_service()
        snap = _make_snap(funding_rate=0.0002, zscore=2.0)
        dec = svc.infer(snap)
        assert dec.expected_edge_bps > 0

    def test_open_symbols_updated(self) -> None:
        svc = _make_service()
        snap = _make_snap()
        svc.infer(snap)
        assert SYMBOL in svc.open_symbols


# ---------------------------------------------------------------------------
# Hold
# ---------------------------------------------------------------------------


class TestHold:
    def test_hold_after_entry(self) -> None:
        svc = _make_service()
        svc.infer(_make_snap())  # ENTER

        from datetime import timedelta
        snap2 = BarSnapshot(
            symbol=SYMBOL,
            ts=BASE_TS + timedelta(days=1),
            spot_price=50_000.0,
            perp_price=50_000.0,
            funding_rate_8h=0.0002,
            funding_zscore_30d=2.0,
            basis_bps=0.0,
        )
        dec2 = svc.infer(snap2)
        assert dec2.action == Action.HOLD

    def test_hold_preserves_open_symbol(self) -> None:
        svc = _make_service()
        svc.infer(_make_snap())
        from datetime import timedelta
        svc.infer(BarSnapshot(
            symbol=SYMBOL,
            ts=BASE_TS + timedelta(days=1),
            spot_price=50_000.0,
            perp_price=50_000.0,
            funding_rate_8h=0.0002,
            funding_zscore_30d=2.0,
        ))
        assert SYMBOL in svc.open_symbols


# ---------------------------------------------------------------------------
# Exit
# ---------------------------------------------------------------------------


class TestExit:
    def test_negative_funding_triggers_exit(self) -> None:
        svc = _make_service()
        svc.infer(_make_snap())  # ENTER

        from datetime import timedelta
        snap_exit = BarSnapshot(
            symbol=SYMBOL,
            ts=BASE_TS + timedelta(days=1),
            spot_price=50_000.0,
            perp_price=50_000.0,
            funding_rate_8h=-0.0001,  # negative → exit
            funding_zscore_30d=2.0,
        )
        dec = svc.infer(snap_exit)
        assert dec.action == Action.EXIT

    def test_exit_removes_from_open_symbols(self) -> None:
        svc = _make_service()
        svc.infer(_make_snap())
        from datetime import timedelta
        svc.infer(BarSnapshot(
            symbol=SYMBOL,
            ts=BASE_TS + timedelta(days=1),
            spot_price=50_000.0,
            perp_price=50_000.0,
            funding_rate_8h=-0.001,
            funding_zscore_30d=2.0,
        ))
        assert SYMBOL not in svc.open_symbols


# ---------------------------------------------------------------------------
# Overlay / halt
# ---------------------------------------------------------------------------


class TestOverlayRejection:
    def test_basis_too_wide_rejected(self) -> None:
        svc = _make_service()
        snap = _make_snap(basis_bps=30.0)  # > 25 bps threshold
        dec = svc.infer(snap)
        assert dec.action == Action.NO_TRADE
        assert "overlay" in dec.reason

    def test_daily_dd_triggers_halt(self) -> None:
        svc = _make_service(equity=10_000.0)
        svc._equity_yesterday = 10_600.0  # simulate 6% daily loss
        snap = _make_snap()
        dec = svc.infer(snap)
        assert dec.action in (Action.HALT, Action.NO_TRADE)

    def test_max_pairs_respected(self) -> None:
        svc = _make_service(equity=20_000.0)
        # Force two open pairs
        svc._days_in_position["BTC/USDT"] = 1
        svc._deployed_notional["BTC/USDT"] = 4_000.0
        svc._days_in_position["ETH/USDT"] = 1
        svc._deployed_notional["ETH/USDT"] = 4_000.0

        snap = BarSnapshot(
            symbol="SOL/USDT",
            ts=BASE_TS,
            spot_price=100.0,
            perp_price=100.0,
            funding_rate_8h=0.0002,
            funding_zscore_30d=2.0,
        )
        dec = svc.infer(snap)
        assert dec.action == Action.NO_TRADE


# ---------------------------------------------------------------------------
# Equity update
# ---------------------------------------------------------------------------


class TestEquityUpdate:
    def test_equity_updates(self) -> None:
        svc = _make_service(equity=10_000.0)
        svc.update_equity(10_500.0)
        assert svc.equity == 10_500.0

    def test_peak_equity_tracked(self) -> None:
        svc = _make_service(equity=10_000.0)
        svc.update_equity(12_000.0)
        svc.update_equity(11_000.0)
        assert svc._peak_equity == 12_000.0
