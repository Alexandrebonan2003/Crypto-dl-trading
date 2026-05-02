"""Slippage models for the backtest engine."""

from src.backtest.orders import Order


class ConstantSlippage:
    """Constant slippage in basis points regardless of market conditions.

    Args:
        bps: Slippage in basis points (applied in the unfavorable direction).
    """

    def __init__(self, bps: float = 2.0) -> None:
        self._bps = bps

    def slippage_bps(self, bar: dict, order: Order, qty: float) -> float:
        """Return constant slippage.

        Args:
            bar: OHLCV bar dict (unused).
            order: The order (unused).
            qty: Fill quantity (unused).

        Returns:
            Constant slippage in basis points.
        """
        return self._bps


class VolatilityAwareSlippage:
    """Slippage that scales with recent volatility (ATR-based).

    slippage_bps = min_bps + k_vol * atr_bps_rolling

    where atr_bps_rolling = (high - low) / close * 10_000 (current bar's range).
    When the bar's range is not available, falls back to min_bps.

    Args:
        min_bps: Minimum slippage floor in basis points.
        k_vol: Scaling factor applied to the bar's range in bps.
    """

    def __init__(self, min_bps: float = 2.0, k_vol: float = 0.5) -> None:
        self._min_bps = min_bps
        self._k_vol = k_vol

    def slippage_bps(self, bar: dict, order: Order, qty: float) -> float:
        """Return volatility-aware slippage.

        Args:
            bar: OHLCV bar dict. Uses 'high', 'low', 'close' keys.
            order: The order (unused in this model).
            qty: Fill quantity (unused in this model).

        Returns:
            Slippage in basis points (≥ min_bps, increases with bar range).
        """
        close = bar.get("close", 0.0)
        if close <= 0:
            return self._min_bps
        bar_range_bps = (bar.get("high", close) - bar.get("low", close)) / close * 10_000
        return self._min_bps + self._k_vol * bar_range_bps
