"""Delta-neutral pair manager: short perp + long spot.

The pair captures funding rate income with approximately zero net price exposure.
Since short-perp PnL ≈ –long-spot PnL (perp ≈ spot), the dominant P&L driver is
the funding collected while in position.

Cost accounting per round trip:
    spot_entry_fee  = notional × spot_taker_fee_bps / 10_000
    perp_entry_fee  = notional × perp_taker_fee_bps / 10_000
    spot_exit_fee   = same
    perp_exit_fee   = same
    slippage (×4 legs) = notional × slippage_bps / 10_000 each

Total round-trip friction ≈ 2 × (spot_taker + perp_taker + 2 × slip) × notional
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PerpSpotPairConfig:
    """Cost and risk parameters for a delta-neutral pair.

    Args:
        spot_taker_fee_bps: Spot market taker fee (Binance default: 7.5 bps).
        perp_taker_fee_bps: Perp market taker fee (Binance USDT-M: 4.0 bps).
        slippage_bps: One-way slippage estimate per leg (2 bps conservative).
        basis_divergence_threshold: Max |perp/spot − 1| before forced exit.
    """

    spot_taker_fee_bps: float = 7.5
    perp_taker_fee_bps: float = 4.0
    slippage_bps: float = 2.0
    basis_divergence_threshold: float = 0.01


@dataclass
class PerpSpotPairState:
    """Mutable state of one open delta-neutral pair."""

    symbol: str
    entry_spot_price: float
    entry_perp_price: float
    notional_usd: float
    days_held: int = 0
    funding_collected: float = 0.0
    entry_cost: float = 0.0
    n_positive_funding_days: int = 0
    daily_funding_log: list[float] = field(default_factory=list)


@dataclass
class PairPnL:
    """Full PnL breakdown for a closed pair.

    Attributes:
        spot_pnl: Price appreciation on the long spot leg (USD).
        perp_pnl: Price appreciation on the short perp leg (USD, negative if price rises).
        funding_income: Total funding collected over the hold period (USD).
        entry_cost: Fees + slippage paid at open (USD).
        exit_cost: Fees + slippage paid at close (USD).
        net_pnl: spot_pnl + perp_pnl + funding_income − entry_cost − exit_cost.
        hold_days: Calendar days in position.
        funding_was_positive: True if net funding collected > 0.
        n_positive_funding_days: Days when daily funding income was positive.
    """

    spot_pnl: float
    perp_pnl: float
    funding_income: float
    entry_cost: float
    exit_cost: float
    net_pnl: float
    hold_days: int
    funding_was_positive: bool
    n_positive_funding_days: int


class PerpSpotPair:
    """Manages one delta-neutral pair: long spot + short perp.

    Usage::

        pair = PerpSpotPair()
        cost = pair.open("BTC/USDT", notional_usd=5000.0, entry_spot_price=50000.0)
        income = pair.collect_funding(daily_rate=0.0003)  # one day
        result = pair.close(exit_spot_price=51000.0)

    Args:
        config: Cost configuration.  Defaults to Binance taker fees + 2 bps slip.
    """

    def __init__(self, config: PerpSpotPairConfig | None = None) -> None:
        self.config = config or PerpSpotPairConfig()
        self._state: PerpSpotPairState | None = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_open(self) -> bool:
        """True if a position is currently open."""
        return self._state is not None

    @property
    def days_held(self) -> int:
        """Days elapsed since entry (0 if not in position)."""
        return self._state.days_held if self._state else 0

    @property
    def symbol(self) -> str | None:
        """Symbol of the open position, or None."""
        return self._state.symbol if self._state else None

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def open(
        self,
        symbol: str,
        notional_usd: float,
        entry_spot_price: float,
        entry_perp_price: float | None = None,
    ) -> float:
        """Open the delta-neutral pair position.

        Args:
            symbol: Asset symbol.
            notional_usd: Notional size for *each* leg (USD).  Both legs are
                sized equally to maintain delta neutrality.
            entry_spot_price: Spot execution price.
            entry_perp_price: Perp execution price (defaults to spot if None).

        Returns:
            Total entry cost (fees + slippage, USD).

        Raises:
            ValueError: If a position is already open for this instance.
        """
        if self._state is not None:
            raise ValueError(f"Pair already open for {self._state.symbol}")

        cfg = self.config
        perp_px = entry_perp_price if entry_perp_price is not None else entry_spot_price

        spot_fee = notional_usd * cfg.spot_taker_fee_bps / 10_000
        perp_fee = notional_usd * cfg.perp_taker_fee_bps / 10_000
        # slippage on both legs at open
        slip = notional_usd * cfg.slippage_bps / 10_000 * 2
        entry_cost = spot_fee + perp_fee + slip

        self._state = PerpSpotPairState(
            symbol=symbol,
            entry_spot_price=entry_spot_price,
            entry_perp_price=perp_px,
            notional_usd=notional_usd,
            entry_cost=entry_cost,
        )
        return entry_cost

    def collect_funding(self, daily_rate_sum: float) -> float:
        """Collect one day of funding income.

        ``daily_rate_sum`` is the sum of the three 8h funding rates for that day.
        Short perp *receives* positive funding (when longs are over-leveraged).

        Args:
            daily_rate_sum: Sum of up to 3 × 8h funding rates for the day.

        Returns:
            Funding income in USD (positive = received).

        Raises:
            ValueError: If no position is open.
        """
        if self._state is None:
            raise ValueError("No open position to collect funding for")

        income = daily_rate_sum * self._state.notional_usd
        self._state.funding_collected += income
        self._state.days_held += 1
        self._state.daily_funding_log.append(income)
        if income > 0:
            self._state.n_positive_funding_days += 1
        return income

    def check_basis_divergence(
        self,
        spot_price: float,
        perp_price: float,
    ) -> bool:
        """Return True if basis |perp/spot − 1| exceeds the configured threshold.

        A large basis means the delta-neutral assumption breaks down: the pair
        no longer cancels price exposure cleanly.

        Args:
            spot_price: Current spot price.
            perp_price: Current perp mark price.

        Returns:
            True if divergence detected.
        """
        if spot_price <= 0:
            return False
        return abs(perp_price / spot_price - 1.0) > self.config.basis_divergence_threshold

    def close(
        self,
        exit_spot_price: float,
        exit_perp_price: float | None = None,
    ) -> PairPnL:
        """Close the pair position and compute PnL.

        Args:
            exit_spot_price: Spot execution price at close.
            exit_perp_price: Perp execution price (defaults to spot if None).

        Returns:
            :class:`PairPnL` with full breakdown.

        Raises:
            ValueError: If no position is open.
        """
        if self._state is None:
            raise ValueError("No open position to close")

        cfg = self.config
        s = self._state
        perp_exit = exit_perp_price if exit_perp_price is not None else exit_spot_price

        # Spot leg: long — benefits from price rise
        qty_spot = s.notional_usd / s.entry_spot_price
        spot_pnl = (exit_spot_price - s.entry_spot_price) * qty_spot

        # Perp leg: short — suffers from price rise
        qty_perp = s.notional_usd / s.entry_perp_price
        perp_pnl = -(perp_exit - s.entry_perp_price) * qty_perp

        # Exit costs (same structure as entry)
        spot_fee = s.notional_usd * cfg.spot_taker_fee_bps / 10_000
        perp_fee = s.notional_usd * cfg.perp_taker_fee_bps / 10_000
        slip = s.notional_usd * cfg.slippage_bps / 10_000 * 2
        exit_cost = spot_fee + perp_fee + slip

        net = spot_pnl + perp_pnl + s.funding_collected - s.entry_cost - exit_cost

        result = PairPnL(
            spot_pnl=spot_pnl,
            perp_pnl=perp_pnl,
            funding_income=s.funding_collected,
            entry_cost=s.entry_cost,
            exit_cost=exit_cost,
            net_pnl=net,
            hold_days=s.days_held,
            funding_was_positive=s.funding_collected > 0,
            n_positive_funding_days=s.n_positive_funding_days,
        )
        self._state = None
        return result
