"""Extended perpetual futures cost model for V2.

Covers four cost sources:
1. Taker / maker fees (both legs of a round-trip).
2. Bid-ask spread slippage (volatility-aware).
3. Funding rate (8-hour payments, prorated to the holding period).
4. Borrow cost for short spot hedges (optional, zero for pure perp).

All amounts are in basis points (bps) unless otherwise noted.
``1 bps = 0.01%``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import polars as pl
from loguru import logger

# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerpCostConfig:
    """Full cost configuration for a perpetual-futures strategy.

    Args:
        taker_fee_bps: Taker fee in bps (default 7.5 bps = 0.075%).
        maker_fee_bps: Maker fee in bps (default 2.0 bps = 0.02%).
        slippage_bps_min: Minimum slippage applied on each fill (bps).
        slippage_k_vol: Multiplier on realised-vol ATR-bps for variable
            slippage. Total slippage = min + k_vol * atr_bps.
        funding_rate_8h: Default funding rate per 8-hour period (fraction,
            e.g. 0.0001 = 0.01%).  Used when live rates are unavailable.
        funding_periods_per_day: Number of funding settlements per day
            (3 for most Binance perps: 00:00, 08:00, 16:00 UTC).
        borrow_rate_annual_bps: Annual borrow rate for short-spot hedges.
            Zero for long-only or pure-perp strategies.
        entry_order_type: ``"taker"`` or ``"maker"`` for entry fills.
        exit_order_type: ``"taker"`` or ``"maker"`` for exit fills.
    """

    taker_fee_bps: float = 7.5
    maker_fee_bps: float = 2.0
    slippage_bps_min: float = 2.0
    slippage_k_vol: float = 0.5
    funding_rate_8h: float = 0.0001
    funding_periods_per_day: int = 3
    borrow_rate_annual_bps: float = 0.0
    entry_order_type: Literal["taker", "maker"] = "taker"
    exit_order_type: Literal["taker", "maker"] = "taker"


# Sensible presets --------------------------------------------------------

#: D1 directional strategy: both legs taker, realistic slippage.
D1_DIRECTIONAL_COSTS = PerpCostConfig(
    taker_fee_bps=7.5,
    maker_fee_bps=2.0,
    slippage_bps_min=2.0,
    slippage_k_vol=0.3,
    funding_rate_8h=0.0001,
    entry_order_type="taker",
    exit_order_type="taker",
)

#: D1 limit-order strategy: both legs maker (optimistic).
D1_MAKER_COSTS = PerpCostConfig(
    taker_fee_bps=7.5,
    maker_fee_bps=2.0,
    slippage_bps_min=1.0,
    slippage_k_vol=0.1,
    funding_rate_8h=0.0001,
    entry_order_type="maker",
    exit_order_type="maker",
)

#: Stress scenario: fees × 1.5, slippage × 2.
D1_STRESS_COSTS = PerpCostConfig(
    taker_fee_bps=11.25,
    maker_fee_bps=3.0,
    slippage_bps_min=4.0,
    slippage_k_vol=1.0,
    funding_rate_8h=0.0003,
    entry_order_type="taker",
    exit_order_type="taker",
)


# ---------------------------------------------------------------------------
# Core cost functions
# ---------------------------------------------------------------------------


def fee_bps(config: PerpCostConfig, side: Literal["entry", "exit"]) -> float:
    """Return the fee in bps for one fill.

    Args:
        config: Cost configuration.
        side: Whether this is an entry or exit fill.

    Returns:
        Fee in basis points.
    """
    order_type = config.entry_order_type if side == "entry" else config.exit_order_type
    return config.taker_fee_bps if order_type == "taker" else config.maker_fee_bps


def slippage_bps(config: PerpCostConfig, bar_atr_pct: float | None = None) -> float:
    """Return slippage in bps for one fill.

    Args:
        config: Cost configuration.
        bar_atr_pct: ATR as a fraction of price (e.g. 0.02 = 2%).  When
            provided the variable component ``k_vol * atr_bps`` is added.

    Returns:
        Slippage in basis points (always non-negative).
    """
    base = config.slippage_bps_min
    if bar_atr_pct is not None:
        base += config.slippage_k_vol * bar_atr_pct * 10_000
    return max(base, 0.0)


def round_trip_cost_bps(
    config: PerpCostConfig,
    bar_atr_pct: float | None = None,
    holding_days: float = 1.0,
) -> float:
    """Total round-trip cost in bps: fees + slippage + funding.

    Args:
        config: Cost configuration.
        bar_atr_pct: ATR fraction for variable slippage calculation.
        holding_days: Expected holding period in days (used to prorate
            funding).

    Returns:
        Total cost in basis points for a single round-trip trade.
    """
    entry_fee = fee_bps(config, "entry")
    exit_fee = fee_bps(config, "exit")
    entry_slip = slippage_bps(config, bar_atr_pct)
    exit_slip = slippage_bps(config, bar_atr_pct)

    # Funding: paid config.funding_periods_per_day times per day.
    funding_periods = holding_days * config.funding_periods_per_day
    funding_total_bps = config.funding_rate_8h * funding_periods * 10_000

    total = entry_fee + exit_fee + entry_slip + exit_slip + funding_total_bps
    return total


# ---------------------------------------------------------------------------
# Stress-test helper
# ---------------------------------------------------------------------------


@dataclass
class StressScenario:
    """A named stress-test configuration."""

    name: str
    config: PerpCostConfig
    description: str = ""


STRESS_SCENARIOS: list[StressScenario] = [
    StressScenario(
        name="baseline",
        config=D1_DIRECTIONAL_COSTS,
        description="Normal market conditions — taker both legs",
    ),
    StressScenario(
        name="fees_x1_5",
        config=PerpCostConfig(
            taker_fee_bps=11.25,
            slippage_bps_min=2.0,
            funding_rate_8h=0.0001,
        ),
        description="Exchange fee increase (VIP tier loss)",
    ),
    StressScenario(
        name="slippage_x2",
        config=PerpCostConfig(
            taker_fee_bps=7.5,
            slippage_bps_min=4.0,
            slippage_k_vol=1.0,
            funding_rate_8h=0.0001,
        ),
        description="High volatility / thin order-book slippage",
    ),
    StressScenario(
        name="funding_extreme",
        config=PerpCostConfig(
            taker_fee_bps=7.5,
            slippage_bps_min=2.0,
            funding_rate_8h=0.001,  # 10× normal — seen in bull runs
        ),
        description="Extreme funding (e.g. May 2021 bull euphoria)",
    ),
    StressScenario(
        name="combo_stress",
        config=D1_STRESS_COSTS,
        description="Combined stress: fees × 1.5, slippage × 2, funding × 3",
    ),
]


def compute_stress_table(
    holding_days: float = 2.0,
    bar_atr_pct: float = 0.03,
) -> pl.DataFrame:
    """Compute a summary cost table across all stress scenarios.

    Args:
        holding_days: Assumed holding period in days.
        bar_atr_pct: ATR fraction for variable slippage.

    Returns:
        Polars DataFrame with columns:
        ``scenario, total_bps, entry_fee_bps, exit_fee_bps,
        entry_slip_bps, exit_slip_bps, funding_bps``.
    """
    rows = []
    for s in STRESS_SCENARIOS:
        cfg = s.config
        e_fee = fee_bps(cfg, "entry")
        x_fee = fee_bps(cfg, "exit")
        e_slip = slippage_bps(cfg, bar_atr_pct)
        x_slip = slippage_bps(cfg, bar_atr_pct)
        fund = cfg.funding_rate_8h * holding_days * cfg.funding_periods_per_day * 10_000
        total = e_fee + x_fee + e_slip + x_slip + fund
        rows.append(
            {
                "scenario": s.name,
                "description": s.description,
                "total_bps": round(total, 2),
                "entry_fee_bps": round(e_fee, 2),
                "exit_fee_bps": round(x_fee, 2),
                "entry_slip_bps": round(e_slip, 2),
                "exit_slip_bps": round(x_slip, 2),
                "funding_bps": round(fund, 2),
            }
        )
        logger.debug(
            "Stress [{}]: total {:.1f} bps (fees={:.1f}, slip={:.1f}, fund={:.1f})",
            s.name,
            total,
            e_fee + x_fee,
            e_slip + x_slip,
            fund,
        )
    return pl.DataFrame(rows)
