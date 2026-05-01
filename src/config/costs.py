"""Trading cost constants and loader."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TradingCosts:
    """Default trading cost model for Binance futures (basis points)."""

    taker_fee_bps: float = 7.5
    maker_fee_bps: float = 2.0
    slippage_bps_min: float = 2.0
    funding_rate_default: float = 0.0001


DEFAULT_COSTS = TradingCosts()


def load_costs_from_yaml(path: Path) -> TradingCosts:
    """Load a TradingCosts instance from a YAML file.

    Args:
        path: Path to the YAML file. Expected keys match TradingCosts fields.

    Returns:
        A TradingCosts instance populated from the file.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If required keys are missing.
    """
    with path.open("r") as fh:
        data = yaml.safe_load(fh)
    return TradingCosts(
        taker_fee_bps=float(data.get("taker_fee_bps", DEFAULT_COSTS.taker_fee_bps)),
        maker_fee_bps=float(data.get("maker_fee_bps", DEFAULT_COSTS.maker_fee_bps)),
        slippage_bps_min=float(data.get("slippage_bps_min", DEFAULT_COSTS.slippage_bps_min)),
        funding_rate_default=float(
            data.get("funding_rate_default", DEFAULT_COSTS.funding_rate_default)
        ),
    )
