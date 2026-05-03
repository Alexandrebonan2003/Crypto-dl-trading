"""Project-wide constants and enums."""

from enum import StrEnum


class Symbol(StrEnum):
    """Supported trading pairs."""

    BTC_USDT = "BTC/USDT"
    ETH_USDT = "ETH/USDT"
    SOL_USDT = "SOL/USDT"
    BNB_USDT = "BNB/USDT"
    AVAX_USDT = "AVAX/USDT"


class Timeframe(StrEnum):
    """Supported OHLCV timeframes."""

    H1 = "1h"
    H4 = "4h"
    D1 = "1d"


class Exchange(StrEnum):
    """Supported exchanges."""

    BINANCE = "binance"


HORIZON_24H: int = 24
HORIZON_72H: int = 72
DEFAULT_SEED: int = 42
