"""Domain exceptions for the data layer."""


class DataIntegrityError(Exception):
    """Raised when fetched OHLCV data fails invariant checks."""


class DataNotFoundError(Exception):
    """Raised when requested data cannot be found on disk or via the exchange."""
