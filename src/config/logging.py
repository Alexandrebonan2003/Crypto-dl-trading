"""Loguru logging configuration."""

import sys

from loguru import logger

from src.config.paths import PATHS


def setup_logging(level: str = "INFO") -> None:
    """Configure loguru: stdout sink + rotating file in PATHS.LOGS.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    _fmt = "{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{line} — {message}"
    logger.remove()
    logger.add(sys.stdout, level=level, colorize=True, format=_fmt)
    PATHS.LOGS.mkdir(parents=True, exist_ok=True)
    logger.add(
        PATHS.LOGS / "crypto_dl_{time:YYYY-MM-DD}.log",
        level=level,
        rotation="1 day",
        retention="30 days",
        compression="gz",
        format=_fmt,
    )
