"""Telegram alerter for the V2-P7 monitoring layer.

Alerts are **disabled by default** when ``telegram_bot_token`` is empty in
settings / environment.  All public methods are safe no-ops when disabled —
they log at DEBUG level and return ``False`` instead of raising.

Configuration
-------------
Set the following environment variables or add them to ``.env``:

.. code-block:: ini

    TELEGRAM_BOT_TOKEN=<your-bot-token>
    TELEGRAM_CHAT_ID=<your-chat-id>

When both are set, alerts are enabled automatically.

Deduplication
-------------
The alerter suppresses repeated messages of the same *type* within a
configurable cooldown window (default 1 hour) to avoid flooding the channel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from loguru import logger

from src.monitoring.drift import DriftReport

_TELEGRAM_API_BASE = "https://api.telegram.org/bot{token}/sendMessage"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class AlertConfig:
    """Configuration for the Telegram alerter.

    Args:
        token: Telegram bot API token.  Empty string → alerter disabled.
        chat_id: Target chat ID.  Empty string → alerter disabled.
        cooldown_minutes: Minimum minutes between repeated alerts of same type.
        timeout_seconds: HTTP request timeout for Telegram API calls.
    """

    token: str
    chat_id: str
    cooldown_minutes: int = 60
    timeout_seconds: float = 10.0

    @property
    def enabled(self) -> bool:
        """True only when both token and chat_id are non-empty."""
        return bool(self.token and self.chat_id)

    @classmethod
    def from_settings(cls) -> AlertConfig:
        """Build config from application settings (reads .env automatically).

        Returns:
            :class:`AlertConfig` with values from environment.  Alerter is
            disabled when either ``TELEGRAM_BOT_TOKEN`` or ``TELEGRAM_CHAT_ID``
            is missing.
        """
        from src.config.settings import Settings  # local import avoids circular dep

        s = Settings()
        return cls(token=s.telegram_bot_token, chat_id=s.telegram_chat_id)


# ---------------------------------------------------------------------------
# Alerter
# ---------------------------------------------------------------------------


class TelegramAlerter:
    """Send monitoring alerts to a Telegram chat via the Bot API.

    The alerter uses ``httpx`` (already a project dependency) rather than
    adding ``python-telegram-bot`` as a new dependency.

    Args:
        config: :class:`AlertConfig` controlling token, chat ID, and cooldown.
    """

    def __init__(self, config: AlertConfig) -> None:
        self._config = config
        self._last_sent: dict[str, datetime] = field(default_factory=dict)  # type: ignore[assignment]
        self._last_sent = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cooldown_ok(self, alert_type: str) -> bool:
        """Return True if cooldown has elapsed since last alert of this type."""
        last = self._last_sent.get(alert_type)
        if last is None:
            return True
        return datetime.now(UTC) - last >= timedelta(minutes=self._config.cooldown_minutes)

    def _send(self, alert_type: str, message: str) -> bool:
        """Send a Telegram message.  Returns True on success.

        Args:
            alert_type: Logical alert type for deduplication (e.g. ``"drawdown"``).
            message: Plain-text message body.

        Returns:
            ``True`` if message was sent, ``False`` if disabled, rate-limited, or failed.
        """
        if not self._config.enabled:
            logger.debug("Telegram alerter disabled — skipping '{}'", alert_type)
            return False

        if not self._cooldown_ok(alert_type):
            logger.debug("Alert '{}' suppressed (cooldown active)", alert_type)
            return False

        url = _TELEGRAM_API_BASE.format(token=self._config.token)
        payload: dict[str, Any] = {
            "chat_id": self._config.chat_id,
            "text": message,
            "parse_mode": "HTML",
        }
        try:
            resp = httpx.post(url, json=payload, timeout=self._config.timeout_seconds)
            resp.raise_for_status()
            self._last_sent[alert_type] = datetime.now(UTC)
            logger.info("Alert '{}' sent to Telegram", alert_type)
            return True
        except Exception as exc:
            logger.warning("Telegram alert '{}' failed: {}", alert_type, exc)
            return False

    # ------------------------------------------------------------------
    # Public alert methods
    # ------------------------------------------------------------------

    def alert_new_trade(
        self,
        symbol: str,
        action: str,
        net_pnl: float | None = None,
    ) -> bool:
        """Alert when a trade is entered or exited.

        Args:
            symbol: Asset identifier (e.g. ``"BTC/USDT"``).
            action: ``"ENTER"`` or ``"EXIT"``.
            net_pnl: Net PnL of the closed trade (USD); ``None`` for entries.

        Returns:
            ``True`` if message was sent.
        """
        pnl_str = f" | Net PnL: <b>{net_pnl:+.2f} USD</b>" if net_pnl is not None else ""
        msg = (
            f"📊 <b>[Paper Trading]</b> {action} — {symbol}{pnl_str}\n"
            f"<i>{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        return self._send(f"trade_{symbol}_{action}", msg)

    def alert_drawdown(
        self,
        equity: float,
        peak_equity: float,
        dd_pct: float,
    ) -> bool:
        """Alert when drawdown crosses a significant threshold.

        Args:
            equity: Current equity (USD).
            peak_equity: Peak equity since start (USD).
            dd_pct: Drawdown percentage (e.g. 0.05 for 5%).

        Returns:
            ``True`` if message was sent.
        """
        msg = (
            f"⚠️ <b>[Paper Trading] Drawdown Alert</b>\n"
            f"Current equity: {equity:.2f} USD\n"
            f"Peak equity: {peak_equity:.2f} USD\n"
            f"Drawdown: <b>{dd_pct:.1%}</b>\n"
            f"<i>{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        return self._send("drawdown", msg)

    def alert_drift(self, report: DriftReport) -> bool:
        """Alert when distribution drift is detected.

        Args:
            report: :class:`~src.monitoring.drift.DriftReport` from ``run_drift_checks``.

        Returns:
            ``True`` if message was sent.
        """
        if not report.has_drift:
            return False
        drifted = [c.metric for c in report.checks if not c.passed and c.ref_n > 0]
        msg = (
            f"🔍 <b>[Paper Trading] Drift Detected</b>\n"
            f"Metrics with drift: {', '.join(drifted)}\n"
            f"<i>{report.ts[:19]} UTC</i>"
        )
        return self._send("drift", msg)

    def alert_reconciliation_fail(self, status: str, detail: str) -> bool:
        """Alert when daily reconciliation fails or warns.

        Args:
            status: ``"WARN"`` or ``"FAIL"``.
            detail: Short description of the issue.

        Returns:
            ``True`` if message was sent.
        """
        emoji = "❌" if status == "FAIL" else "⚠️"
        msg = (
            f"{emoji} <b>[Paper Trading] Reconciliation {status}</b>\n"
            f"{detail}\n"
            f"<i>{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        return self._send(f"reconciliation_{status}", msg)
