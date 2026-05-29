"""Unit tests for src/monitoring/alerts.py.

All tests run without any real Telegram API calls.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.monitoring.alerts import AlertConfig, TelegramAlerter
from src.monitoring.drift import DriftCheck, DriftReport

# ---------------------------------------------------------------------------
# AlertConfig
# ---------------------------------------------------------------------------


def test_alert_config_disabled_when_token_empty() -> None:
    config = AlertConfig(token="", chat_id="123")
    assert config.enabled is False


def test_alert_config_disabled_when_chat_id_empty() -> None:
    config = AlertConfig(token="abc:TOKEN", chat_id="")
    assert config.enabled is False


def test_alert_config_enabled_when_both_set() -> None:
    config = AlertConfig(token="abc:TOKEN", chat_id="123456")
    assert config.enabled is True


def test_alert_config_from_settings_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    config = AlertConfig.from_settings()
    assert config.enabled is False


# ---------------------------------------------------------------------------
# TelegramAlerter — disabled mode
# ---------------------------------------------------------------------------


@pytest.fixture()
def disabled_alerter() -> TelegramAlerter:
    return TelegramAlerter(AlertConfig(token="", chat_id=""))


def test_alert_new_trade_disabled_returns_false(disabled_alerter: TelegramAlerter) -> None:
    result = disabled_alerter.alert_new_trade("BTC/USDT", "ENTER")
    assert result is False


def test_alert_drawdown_disabled_returns_false(disabled_alerter: TelegramAlerter) -> None:
    result = disabled_alerter.alert_drawdown(9500.0, 10000.0, 0.05)
    assert result is False


def test_alert_drift_no_drift_returns_false(disabled_alerter: TelegramAlerter) -> None:
    report = DriftReport(ts="2024-01-01T00:00:00+00:00", has_drift=False)
    result = disabled_alerter.alert_drift(report)
    assert result is False


def test_alert_reconciliation_fail_disabled_returns_false(
    disabled_alerter: TelegramAlerter,
) -> None:
    result = disabled_alerter.alert_reconciliation_fail("FAIL", "equity mismatch")
    assert result is False


# ---------------------------------------------------------------------------
# TelegramAlerter — enabled mode (mocked HTTP)
# ---------------------------------------------------------------------------


@pytest.fixture()
def enabled_alerter() -> TelegramAlerter:
    return TelegramAlerter(AlertConfig(token="fake:TOKEN", chat_id="12345", cooldown_minutes=0))


def _mock_post_ok() -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock = MagicMock(return_value=mock_resp)
    return mock


def test_alert_new_trade_calls_api(enabled_alerter: TelegramAlerter) -> None:
    with patch("httpx.post", _mock_post_ok()) as mock_post:
        result = enabled_alerter.alert_new_trade("BTC/USDT", "ENTER")
    assert result is True
    mock_post.assert_called_once()


def test_alert_new_trade_with_pnl(enabled_alerter: TelegramAlerter) -> None:
    with patch("httpx.post", _mock_post_ok()) as mock_post:
        result = enabled_alerter.alert_new_trade("ETH/USDT", "EXIT", net_pnl=42.5)
    assert result is True
    call_kwargs = mock_post.call_args[1]
    assert "42.50" in call_kwargs["json"]["text"]


def test_alert_drawdown_calls_api(enabled_alerter: TelegramAlerter) -> None:
    with patch("httpx.post", _mock_post_ok()) as mock_post:
        result = enabled_alerter.alert_drawdown(9500.0, 10000.0, 0.05)
    assert result is True
    mock_post.assert_called_once()


def test_alert_drift_only_when_has_drift(enabled_alerter: TelegramAlerter) -> None:
    report_no_drift = DriftReport(ts="2024-01-01T00:00:00+00:00", has_drift=False)
    with patch("httpx.post", _mock_post_ok()) as mock_post:
        result = enabled_alerter.alert_drift(report_no_drift)
    assert result is False
    mock_post.assert_not_called()


def test_alert_drift_sends_when_has_drift(enabled_alerter: TelegramAlerter) -> None:
    check = DriftCheck(
        metric="equity_returns", ks_stat=0.5, p_value=0.001,
        passed=False, ref_n=60, current_n=14,
    )
    report = DriftReport(ts="2024-01-01T00:00:00+00:00", checks=[check], has_drift=True)
    with patch("httpx.post", _mock_post_ok()) as mock_post:
        result = enabled_alerter.alert_drift(report)
    assert result is True
    mock_post.assert_called_once()


def test_alert_reconciliation_fail_sends(enabled_alerter: TelegramAlerter) -> None:
    with patch("httpx.post", _mock_post_ok()) as mock_post:
        result = enabled_alerter.alert_reconciliation_fail("FAIL", "equity gap 5%")
    assert result is True
    call_kwargs = mock_post.call_args[1]
    assert "FAIL" in call_kwargs["json"]["text"]


def test_alert_api_failure_returns_false(enabled_alerter: TelegramAlerter) -> None:
    with patch("httpx.post", side_effect=Exception("network error")):
        result = enabled_alerter.alert_new_trade("BTC/USDT", "ENTER")
    assert result is False


# ---------------------------------------------------------------------------
# Cooldown deduplication
# ---------------------------------------------------------------------------


def test_cooldown_suppresses_repeated_alert() -> None:
    alerter = TelegramAlerter(AlertConfig(token="fake:TOKEN", chat_id="12345",
                                          cooldown_minutes=60))
    with patch("httpx.post", _mock_post_ok()) as mock_post:
        r1 = alerter.alert_new_trade("BTC/USDT", "ENTER")
        r2 = alerter.alert_new_trade("BTC/USDT", "ENTER")  # same type, within cooldown
    assert r1 is True
    assert r2 is False
    assert mock_post.call_count == 1


def test_cooldown_allows_different_alert_types() -> None:
    alerter = TelegramAlerter(AlertConfig(token="fake:TOKEN", chat_id="12345",
                                          cooldown_minutes=60))
    with patch("httpx.post", _mock_post_ok()) as mock_post:
        r1 = alerter.alert_new_trade("BTC/USDT", "ENTER")
        r2 = alerter.alert_new_trade("ETH/USDT", "ENTER")  # different symbol → different type
    assert r1 is True
    assert r2 is True
    assert mock_post.call_count == 2
