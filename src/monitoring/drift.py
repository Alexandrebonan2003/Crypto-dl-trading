"""Drift detection for the V2-P7 paper trading monitoring layer.

Runs Kolmogorov-Smirnov tests comparing a recent window against a reference
distribution.  Checks are split into two categories:

**Portfolio drift** (``checks`` field — backward-compatible):

1. **Equity returns** — daily log-returns from ``equity.jsonl``.
2. **Daily funding accrual** — ``daily_funding`` column from ``equity.jsonl``.

**Market / input drift** (``market_checks`` field):

3. **Funding rate proxy** — ``daily_funding / deployed_usd`` when deployed > $100.
   Detects shifts in the raw funding environment independent of position sizing.

These signals are the economically relevant outputs of the P3c rule-based strategy.
No ML feature store is present in the paper pipeline, so drift is measured on the
strategy's observable inputs/outputs rather than model features.

Usage
-----
>>> from pathlib import Path
>>> from src.monitoring.drift import run_drift_checks
>>> report = run_drift_checks(Path("data/paper"))
>>> print(report.has_drift, [c.metric for c in report.checks if not c.passed])
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import stats  # type: ignore[import]

MonitorStatus = Literal["OK", "WARN", "ALERT", "SKIPPED"]

_P_WARN = 0.05   # p < 0.05 → WARN
_P_ALERT = 0.01  # p < 0.01 → ALERT

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class DriftCheck:
    """Result of a single KS drift check.

    Args:
        metric: Name of the measured quantity (e.g. ``"equity_returns"``).
        ks_stat: Kolmogorov-Smirnov statistic D (0–1).
        p_value: Two-sided p-value of the KS test.
        passed: ``True`` if no significant drift (p_value >= p_threshold).
        ref_n: Number of samples in the reference window.
        current_n: Number of samples in the current window.
        detail: Human-readable description.
        drift_type: ``"portfolio"`` for strategy output checks, ``"market"`` for
            input/environment checks.
        monitor_status: Structured severity level — OK / WARN / ALERT / SKIPPED.
        business_reason: One-line economic interpretation of this check's purpose.
    """

    metric: str
    ks_stat: float
    p_value: float
    passed: bool
    ref_n: int = 0
    current_n: int = 0
    detail: str = ""
    drift_type: str = "portfolio"
    monitor_status: MonitorStatus = "SKIPPED"
    business_reason: str = ""


@dataclass
class DriftReport:
    """Aggregated result of all drift checks for one session.

    Args:
        ts: Report timestamp (UTC ISO string).
        checks: Portfolio drift check results (equity returns + funding accrual).
            Length is always 2 for backward compatibility.
        market_checks: Market / input drift checks (funding rate proxy).
        has_drift: ``True`` if any portfolio check failed.
        p_threshold: Significance level used for portfolio checks.
    """

    ts: str
    checks: list[DriftCheck] = field(default_factory=list)
    market_checks: list[DriftCheck] = field(default_factory=list)
    has_drift: bool = False
    p_threshold: float = 0.01

    @property
    def portfolio_status(self) -> MonitorStatus:
        """Worst portfolio drift status across portfolio checks."""
        return _worst_status([c.monitor_status for c in self.checks])

    @property
    def market_status(self) -> MonitorStatus:
        """Worst market drift status across market checks."""
        return _worst_status([c.monitor_status for c in self.market_checks])

    @property
    def global_status(self) -> MonitorStatus:
        """Worst status across all checks (portfolio + market)."""
        all_statuses = [c.monitor_status for c in self.checks + self.market_checks]
        return _worst_status(all_statuses)


# ---------------------------------------------------------------------------
# Status helpers
# ---------------------------------------------------------------------------


def _p_to_monitor_status(p_value: float, ref_n: int) -> MonitorStatus:
    """Map a KS p-value to a structured monitor status.

    Args:
        p_value: KS test p-value.
        ref_n: Reference window size; 0 means insufficient data (SKIPPED).

    Returns:
        ``"SKIPPED"`` if ref_n == 0, ``"ALERT"`` if p < 0.01, ``"WARN"`` if
        p < 0.05, otherwise ``"OK"``.
    """
    if ref_n == 0:
        return "SKIPPED"
    if p_value < _P_ALERT:
        return "ALERT"
    if p_value < _P_WARN:
        return "WARN"
    return "OK"


def _worst_status(statuses: list[MonitorStatus]) -> MonitorStatus:
    """Return the most severe status in the list.

    Severity order: ALERT > WARN > OK > SKIPPED.
    """
    if not statuses:
        return "SKIPPED"
    if "ALERT" in statuses:
        return "ALERT"
    if "WARN" in statuses:
        return "WARN"
    if all(s == "SKIPPED" for s in statuses):
        return "SKIPPED"
    return "OK"


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def _load_equity_rows(equity_jsonl: Path) -> list[dict]:
    """Return parsed rows from equity.jsonl, oldest first."""
    if not equity_jsonl.exists():
        return []
    rows: list[dict] = []
    with open(equity_jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _equity_log_returns(rows: list[dict]) -> np.ndarray:
    """Compute daily log-returns from equity rows."""
    equities = np.array([r["equity"] for r in rows], dtype=float)
    if len(equities) < 2:
        return np.array([], dtype=float)
    return np.diff(np.log(np.maximum(equities, 1e-9)))


def _daily_funding(rows: list[dict]) -> np.ndarray:
    """Extract daily_funding values (USD), excluding the first row."""
    values = np.array([r.get("daily_funding", 0.0) for r in rows], dtype=float)
    return values[1:] if len(values) > 1 else np.array([], dtype=float)


def _funding_rate_proxy(rows: list[dict]) -> np.ndarray:
    """Estimate annualized funding rate as daily_funding / deployed_usd.

    Only rows where deployed_usd > $100 are included — inactive periods have no
    meaningful funding rate signal.

    Returns an empty array if fewer than 2 active rows are found.
    """
    rates = []
    for r in rows:
        deployed = float(r.get("deployed_usd", 0.0))
        if deployed > 100.0:
            daily_income = float(r.get("daily_funding", 0.0))
            rates.append(daily_income / deployed * 365.0)
    return np.array(rates, dtype=float)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def compute_equity_drift(
    equity_jsonl: Path,
    ref_days: int = 60,
    current_days: int = 14,
    p_threshold: float = 0.01,
) -> DriftCheck:
    """KS test on daily equity log-returns: reference window vs recent window.

    Args:
        equity_jsonl: Path to ``data/paper/equity.jsonl``.
        ref_days: Length of the reference window (older bars).
        current_days: Length of the current window (most recent bars).
        p_threshold: Significance level; p < threshold → drift flagged.

    Returns:
        :class:`DriftCheck` with KS statistic and pass/fail status.
    """
    rows = _load_equity_rows(equity_jsonl)
    returns = _equity_log_returns(rows)

    min_required = ref_days + current_days
    if len(returns) < min_required:
        return DriftCheck(
            metric="equity_returns",
            ks_stat=0.0,
            p_value=1.0,
            passed=True,
            ref_n=0,
            current_n=len(returns),
            detail=f"Insufficient data ({len(returns)} bars, need {min_required}) — skipped",
            drift_type="portfolio",
            monitor_status="SKIPPED",
            business_reason="Equity return distribution — detects strategy behaviour change",
        )

    ref_arr = returns[-(ref_days + current_days) : -current_days]
    cur_arr = returns[-current_days:]
    ks_stat, p_value = stats.ks_2samp(ref_arr, cur_arr)
    passed = p_value >= p_threshold
    status = _p_to_monitor_status(float(p_value), len(ref_arr))
    return DriftCheck(
        metric="equity_returns",
        ks_stat=float(ks_stat),
        p_value=float(p_value),
        passed=passed,
        ref_n=len(ref_arr),
        current_n=len(cur_arr),
        detail=(
            f"KS={ks_stat:.4f}, p={p_value:.4f} — "
            + ("NO DRIFT" if passed else f"DRIFT DETECTED (p<{p_threshold})")
        ),
        drift_type="portfolio",
        monitor_status=status,
        business_reason="Equity return distribution — detects strategy behaviour change",
    )


def compute_funding_drift(
    equity_jsonl: Path,
    ref_days: int = 60,
    current_days: int = 14,
    p_threshold: float = 0.01,
) -> DriftCheck:
    """KS test on daily funding accrual distribution: reference vs recent window.

    Args:
        equity_jsonl: Path to ``data/paper/equity.jsonl``.
        ref_days: Length of the reference window (older bars).
        current_days: Length of the current window (most recent bars).
        p_threshold: Significance level; p < threshold → drift flagged.

    Returns:
        :class:`DriftCheck` with KS statistic and pass/fail status.
    """
    rows = _load_equity_rows(equity_jsonl)
    funding = _daily_funding(rows)

    min_required = ref_days + current_days
    if len(funding) < min_required:
        return DriftCheck(
            metric="daily_funding",
            ks_stat=0.0,
            p_value=1.0,
            passed=True,
            ref_n=0,
            current_n=len(funding),
            detail=f"Insufficient data ({len(funding)} bars, need {min_required}) — skipped",
            drift_type="portfolio",
            monitor_status="SKIPPED",
            business_reason="Daily funding income (USD) — detects carry income regime shifts",
        )

    ref_arr = funding[-(ref_days + current_days) : -current_days]
    cur_arr = funding[-current_days:]
    ks_stat, p_value = stats.ks_2samp(ref_arr, cur_arr)
    passed = p_value >= p_threshold
    status = _p_to_monitor_status(float(p_value), len(ref_arr))
    return DriftCheck(
        metric="daily_funding",
        ks_stat=float(ks_stat),
        p_value=float(p_value),
        passed=passed,
        ref_n=len(ref_arr),
        current_n=len(cur_arr),
        detail=(
            f"KS={ks_stat:.4f}, p={p_value:.4f} — "
            + ("NO DRIFT" if passed else f"DRIFT DETECTED (p<{p_threshold})")
        ),
        drift_type="portfolio",
        monitor_status=status,
        business_reason="Daily funding income (USD) — detects carry income regime shifts",
    )


def compute_funding_rate_proxy_drift(
    equity_jsonl: Path,
    ref_days: int = 60,
    current_days: int = 14,
    p_threshold: float = 0.01,
) -> DriftCheck:
    """KS test on funding rate proxy (annualised daily_funding / deployed_usd).

    This market-side check detects shifts in the raw funding environment that
    are independent of position sizing.  Only active bars (deployed_usd > $100)
    contribute; inactive periods are excluded.

    Args:
        equity_jsonl: Path to ``data/paper/equity.jsonl``.
        ref_days: Reference window size in active bars.
        current_days: Current window size in active bars.
        p_threshold: Significance level; p < threshold → drift flagged.

    Returns:
        :class:`DriftCheck` with drift_type ``"market"``.
    """
    rows = _load_equity_rows(equity_jsonl)
    proxy = _funding_rate_proxy(rows)

    min_required = ref_days + current_days
    if len(proxy) < min_required:
        return DriftCheck(
            metric="funding_rate_proxy",
            ks_stat=0.0,
            p_value=1.0,
            passed=True,
            ref_n=0,
            current_n=len(proxy),
            detail=(
                f"Insufficient active bars ({len(proxy)}, need {min_required}) — skipped. "
                "Strategy must be active (deployed_usd > $100)."
            ),
            drift_type="market",
            monitor_status="SKIPPED",
            business_reason=(
                "Annualised funding rate proxy — detects shifts in the raw funding "
                "environment (market input drift, independent of sizing)"
            ),
        )

    ref_arr = proxy[-(ref_days + current_days) : -current_days]
    cur_arr = proxy[-current_days:]
    ks_stat, p_value = stats.ks_2samp(ref_arr, cur_arr)
    passed = p_value >= p_threshold
    status = _p_to_monitor_status(float(p_value), len(ref_arr))
    return DriftCheck(
        metric="funding_rate_proxy",
        ks_stat=float(ks_stat),
        p_value=float(p_value),
        passed=passed,
        ref_n=len(ref_arr),
        current_n=len(cur_arr),
        detail=(
            f"KS={ks_stat:.4f}, p={p_value:.4f} — "
            + ("NO DRIFT" if passed else f"MARKET DRIFT DETECTED (p<{p_threshold})")
        ),
        drift_type="market",
        monitor_status=status,
        business_reason=(
            "Annualised funding rate proxy — detects shifts in the raw funding "
            "environment (market input drift, independent of sizing)"
        ),
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_drift_checks(
    paper_dir: Path,
    ref_days: int = 60,
    current_days: int = 14,
    p_threshold: float = 0.01,
) -> DriftReport:
    """Run all drift checks against the paper trading session data.

    Portfolio checks (``report.checks``, always length 2):
    - equity_returns
    - daily_funding

    Market checks (``report.market_checks``):
    - funding_rate_proxy

    Args:
        paper_dir: Directory containing ``equity.jsonl``.
        ref_days: Reference window size in bars (older history).
        current_days: Current window size in bars (recent history).
        p_threshold: KS p-value threshold; drift flagged when p < threshold.

    Returns:
        :class:`DriftReport` aggregating all check results.
    """
    equity_jsonl = paper_dir / "equity.jsonl"
    ts = datetime.now(UTC).isoformat()

    checks: list[DriftCheck] = [
        compute_equity_drift(equity_jsonl, ref_days, current_days, p_threshold),
        compute_funding_drift(equity_jsonl, ref_days, current_days, p_threshold),
    ]

    market_checks: list[DriftCheck] = [
        compute_funding_rate_proxy_drift(equity_jsonl, ref_days, current_days, p_threshold),
    ]

    has_drift = any(not c.passed and c.ref_n > 0 for c in checks)
    return DriftReport(
        ts=ts,
        checks=checks,
        market_checks=market_checks,
        has_drift=has_drift,
        p_threshold=p_threshold,
    )
