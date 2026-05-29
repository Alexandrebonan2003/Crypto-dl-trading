"""V2-P6 — Run one paper trading iteration.

Executes a single pass of the Funding Carry paper trading loop:
  1. Load the latest available D1 data from disk (offline/replay mode).
  2. Run inference for each symbol.
  3. Process decisions through the paper executor (ONE equity snapshot per day).
  4. Print a comprehensive summary and persist state to data/paper/.

Design notes
------------
- ``equity.jsonl`` is written **once per calendar date** regardless of how many
  symbols are in the universe.  This ensures strict timestamp monotonicity.
- Each symbol's decision is processed through the executor in chronological
  order.  Funding is accrued and ``days_held`` incremented only on the last
  symbol of each calendar date to avoid double-counting.
- Every per-symbol inference decision is appended to ``decisions.jsonl`` for
  full traceability.

Usage (offline / replay mode — no API keys required):
    uv run python scripts/run_paper_once.py

Usage (specify a date range for replay):
    uv run python scripts/run_paper_once.py --start 2024-01-01 --end 2025-01-01

Usage (mock feed for quick smoke test):
    uv run python scripts/run_paper_once.py --mock
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parents[1]))

from loguru import logger

from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.monitoring.session import create_session, load_session
from src.paper.executor import PaperExecutor
from src.paper.feed import BarSnapshot, MockFeed, OfflineFeed
from src.paper.inference import LiveInferenceService

SYMBOLS = ["BTC/USDT", "ETH/USDT"]
PAPER_DIR = PATHS.REPO_ROOT / "data" / "paper"
INITIAL_CASH = 10_000.0

# P3c gate thresholds (read-only — never change these)
_ENTRY_FUNDING_THRESHOLD = 0.00015
_ENTRY_ZSCORE_THRESHOLD = 1.5

# Ordered list of action names used in the summary — no duplicates
_DECISION_ACTION_NAMES = ("ENTER", "EXIT", "HOLD", "NO_TRADE", "HALT")


def _determine_decision_statuses(
    action: str, reason: str
) -> tuple[str, str, str, str]:
    """Derive allocator/overlay statuses from action and reason alone.

    Returns:
        (allocator_status, allocator_reason, overlay_status, overlay_reason)

    Semantic rules
    --------------
    ENTER         → allocator=approved,      overlay=approved
    EXIT          → allocator=not_applicable, overlay=not_applicable
    HOLD          → allocator=not_applicable, overlay=not_applicable
    NO_TRADE (no prefix)  → allocator=skipped, overlay=skipped  (no entry signal)
    NO_TRADE allocator:*  → allocator=rejected, overlay=skipped
    NO_TRADE overlay:*    → allocator=approved, overlay=rejected
    HALT          → allocator=approved, overlay=rejected
    """
    if action == "ENTER":
        return ("approved", "approved_capacity_ok", "approved", "approved_edge_ok")
    if action == "EXIT":
        return ("not_applicable", "not_applicable_exit", "not_applicable", "not_applicable_exit")
    if action == "HOLD":
        return ("not_applicable", "not_applicable_hold", "not_applicable", "not_applicable_hold")
    if action == "HALT":
        ovl_reason = reason.removeprefix("overlay:") if reason.startswith("overlay:") else reason
        return ("approved", "approved_signal_ok", "rejected", ovl_reason or "circuit_breaker")
    # NO_TRADE
    if reason.startswith("allocator:"):
        alloc_reason = reason.removeprefix("allocator:")
        return ("rejected", alloc_reason, "skipped", "skipped_not_reached")
    if reason.startswith("overlay:"):
        ovl_reason = reason.removeprefix("overlay:")
        return ("approved", "approved_signal_ok", "rejected", ovl_reason)
    # Plain signal-level NO_TRADE (funding below threshold etc.)
    return ("skipped", "skipped_no_signal", "skipped", "skipped_no_signal")


def _signal_intent(action: str, reason: str) -> str:
    """Return the human-readable signal intent string for a decision.

    Returns one of: ``enter_signal``, ``exit_signal``, ``hold_signal``,
    ``no_entry_signal``, ``blocked_by_allocator``, ``blocked_by_overlay``,
    ``circuit_breaker``.
    """
    if action == "ENTER":
        return "enter_signal"
    if action == "EXIT":
        return "exit_signal"
    if action == "HOLD":
        return "hold_signal"
    if action == "HALT":
        return "circuit_breaker"
    # NO_TRADE
    if reason.startswith("allocator:"):
        return "blocked_by_allocator"
    if reason.startswith("overlay:"):
        return "blocked_by_overlay"
    return "no_entry_signal"


def _reset_run_files(paper_dir: Path) -> None:
    """Remove run-scoped append files so each run starts from a clean slate.

    Only removes files that are fully regenerated each run:
    ``decisions.jsonl``, ``equity.jsonl``, ``trades.jsonl``.
    ``session.json`` and ``positions.json`` are intentionally preserved — they
    hold cross-run persistent state (session identity and open positions).
    """
    for name in ("decisions.jsonl", "equity.jsonl", "trades.jsonl"):
        f = paper_dir / name
        if f.exists():
            f.unlink()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run one paper trading iteration.")
    p.add_argument(
        "--start",
        type=lambda s: date.fromisoformat(s),
        default=None,
        help="Start date (YYYY-MM-DD).  Defaults to 60 days ago.",
    )
    p.add_argument(
        "--end",
        type=lambda s: date.fromisoformat(s),
        default=None,
        help="End date (YYYY-MM-DD, exclusive).  Defaults to today.",
    )
    p.add_argument(
        "--mock",
        action="store_true",
        help="Use synthetic mock data (no parquet files required).",
    )
    p.add_argument(
        "--initial-cash",
        type=float,
        default=INITIAL_CASH,
        help="Starting portfolio cash (default 10 000 USD).",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return p.parse_args()


def _write_decision(
    decisions_path: Path,
    snap: BarSnapshot,
    action: str,
    reason: str,
    notional_requested: float,
    notional_approved: float,
    expected_edge_bps: float,
    # position state (before executor.process)
    position_open_before: bool,
    hold_days_before: int,
    current_notional_before: float,
    # position state (after executor.process)
    position_open_after: bool,
    hold_days_after: int,
    current_notional_after: float,
    # portfolio state (after executor.process)
    cash_after: float,
    equity_after: float,
    deployed_after: float,
) -> None:
    """Append one decision record to decisions.jsonl."""
    alloc_status, alloc_reason, ovl_status, ovl_reason = _determine_decision_statuses(
        action, reason
    )
    record = {
        "ts": snap.ts.isoformat(),
        "symbol": snap.symbol,
        "action": action,
        "reason": reason,
        "signal_intent": _signal_intent(action, reason),
        "allocator_status": alloc_status,
        "allocator_reason": alloc_reason,
        "overlay_status": ovl_status,
        "overlay_reason": ovl_reason,
        "funding_rate": snap.funding_rate_8h,
        "funding_zscore": snap.funding_zscore_30d,
        "basis_bps": snap.basis_bps,
        "notional_requested": notional_requested,
        "notional_approved": notional_approved,
        "expected_edge_bps": expected_edge_bps,
        "position_open_before": position_open_before,
        "hold_days_before": hold_days_before,
        "current_notional_before": current_notional_before,
        "position_open_after": position_open_after,
        "hold_days_after": hold_days_after,
        "current_notional_after": current_notional_after,
        "cash_after": cash_after,
        "equity_after": equity_after,
        "deployed_after": deployed_after,
    }
    with open(decisions_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _validate_features(snaps: list[BarSnapshot]) -> list[str]:
    """Check P3c required features across all snapshots.  Returns WARN messages."""
    warnings: list[str] = []
    if not snaps:
        return warnings

    funding_rates = [s.funding_rate_8h for s in snaps]
    zscores = [s.funding_zscore_30d for s in snaps]
    spot_prices = [s.spot_price for s in snaps]

    zero_funding_pct = sum(1 for r in funding_rates if r == 0.0) / len(funding_rates)
    zero_zscore_pct = sum(1 for z in zscores if z == 0.0) / len(zscores)
    zero_spot_pct = sum(1 for p in spot_prices if p == 0.0) / len(spot_prices)

    if zero_funding_pct > 0.95:
        warnings.append(
            f"WARN: {zero_funding_pct:.0%} of bars have funding_rate=0.0 — "
            "funding parquet may be missing or misnamed.  "
            f"Expected file: data/processed/funding/BTC_USDT_funding.parquet"
        )
    if zero_zscore_pct > 0.95:
        warnings.append(
            f"WARN: {zero_zscore_pct:.0%} of bars have funding_zscore=0.0 — "
            "funding data unavailable; P3c will never trigger ENTER."
        )
    if zero_spot_pct > 0.05:
        warnings.append(
            f"WARN: {zero_spot_pct:.0%} of bars have spot_price=0.0 — "
            "feature store 'close' column may be missing."
        )
    return warnings


def main() -> None:
    args = parse_args()
    setup_logging("DEBUG" if args.verbose else "INFO")

    today = date.today()
    start = args.start or (today - timedelta(days=60))
    end = args.end or today

    logger.info(f"Paper trading run: {start} → {end} | mock={args.mock}")

    # --- Reset run-scoped files so consecutive runs don't accumulate ---
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    _reset_run_files(PAPER_DIR)

    # --- Session metadata (create once per session if absent) ---
    decisions_path = PAPER_DIR / "decisions.jsonl"
    if load_session(PAPER_DIR) is None:
        mode = "mock" if args.mock else "offline"
        create_session(
            paper_dir=PAPER_DIR,
            mode=mode,
            initial_equity=args.initial_cash,
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            source="manual",
        )
        logger.info("New session.json created in {}", PAPER_DIR)
    else:
        logger.debug("Resuming existing session (session.json present).")

    # --- Feed ---
    if args.mock:
        feed = MockFeed(
            n_bars=max((end - start).days, 1),
            funding_rate=0.0002,
            funding_zscore=2.0,
            spot_price=50_000.0,
        )
    else:
        feature_store = PATHS.DATA_PROCESSED / "feature_store"
        funding_root = PATHS.DATA_PROCESSED / "funding"
        if not feature_store.exists():
            logger.error(
                f"Feature store not found: {feature_store}\n"
                "Run 'make features' or use --mock for a smoke test."
            )
            sys.exit(1)
        feed = OfflineFeed(feature_store_root=feature_store, funding_root=funding_root)

    # --- Collect all snapshots up-front (enables feature validation + groupby) ---
    snap_kwargs = {} if args.mock else {"start": start, "end": end}
    all_snaps: list[BarSnapshot] = list(
        feed.snapshots(SYMBOLS, **snap_kwargs)  # type: ignore[arg-type]
    )

    # Feature validation (read-only, never blocks execution)
    feature_warnings = _validate_features(all_snaps)
    for w in feature_warnings:
        logger.warning(w)

    # --- Inference service & executor ---
    svc = LiveInferenceService(equity=args.initial_cash)
    executor = PaperExecutor(
        initial_cash=args.initial_cash,
        output_dir=PAPER_DIR,
    )

    # --- Counters ---
    n_bars_read = len(all_snaps)
    symbols_seen: set[str] = set()
    dates_written: list[str] = []

    action_counts: dict[str, int] = defaultdict(int)
    allocator_approved = 0
    allocator_rejected = 0
    overlay_approved = 0
    overlay_rejected = 0
    rejection_reasons: dict[str, int] = defaultdict(int)

    funding_rates: list[float] = []
    funding_zscores: list[float] = []
    basis_bps_list: list[float] = []

    # --- Replay loop: group by calendar date, write ONE equity snapshot per date ---
    # all_snaps is already sorted by (ts, symbol) from the feed
    for bar_ts, day_group in groupby(all_snaps, key=lambda s: s.ts):
        day_snaps = list(day_group)
        last_snapshot = None
        # Buffer decisions for the day; hold_days_after is resolved once all symbols are
        # processed so that increment_days (fired on the last symbol) is already applied.
        _day_buf: list[dict] = []

        for idx, snap in enumerate(day_snaps):
            symbols_seen.add(snap.symbol)
            is_last_of_day = idx == len(day_snaps) - 1

            # Track funding stats for diagnostics
            funding_rates.append(snap.funding_rate_8h)
            funding_zscores.append(snap.funding_zscore_30d)
            basis_bps_list.append(snap.basis_bps)

            decision = svc.infer(snap)
            action_str = decision.action.value
            action_counts[action_str] += 1

            # Derive statuses purely from action + reason (no overlay_notes needed)
            alloc_status, alloc_reason, ovl_status, ovl_reason = _determine_decision_statuses(
                action_str, decision.reason
            )

            if action_str == "ENTER":
                allocator_approved += 1
                overlay_approved += 1
            elif action_str == "NO_TRADE":
                if alloc_status == "rejected":
                    allocator_rejected += 1
                    if alloc_reason:
                        rejection_reasons[f"allocator:{alloc_reason}"] += 1
                elif ovl_status == "rejected":
                    overlay_rejected += 1
                    if ovl_reason:
                        rejection_reasons[f"overlay:{ovl_reason}"] += 1
            elif action_str == "HALT":
                overlay_rejected += 1
                rejection_reasons[f"overlay:{ovl_reason}"] += 1

            # Capture position state BEFORE executor.process()
            pos_before = executor.positions.get(snap.symbol)

            # Process through executor:
            # - Fund & days only on last symbol of the day (avoid double-counting)
            # - Persist only on last symbol of the day (one row in equity.jsonl)
            exec_snap = executor.process(
                decision,
                funding_rate_8h=snap.funding_rate_8h,
                persist=is_last_of_day,
                accrue_funding=is_last_of_day,
                increment_days=is_last_of_day,
            )
            last_snapshot = exec_snap

            # Buffer: hold_days_after will be filled after the day loop ends
            # (so all symbols see the post-increment state from the last symbol's call)
            _day_buf.append({
                "snap": snap,
                "action": action_str,
                "reason": decision.reason,
                "notional_requested": decision.notional_usd,
                "notional_approved": decision.notional_usd if action_str == "ENTER" else 0.0,
                "expected_edge_bps": decision.expected_edge_bps,
                "pos_open_before": pos_before is not None,
                "hold_days_before": pos_before.days_held if pos_before is not None else 0,
                "notional_before": pos_before.notional_usd if pos_before is not None else 0.0,
                "exec_snap": exec_snap,
            })

        # --- Flush buffered decisions with end-of-day position state ---
        # executor.positions reflects the state after increment_days has fired,
        # so hold_days_after is consistent across all symbols for this date.
        for params in _day_buf:
            sym = params["snap"].symbol
            pos_after = executor.positions.get(sym)
            _write_decision(
                decisions_path=decisions_path,
                snap=params["snap"],
                action=params["action"],
                reason=params["reason"],
                notional_requested=params["notional_requested"],
                notional_approved=params["notional_approved"],
                expected_edge_bps=params["expected_edge_bps"],
                position_open_before=params["pos_open_before"],
                hold_days_before=params["hold_days_before"],
                current_notional_before=params["notional_before"],
                position_open_after=pos_after is not None,
                hold_days_after=pos_after.days_held if pos_after is not None else 0,
                current_notional_after=pos_after.notional_usd if pos_after is not None else 0.0,
                cash_after=params["exec_snap"].cash,
                equity_after=params["exec_snap"].equity,
                deployed_after=params["exec_snap"].deployed_usd,
            )

        if last_snapshot is not None:
            svc.update_equity(last_snapshot.equity)
            dates_written.append(last_snapshot.ts)

    # --- Comprehensive summary ---
    total_trades = len(executor.completed_trades)
    net_pnls = [t.net_pnl for t in executor.completed_trades]
    total_pnl = sum(net_pnls)

    first_ts = dates_written[0][:10] if dates_written else "—"
    last_ts = dates_written[-1][:10] if dates_written else "—"

    print("\n" + "=" * 62)
    print("  V2-P6 Paper Trading — Replay Summary")
    print("=" * 62)
    print(f"  Requested period  : {start} → {end}")
    if args.mock:
        print(f"  Mode              : mock (synthetic data — NOT real market data)")
        print(f"  Note              : mock period does NOT correspond to {start} → {end}")
    else:
        print(f"  Mode              : offline/replay")
    print(f"  Symbols           : {', '.join(SYMBOLS)}")
    print("-" * 62)
    print(f"  Data")
    print(f"    Bars read       : {n_bars_read} ({n_bars_read // max(len(SYMBOLS), 1)} per symbol)")
    print(f"    Unique dates    : {len(dates_written)}")
    print(f"    Equity rows     : {len(dates_written)}")
    print(f"    First ts        : {first_ts}")
    print(f"    Last ts         : {last_ts}")
    print(f"    Symbols seen    : {', '.join(sorted(symbols_seen)) or '∅'}")
    print("-" * 62)
    print(f"  Actions (per symbol-bar)")
    for action_name in _DECISION_ACTION_NAMES:
        cnt = action_counts.get(action_name, 0)
        if cnt or action_name in ("ENTER", "NO_TRADE"):
            print(f"    {action_name:<10}      : {cnt}")
    print("-" * 62)
    print(f"  Allocator")
    print(f"    Approved        : {allocator_approved}")
    print(f"    Rejected        : {allocator_rejected}")
    print(f"  Overlay")
    print(f"    Approved        : {overlay_approved}")
    print(f"    Rejected        : {overlay_rejected}")
    print("-" * 62)
    print(f"  Trades")
    print(f"    Opened          : {action_counts.get('ENTER', 0)}")
    print(f"    Closed          : {action_counts.get('EXIT', 0)}")
    print(f"    Completed trades: {total_trades}")
    print(f"    Open at end     : {len(executor.positions)} ({', '.join(executor.positions.keys()) or '∅'})")
    if total_trades:
        print(f"    Net PnL (total) : {total_pnl:+.2f} USD")
    print("-" * 62)
    if funding_rates:
        print(f"  Funding rate (8h)")
        print(f"    min/max/mean  : {min(funding_rates):.6f} / {max(funding_rates):.6f} / {mean(funding_rates):.6f}")
    if funding_zscores:
        print(f"  Funding z-score")
        print(f"    min/max/mean  : {min(funding_zscores):.2f} / {max(funding_zscores):.2f} / {mean(funding_zscores):.2f}")
    if basis_bps_list:
        print(f"  Basis (bps)")
        print(f"    min/max/mean  : {min(basis_bps_list):.1f} / {max(basis_bps_list):.1f} / {mean(basis_bps_list):.1f}")
    print("-" * 62)
    print(f"  Portfolio (end of replay)")
    print(f"    Equity          : {executor.equity:.2f} USD")
    print(f"    Cash            : {executor.cash:.2f} USD")
    print(f"    Deployed        : {executor.deployed_usd:.2f} USD")
    print(f"  Data dir          : {PAPER_DIR}")

    if rejection_reasons:
        print("-" * 62)
        print(f"  Top rejection reasons")
        top = sorted(rejection_reasons.items(), key=lambda x: -x[1])[:5]
        for reason, cnt in top:
            print(f"    {reason[:48]:<48} : {cnt}")

    print("=" * 62 + "\n")

    # --- Silent failure WARN messages ---
    warnings: list[str] = list(feature_warnings)

    if n_bars_read > 0 and action_counts.get("ENTER", 0) == 0 and action_counts.get("HOLD", 0) == 0:
        if funding_rates and max(funding_rates) < _ENTRY_FUNDING_THRESHOLD:
            warnings.append(
                f"All funding rates below P3c threshold ({_ENTRY_FUNDING_THRESHOLD}).  "
                "This period had no carry opportunity — strategy is correctly inactive."
            )
        elif funding_zscores and max(funding_zscores) < _ENTRY_ZSCORE_THRESHOLD:
            warnings.append(
                f"No funding z-score exceeded {_ENTRY_ZSCORE_THRESHOLD} this period.  "
                "Strategy is correctly inactive (no high-confidence carry environment)."
            )
        elif all(r == 0.0 for r in funding_rates):
            warnings.append(
                "funding_rate is 0.0 for all bars.  "
                "Check that data/processed/funding/BTC_USDT_funding.parquet exists.  "
                "Run 'make fetch-funding' if missing."
            )
        else:
            warnings.append(
                "Zero ENTER signals generated.  Possible causes: (1) funding conditions "
                "below P3c thresholds, (2) allocator rejected (max_pairs / cash_buffer), "
                "(3) overlay rejected (insufficient edge).  "
                "See decisions.jsonl for per-bar diagnostics."
            )

    if warnings:
        print("DIAGNOSTICS:")
        for w in warnings:
            print(f"  {w}")
        print()


if __name__ == "__main__":
    main()
