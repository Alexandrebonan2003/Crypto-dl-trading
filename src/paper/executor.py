"""Paper executor for the V2-P6 Funding Carry paper trading session.

The executor maintains a simulated portfolio with no real API calls.
It processes :class:`~src.paper.inference.InferenceDecision` objects and
updates the paper ledger accordingly.

Cost accounting (per position):
    - Entry: spot taker + perp taker + 2× slippage = (7.5 + 4.0 + 2×2.0) bps = 15.5 bps
    - Exit: same = 15.5 bps
    - Round-trip total: ~31 bps

Cash flow model:
    - Entry: cash -= notional + entry_cost  (capital reserved + fee)
    - HOLD : cash += notional × rate_8h × 3  (funding accrued daily)
    - Exit : cash += notional - exit_cost    (capital returned minus fee)
    - net_pnl (trade record) = funding_collected - exit_cost  (does NOT include entry_cost)

The executor assumes basis = 0 (spot PnL + perp PnL cancel out), consistent
with the P3c backtest assumptions.

Persistence
-----------
The executor writes two JSON-lines files under ``data/paper/``:

``data/paper/positions.json``
    Open positions (overwritten each bar).

``data/paper/trades.jsonl``
    Completed round-trip trades (appended).

These files are excluded from Git via ``.gitignore``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from loguru import logger

from src.paper.inference import Action, InferenceDecision

# Cost constants matching the P3c backtest
SPOT_TAKER_FEE_BPS: float = 7.5
PERP_TAKER_FEE_BPS: float = 4.0
SLIPPAGE_BPS: float = 2.0
# One-way entry/exit cost: spot_fee + perp_fee + 2×slippage (two legs per side)
ONE_WAY_COST_BPS: float = SPOT_TAKER_FEE_BPS + PERP_TAKER_FEE_BPS + 2 * SLIPPAGE_BPS


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PaperPosition:
    """An open paper carry position.

    Args:
        symbol: Asset identifier.
        entry_ts: Timestamp when the position was opened (UTC).
        notional_usd: Deployed notional in USD.
        entry_spot_price: Spot price at entry.
        days_held: Calendar days since entry.
        funding_collected: Cumulative funding income received (USD).
        entry_cost: Fee + slippage paid at entry (USD).
    """

    symbol: str
    entry_ts: datetime
    notional_usd: float
    entry_spot_price: float
    days_held: int = 0
    funding_collected: float = 0.0
    entry_cost: float = 0.0


@dataclass
class PaperTrade:
    """A completed paper round-trip carry trade.

    Args:
        symbol: Asset identifier.
        entry_ts: Entry timestamp (UTC ISO string).
        exit_ts: Exit timestamp (UTC ISO string).
        hold_days: Total calendar days held.
        notional_usd: Deployed notional.
        funding_income: Total funding collected (USD).
        entry_cost: Fees + slippage at entry (USD).
        exit_cost: Fees + slippage at exit (USD).
        net_pnl: funding_income − entry_cost − exit_cost (basis assumed zero).
        exit_reason: Signal reason that triggered the exit.
    """

    symbol: str
    entry_ts: str
    exit_ts: str
    hold_days: int
    notional_usd: float
    funding_income: float
    entry_cost: float
    exit_cost: float
    net_pnl: float
    exit_reason: str


@dataclass
class PaperPortfolioSnapshot:
    """Snapshot of portfolio state after settling one bar.

    Args:
        ts: Bar timestamp (UTC ISO string).
        cash: Cash balance (USD).
        deployed_usd: Total notional deployed.
        equity: cash + deployed_usd (no unrealised PnL since basis=0).
        n_open: Number of open pairs.
        daily_funding: Funding income received on this bar.
    """

    ts: str
    cash: float
    deployed_usd: float
    equity: float
    n_open: int
    daily_funding: float


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


class PaperExecutor:
    """Simulated paper executor for the Funding Carry strategy.

    Accepts :class:`~src.paper.inference.InferenceDecision` objects and
    maintains a running ledger of open positions and completed trades.

    Args:
        initial_cash: Starting cash balance in USD.
        output_dir: Where to persist positions and trades JSON files.
    """

    def __init__(
        self,
        initial_cash: float = 10_000.0,
        output_dir: Path | None = None,
    ) -> None:
        self._cash = initial_cash
        self._initial_cash = initial_cash
        self._positions: dict[str, PaperPosition] = {}
        self._completed_trades: list[PaperTrade] = []
        self._output_dir = output_dir
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def deployed_usd(self) -> float:
        return sum(p.notional_usd for p in self._positions.values())

    @property
    def equity(self) -> float:
        return self._cash + self.deployed_usd

    @property
    def positions(self) -> dict[str, PaperPosition]:
        return dict(self._positions)

    @property
    def completed_trades(self) -> list[PaperTrade]:
        return list(self._completed_trades)

    # ------------------------------------------------------------------
    # Processing decisions
    # ------------------------------------------------------------------

    def process(
        self,
        decision: InferenceDecision,
        funding_rate_8h: float = 0.0,
        *,
        persist: bool = True,
        accrue_funding: bool = True,
        increment_days: bool = True,
    ) -> PaperPortfolioSnapshot:
        """Process one inference decision and settle the bar.

        Args:
            decision: Decision from :class:`~src.paper.inference.LiveInferenceService`.
            funding_rate_8h: Current 8h funding rate for accrual on open positions.
                Passed explicitly so the executor does not depend on the feed directly.
            persist: Whether to write the snapshot to ``equity.jsonl``.  Set to
                ``False`` for intermediate symbols within the same calendar date
                and ``True`` only for the last symbol of the day.
            accrue_funding: Whether to accrue daily funding on open positions this
                call.  Set to ``False`` for intermediate symbols to avoid double-
                counting when multiple symbols are processed for the same day.
            increment_days: Whether to increment ``days_held`` for open positions.
                Must be ``False`` for intermediate symbols within the same day.

        Returns:
            :class:`PaperPortfolioSnapshot` with current portfolio state.
        """
        daily_funding = 0.0

        if decision.action == Action.ENTER:
            daily_funding += self._open_position(decision)

        elif decision.action == Action.EXIT:
            daily_funding += self._close_position(decision)

        if accrue_funding:
            # Accrue funding on all open positions (including one just entered
            # – funding starts next day, but this is a simplification consistent
            # with the D1 backtest).
            for pos in list(self._positions.values()):
                if decision.action == Action.ENTER and pos.symbol == decision.symbol:
                    # First day: no funding accrued yet
                    pass
                else:
                    income = self._accrue_funding(pos, funding_rate_8h)
                    daily_funding += income

        if increment_days:
            # Increment days held for all open positions
            for pos in self._positions.values():
                pos.days_held += 1

        snapshot = PaperPortfolioSnapshot(
            ts=decision.ts.isoformat(),
            cash=self._cash,
            deployed_usd=self.deployed_usd,
            equity=self.equity,
            n_open=len(self._positions),
            daily_funding=daily_funding,
        )

        if self._output_dir and persist:
            self._persist(snapshot)

        return snapshot

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _one_way_cost(self, notional: float) -> float:
        """Entry or exit cost in USD for the given notional."""
        return notional * ONE_WAY_COST_BPS / 10_000

    def _open_position(self, decision: InferenceDecision) -> float:
        """Open a new paper position, deduct entry costs from cash."""
        symbol = decision.symbol
        if symbol in self._positions:
            logger.warning(f"Position for {symbol} already open — skipping ENTER")
            return 0.0

        notional = decision.notional_usd
        cost = self._one_way_cost(notional)
        self._cash -= notional + cost  # reserve capital + pay entry cost

        pos = PaperPosition(
            symbol=symbol,
            entry_ts=decision.ts,
            notional_usd=notional,
            entry_spot_price=0.0,  # basis=0 assumption; price tracking not needed
            days_held=0,
            funding_collected=0.0,
            entry_cost=cost,
        )
        self._positions[symbol] = pos
        logger.info(
            f"[EXECUTOR] ENTER {symbol} notional={notional:.0f} cost={cost:.2f}"
        )
        return 0.0

    def _close_position(self, decision: InferenceDecision) -> float:
        """Close an existing paper position, realise net PnL."""
        symbol = decision.symbol
        pos = self._positions.pop(symbol, None)
        if pos is None:
            logger.warning(f"No open position for {symbol} — ignoring EXIT")
            return 0.0

        exit_cost = self._one_way_cost(pos.notional_usd)
        # Return reserved capital minus exit cost; funding was already accrued to cash daily.
        net_pnl = pos.funding_collected - exit_cost
        self._cash += pos.notional_usd - exit_cost

        trade = PaperTrade(
            symbol=symbol,
            entry_ts=pos.entry_ts.isoformat(),
            exit_ts=decision.ts.isoformat(),
            hold_days=pos.days_held,
            notional_usd=pos.notional_usd,
            funding_income=pos.funding_collected,
            entry_cost=pos.entry_cost,
            exit_cost=exit_cost,
            net_pnl=net_pnl,
            exit_reason=decision.reason,
        )
        self._completed_trades.append(trade)

        if self._output_dir:
            with open(self._output_dir / "trades.jsonl", "a") as f:
                f.write(json.dumps(asdict(trade)) + "\n")

        logger.info(
            f"[EXECUTOR] EXIT {symbol} hold={pos.days_held}d "
            f"funding={pos.funding_collected:.2f} pnl={net_pnl:.2f}"
        )
        return 0.0

    def _accrue_funding(self, pos: PaperPosition, funding_rate_8h: float) -> float:
        """Collect one day of funding for an open position (3 payments/day)."""
        daily_income = pos.notional_usd * funding_rate_8h * 3
        pos.funding_collected += daily_income
        self._cash += daily_income  # funding goes directly to cash
        return daily_income

    def _persist(self, snapshot: PaperPortfolioSnapshot) -> None:
        """Overwrite positions.json and append to equity.jsonl."""
        assert self._output_dir is not None
        positions_data = {s: asdict(p) for s, p in self._positions.items()}
        # Convert datetime to isoformat for JSON serialisation
        for sym_data in positions_data.values():
            if isinstance(sym_data.get("entry_ts"), datetime):
                sym_data["entry_ts"] = sym_data["entry_ts"].isoformat()
        (self._output_dir / "positions.json").write_text(
            json.dumps(positions_data, indent=2)
        )
        with open(self._output_dir / "equity.jsonl", "a") as f:
            f.write(json.dumps(asdict(snapshot)) + "\n")
