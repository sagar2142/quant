"""Paper trading cycle — MASTER_PLAN §20, §M9.

    # once per session, after the bhavcopy lands (a cron/scheduled task):
    python -m apps.cli.ingest_nse --start 2026-08-01
    python -m apps.cli.paper --top 30

One invocation is one cycle: read the latest session from the panel, produce
target weights, size, risk-check, submit to the paper broker, apply fills,
reconcile, persist. The process then *exits* — daily-frequency NSE trading
needs a scheduled job, not a daemon, and a job that exits cannot leak state,
wedge overnight, or need a supervisor.

**The six-week M9 clock is measured by `paper_equity.ndjson`**, one line per
cycle. Deleting the state directory restarts that clock; the state loader
refuses corrupted files for the same reason.

Exit codes: 0 cycle ran; 1 could not run (no data, no universe); 2 HALTED —
either a reconciliation break or a prior halt that has not been cleared.
A scheduler must treat 2 as "page the human", not "retry".
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import polars as pl

from apps.cli.ai_notes import note_for, too_late
from apps.cli.backtest import load_panel
from apps.cli.paper_book import book_name, strategy_for
from apps.cli.paper_cycle import Market, run_cycle_for
from apps.cli.paper_earnings import (
    CHOICES,
    EVERY,
    TooFewScoresError,
    against_list,
    keep_against,
)
from apps.cli.paper_market import SESSIONS_READ, most_traded, restricted_bars
from core.clock import utc_now
from core.config import settings
from core.instruments import InstrumentId
from core.secrets import assert_not_live
from data.store.bars import NoDataError
from data.store.panel import PanelStore
from engine.accounting import Portfolio
from ops.alerts import AlertRouter
from ops.routing import build_router, describe_channels
from quant.strategies.base import Strategy
from trading.paper.session import CycleReport
from trading.paper.state import PaperState, PaperStateStore, StateCorruptError

HALTED_EXIT = 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one paper trading cycle")
    parser.add_argument("--top", type=int, default=30, help="Universe size")
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--skip", type=int, default=5)
    parser.add_argument("--cash", type=Decimal, default=Decimal(1_000_000))
    parser.add_argument(
        "--gross",
        type=Decimal,
        default=Decimal("0.9"),
        help=(
            "Gross exposure. Default 0.9, not 1.0: a 9-name book at gross 1.0 "
            "is 11.1%% per name, and the independent risk engine caps a single "
            "name at 10%% of NAV — the strategy must fit inside the limit, "
            "because the limit will not move for the strategy (§8)."
        ),
    )
    parser.add_argument(
        "--rebalance-every",
        type=int,
        default=1,
        metavar="SESSIONS",
        help="Sessions between decisions. Give a second book its own --state-dir.",
    )
    parser.add_argument(
        "--with-ai",
        action="store_true",
        help="Do not buy what tonight's AI check says to avoid. Give it its own --state-dir.",
    )
    parser.add_argument(
        "--earnings",
        action="store_true",
        help=(
            "Hold the best earnings surprises by the rules they were tested with, "
            "whatever the options above say. Give it its own --state-dir."
        ),
    )
    parser.add_argument("--lake", default=None)
    parser.add_argument("--state-dir", type=Path, default=Path("paper"))
    parser.add_argument(
        "--clear-halt",
        action="store_true",
        help="Acknowledge a reconciliation halt and continue. A human decision.",
    )
    args = parser.parse_args(argv)
    if args.lookback >= SESSIONS_READ:
        # Nothing would have enough history to rank, and a book with nothing
        # chosen is a book that sells everything.
        parser.error(f"--lookback must be under {SESSIONS_READ} sessions")
    if args.earnings:
        if args.with_ai:
            parser.error("--with-ai is for the accounts that trade on past return")
        args.top, args.rebalance_every = CHOICES, EVERY
    return args


def load_or_create_state(store: PaperStateStore, strategy_id: str, cash: Decimal) -> PaperState:
    if store.exists():
        return store.restore()
    return PaperState(
        strategy_id=strategy_id,
        portfolio=Portfolio(cash=cash),
        peak_equity=cash,
    )


def already_traded(state: PaperState, session: date) -> bool:
    """One cycle per session, enforced.

    The scheduler will double-fire eventually — DST shifts, manual re-runs,
    retry logic. Trading the same bhavcopy twice would double the book's
    turnover for the day and quietly poison the drift analysis.
    """
    return state.last_session is not None and session <= state.last_session


def resume_state(store: PaperStateStore, args: argparse.Namespace) -> PaperState | None:
    """Load state and enforce the persisted halt. None means do not proceed.

    A persisted halt survives restarts — that is what makes it a halt. Only the
    explicit flag releases it, and the release is saved immediately so it is
    recorded even if this cycle then fails for other reasons.
    """
    try:
        state = load_or_create_state(store, book_name(args), args.cash)
    except StateCorruptError as exc:
        print(exc)
        return None

    if state.strategy_id != book_name(args):
        # Two accounts in one folder would sell each other's shares.
        print(
            f"{store.root} holds the account {state.strategy_id!r} and this is "
            f"{book_name(args)!r}: give it a --state-dir of its own"
        )
        return None

    if state.cycles and state.last_cycle_at is None:
        print("state carries cycles but no timestamp — inspect it before continuing")
        return None

    if state.halted:
        if not args.clear_halt:
            print(f"HALTED since a previous cycle: {state.halt_reason}")
            print("Investigate, then re-run with --clear-halt to acknowledge.")
            return None
        print(f"halt cleared by operator (was: {state.halt_reason})")
        state.clear_halt()
        store.save(state)
    return state


def persist_outcome(
    store: PaperStateStore,
    state: PaperState,
    report: CycleReport,
    alerts: AlertRouter,
    strategy: Strategy | None = None,
) -> int:
    """Save everything the next cycle needs, then translate halt to exit code.

    **State is written before the alert is sent.** If the alerting API is
    unreachable the halt must still survive into the next run; the reverse
    order would let a network failure lose the halt entirely.
    """
    state.peak_equity = report.peak_equity
    state.cycles += 1
    state.last_cycle_at = utc_now()
    state.last_session = report.session
    state.fill_marker = report.fill_marker
    if report.reconciliation is not None:
        # Kept whether or not they halted: a non-critical break is still a
        # disagreement worth seeing, and only critical ones stop trading.
        state.breaks = [
            {
                "instrument_id": str(b.instrument_id),
                "kind": b.kind.value,
                "field_name": b.field_name,
                "internal": str(b.internal),
                "broker": str(b.broker),
            }
            for b in report.reconciliation.breaks
        ]
    if report.should_halt and report.reconciliation is not None:
        state.engage_halt(
            f"reconciliation breaks on {report.session}: "
            + "; ".join(b.format().strip() for b in report.reconciliation.critical_breaks)
        )
    store.save(state)
    store.append_equity(
        report.session,
        report.closing_equity,
        state.portfolio.cash,
        state.portfolio.fees_paid,
        strategy=strategy.name if strategy else "",
        parameters=dict(strategy.spec.parameters) if strategy else {},
        # None when the check did not run at all. A cycle that could not
        # reconcile has not reconciled cleanly, and the streak must not treat
        # the two the same way.
        reconciled=report.reconciliation.is_clean if report.reconciliation else None,
    )
    # After the state, for the same reason the state comes before the alert: a
    # failure here loses a blotter row, which is recoverable, while a failure
    # before `save` would lose the cycle's position changes, which is not.
    #
    # Written without a symbol on purpose. The `instrument_id` is the identity
    # (§3.3), and the console resolves today's ticker from the panel when it
    # renders — the same path positions take. Freezing a symbol into the log
    # would preserve whatever the name was called on the day it traded and
    # quietly disagree with every other screen after a rename.
    for fill in report.filled:
        store.append_fill(report.session, fill)
    for change in report.carried:
        store.append_change(change)
    print(f"state saved   : {store.state_path} (cycle {state.cycles})")

    announce(alerts, state, report)

    if state.halted:
        print("HALTED — investigate the break, then re-run with --clear-halt")
        return HALTED_EXIT
    return 0


def announce(alerts: AlertRouter, state: PaperState, report: CycleReport) -> None:
    """Send whatever this cycle earned.

    A halt pages; a blocked order warns; an ordinary session files a summary.
    §M9 gates live trading on having been woken by an alert at least once, and
    that cannot happen if the only record is a log line nobody reads.

    Alert delivery never affects the exit code. An unreachable Telegram must not
    turn a clean session into a failure, and it must not turn a halted one into
    a success — the halt is already persisted above.
    """
    if report.should_halt and report.reconciliation is not None:
        breaks = report.reconciliation.critical_breaks
        alerts.reconciliation_break(
            len(breaks),
            f"session {report.session}: "
            + "; ".join(b.format().strip() for b in breaks)
            + "\nAccount is HALTED. No further cycles until --clear-halt.",
        )
        return

    if report.blocked:
        first = report.blocked[0]
        alerts.risk_breach(
            first.verdict.reasons[0] if first.verdict.reasons else "risk",
            Decimal(len(report.blocked)),
            Decimal(0),
        )

    if report.unpriced:
        alerts.unpriced([str(name) for name in report.unpriced])

    alerts.daily_summary(
        pnl=report.closing_equity - report.opening_equity,
        positions=len(state.portfolio.open_positions()),
        drift=None,  # needs a matched backtest run; M9-M10
    )


def objections(args: argparse.Namespace, session: date) -> frozenset[InstrumentId]:
    """What the AI check said not to buy, for the account that listens to it.

    An evening without a check trades like the ordinary account. Trading nothing
    instead would make a broken connection look like caution.
    """
    if not args.with_ai:
        return frozenset()
    note = note_for(args.state_dir, session)
    if note is None or not note.checked:
        print("AI check      : none for this session, trading as the ordinary account does")
        return frozenset()
    if too_late(session, note.asked_at):
        print("AI check      : made after the market opened again, so not used")
        return frozenset()
    print(f"AI check      : {len(note.avoided)} share(s) not to buy")
    return note.avoided


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Guard 0, behind the import boundaries and the broker's own mode checks
    # (§21). `assert_not_live` was written for exactly this and had no caller,
    # so the claim in its docstring that "research and paper components use
    # it" was not true of anything. A paper cycle on a machine armed for live
    # is the mixed-mode case the separation exists to prevent: paper fills and
    # real ones become indistinguishable in the same state directory.
    try:
        assert_not_live("the paper trading cycle")
    except PermissionError as exc:
        print(f"{exc}\n")
        print("Paper trading and live trading are separate planes (MASTER_PLAN 21).")
        print("Set NEUTRON_ENV=paper (or dev), or unset NEUTRON_LIVE_ENABLED, and retry.")
        return 1

    store = PaperStateStore(args.state_dir)
    alerts = build_router()
    print(describe_channels())

    state = resume_state(store, args)
    if state is None:
        # resume_state printed why. Halt and corruption both land here: the
        # scheduler's job is to stop, not to distinguish them.
        return HALTED_EXIT if store.exists() else 1

    panel = PanelStore(args.lake if args.lake is not None else settings.lake, venue="NSE")
    try:
        history = load_panel(panel)
    except NoDataError as exc:
        print(f"{exc}\nRun: python -m apps.cli.ingest_nse --start 2026-01-01")
        return 1
    if history.is_empty():
        print("panel is empty")
        return 1

    session_stamp = history["event_time"].max()
    assert isinstance(session_stamp, datetime)
    if already_traded(state, session_stamp.date()):
        print(
            f"session {session_stamp.date()} already traded "
            f"(last was {state.last_session}) — nothing to do"
        )
        return 0

    members = most_traded(history, args.top)
    if not members:
        print("universe is empty — ingest more sessions")
        return 1

    market = Market(history, members, restricted_bars(panel.root))
    try:
        strategy = strategy_for(args, state, history)
    except TooFewScoresError as exc:
        print(exc)
        return 1
    print(f"strategy      : {strategy.name} {strategy.spec.parameters}")
    report = run_cycle_for(state, market, args, objections(args, session_stamp.date()), strategy)
    print(report.format())
    code = persist_outcome(store, state, report, alerts, strategy)
    if args.earnings:
        show_against(store, history)
    return code


def show_against(store: PaperStateStore, history: pl.DataFrame) -> None:
    """Print and keep how the earnings account stands beside its list."""
    found = against_list(store, history)
    if found is not None:
        keep_against(store, found)
        print(found.format())


if __name__ == "__main__":
    sys.exit(run())
