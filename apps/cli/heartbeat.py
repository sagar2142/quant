"""Has the evening run happened? -- MASTER_PLAN §12.7, §13.4.

    python -m apps.cli.heartbeat

**A job cannot report that it did not run.** The rule that watches for a stale
feed is evaluated at the end of the ingest, so on the nights the ingest was
killed, or the laptop was shut, the rule was not evaluated either. Forty of the
first seventy-five sessions of the forward test were missed that way and nothing
said so.

This runs on its own schedule and reads only what the evening run leaves
behind: the newest session in the lake, and the last session the paper book
traded. Exit 0 when both are current, 1 when either is not. The scheduled
wrapper shows the output on the desktop when it is not 0, which includes this
module failing to start.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

from apps.cli.daily import held_sessions
from apps.cli.ingest_holidays import expected_sessions
from core.calendars import SessionCalendar
from core.clock import utc_now
from core.config import settings
from ops.schedule import feed_named, latest_due_session
from trading.paper.state import PaperStateStore, StateCorruptError

__all__ = ["overdue", "run"]

REPO = Path(__file__).resolve().parents[2]


def overdue(
    newest: date | None,
    store: PaperStateStore,
    now: datetime,
    calendar: SessionCalendar | None = None,
) -> list[str]:
    """What should have happened by now and has not. Empty when all is well."""
    due = latest_due_session(feed_named("nse"), now, calendar)
    if due is None:
        return []
    late = []
    if newest is None or newest < due:
        late.append(f"prices stop at {newest or 'nothing'}; {due} has been published")
    if not store.exists():
        return [*late, "there is no paper account; start one with: python -m apps.cli.paper"]
    try:
        state = store.restore()
    except StateCorruptError as exc:
        return [*late, f"the paper account cannot be read: {exc}"]
    if state.halted:
        # Reported ahead of the missed session, because it is the cause of it.
        late.append(f"paper trading is halted: {state.halt_reason}")
    elif state.last_session is None or state.last_session < due:
        late.append(f"paper trading stopped at {state.last_session or 'nothing'}; {due} is due")
    return late


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that the evening run has happened")
    parser.add_argument("--state-dir", type=Path, default=REPO / "paper")
    args = parser.parse_args(argv)

    held = held_sessions(feed_named("nse"), settings.lake)
    late = overdue(
        max(held, default=None),
        PaperStateStore(args.state_dir),
        utc_now(),
        expected_sessions(settings.lake),
    )
    if not late:
        print("up to date")
        return 0
    for line in late:
        print(line)
    print("to catch up: Start-ScheduledTask neutron-daily")
    return 1


if __name__ == "__main__":
    sys.exit(run())
