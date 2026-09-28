"""Where the NSE session stands right now — MASTER_PLAN §1.2, §12.7.

The console showed staleness, a book and a plane badge, and nothing at all
about whether the exchange was open. "Why is nothing moving?" had two answers
that look identical on screen -- a stopped feed and a closed market -- and the
bar could only ever hint at the first.

**Scheduled, not observed, and the difference is stated rather than hidden.**
`SessionCalendar` takes a declared holiday list and nothing in this system
supplies one: real sessions come from `from_observed`, which can only know a
day was a holiday *after* the bhavcopy failed to appear. That is the correct
design for a backtest and useless for a live clock, which has to answer for
today before today's data exists.

So this reports the scheduled session and says so. `holidays_known` is False,
the console prints that alongside, and an exchange holiday will read as a
scheduled session. Naming the gap beats a confident wrong answer, and beats
inventing a holiday table that is wrong the first time NSE announces a closure.

**Pre-open is a real phase, not a rounding of the open.** NSE runs order entry
and price discovery 09:00-09:15 IST; orders placed then are matched at the
open. A bar that jumps straight from CLOSED to OPEN at 09:15 tells an operator
they have no time to act when in fact they had fifteen minutes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Literal

from core.calendars import IST, MarketClosedError, SessionCalendar, nse_equity_calendar
from core.clock import UTC, utc_now

__all__ = ["PRE_OPEN_LOCAL", "MarketPhase", "market_phase"]

#: NSE's pre-open call auction. Not in `SessionCalendar`, which models one
#: continuous session per day, so it is named here rather than smuggled into
#: the open time -- moving `open_local` to 09:00 would make every backtest
#: believe continuous trading starts fifteen minutes early.
PRE_OPEN_LOCAL = time(9, 0)

Phase = Literal["open", "pre_open", "closed"]


@dataclass(frozen=True)
class MarketPhase:
    """The session's state, and the next boundary that matters.

    `closes_at` is set only while open and `next_open` only while not, so a
    caller cannot render a countdown to a boundary that has already passed.
    """

    phase: Phase
    #: When the current session closes. UTC, and None unless open.
    closes_at: datetime | None
    #: The next continuous open. UTC, and None while already open.
    next_open: datetime | None
    #: False wherever the calendar carries no declared holidays, which is
    #: everywhere in this system today. The console says so rather than
    #: implying the exchange was consulted.
    holidays_known: bool


def _at(day: date, moment: time) -> datetime:
    return datetime.combine(day, moment, tzinfo=IST).astimezone(UTC)


def _next_open_after(calendar: SessionCalendar, day: date) -> datetime | None:
    """The next session's continuous open, or None if none is within reach.

    None rather than a raise: a bar that cannot say when the market reopens
    should render an em dash, not take the page down.
    """
    try:
        return _at(calendar.next_session(day), calendar.open_local)
    except MarketClosedError:
        return None


def market_phase(
    now: datetime | None = None, calendar: SessionCalendar | None = None
) -> MarketPhase:
    """Whether NSE is open, in its pre-open call, or closed.

    Args:
        now: Injected for tests. Defaults to the sanctioned wall clock.
        calendar: Injected for tests, and for the day a declared holiday list
            exists. Defaults to the scheduled NSE equity calendar.
    """
    market = calendar or nse_equity_calendar()
    moment = (now or utc_now()).astimezone(UTC)
    local = moment.astimezone(IST)
    day = local.date()
    holidays_known = bool(market.holidays)

    if not market.declared_is_session(day):
        return MarketPhase("closed", None, _next_open_after(market, day), holidays_known)

    clock = local.time()
    if clock < PRE_OPEN_LOCAL:
        return MarketPhase("closed", None, _at(day, market.open_local), holidays_known)
    if clock < market.open_local:
        return MarketPhase("pre_open", None, _at(day, market.open_local), holidays_known)
    if clock < market.close_local:
        return MarketPhase("open", _at(day, market.close_local), None, holidays_known)

    # After the close, the next open is tomorrow's at the earliest -- never
    # today's, which is the boundary that has already gone.
    return MarketPhase("closed", None, _next_open_after(market, day), holidays_known)
