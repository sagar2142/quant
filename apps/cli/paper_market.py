"""Turning a panel into the inputs one cycle needs — MASTER_PLAN §20.

Split from `apps.cli.paper` because they are different jobs. That module reads
arguments, loads and saves state, and decides what a halt means; this one only
answers "given these bars, what does the market look like right now" — no
arguments, no files, no clock beyond the panel's own timestamps.

The seam matters for the reason every seam here does: these three functions are
the ones a test wants to call directly, and reaching them through a CLI's
argument parsing is how a test ends up asserting on a `Namespace`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path

import polars as pl

from apps.cli.panels import ENTRY
from core.clock import UTC, as_decision_time, utc_now
from core.config import settings
from core.instruments import InstrumentId
from data.corpactions.continuity import follow_companies
from data.store.bars import NoDataError
from data.store.panel import RESTRICTED_VENUE, PanelStore
from data.universe.moving import moving_list
from quant.strategies.base import MarketView

__all__ = [
    "ADV_WINDOW",
    "SESSIONS_READ",
    "Prices",
    "announced_results",
    "latest_prices",
    "latest_session",
    "latest_view",
    "most_traded",
    "newest_sessions",
    "restricted_bars",
    "results_ahead",
    "traded_in_latest",
    "trailing_adv",
]

#: Sessions of prices the evening decision is made from. More than a year, which
#: is the longest anything in it looks back.
SESSIONS_READ = 300

#: Trailing window for average daily traded value, matching the risk limits.
ADV_WINDOW = 20


def latest_view(history: pl.DataFrame, universe: tuple[InstrumentId, ...]) -> MarketView:
    """Everything observable as of the latest session's publication."""
    last = history["event_time"].max()
    assert isinstance(last, datetime)
    as_of = as_decision_time(datetime.combine(last.date(), time(23, 59), tzinfo=UTC))
    return MarketView(as_of=as_of, history=history, universe=universe)


def latest_session(history: pl.DataFrame) -> date:
    """The newest session in the panel."""
    stamp = history["event_time"].max()
    assert isinstance(stamp, datetime)
    return stamp.date()


def newest_sessions(history: pl.DataFrame, count: int) -> pl.DataFrame:
    """The last `count` sessions of a panel."""
    recent = history["event_time"].unique().sort().tail(count)
    return history.filter(pl.col("event_time").is_in(recent.implode()))


def most_traded(history: pl.DataFrame, top: int) -> tuple[InstrumentId, ...]:
    """The list as it stands this evening, most traded first.

    The function every backtest uses, on the newest session. A share given a
    new identifier last week is still the company it was, so it stays on.
    """
    recent = follow_companies(newest_sessions(history, ENTRY.lookback_days)).traded
    evenings = moving_list(recent, replace(ENTRY, top_n=top)).lists
    return evenings[-1] if evenings else ()


@dataclass(frozen=True)
class Prices:
    """The last close of every share, and the session each one belongs to.

    **The date is not optional.** This was a bare map of closes, and the last
    close of a share that has stopped trading is just as much a number as one
    struck today. HFCL left the ordinary group on 3 September 2026; the book
    bought it that evening and sold it two months later, both at the close of
    2 September.
    """

    session: date
    marks: dict[InstrumentId, Decimal]
    dates: dict[InstrumentId, date]

    @property
    def unpriced(self) -> frozenset[InstrumentId]:
        """Shares with no price in this session. Valued at their last, never traded."""
        return frozenset(i for i, day in self.dates.items() if day < self.session)


def latest_prices(history: pl.DataFrame, session: date | None = None) -> Prices:
    """Each share's last close, and when it was struck.

    Args:
        session: What counts as current. The newest session in `history` unless
            the caller has rows from more than one source.
    """
    latest = (
        history.sort("event_time")
        .group_by("instrument_id")
        .agg(pl.col("close").last(), pl.col("event_time").last().dt.date().alias("day"))
    )
    keys = [InstrumentId(i) for i in latest["instrument_id"]]
    return Prices(
        session=session or latest_session(history),
        marks=dict(zip(keys, (Decimal(str(c)) for c in latest["close"]), strict=True)),
        dates=dict(zip(keys, latest["day"], strict=True)),
    )


def restricted_bars(lake: Path) -> pl.DataFrame:
    """Shares NSE has moved to trade-for-trade, or an empty frame when none are held.

    Used to value and to sell something already owned. Never shown to a
    strategy, which must not choose one.
    """
    store = PanelStore(lake, venue=RESTRICTED_VENUE)
    try:
        return store.view(as_of=as_decision_time(utc_now()))
    except NoDataError:
        return pl.DataFrame()


def traded_in_latest(
    history: pl.DataFrame, universe: tuple[InstrumentId, ...]
) -> tuple[InstrumentId, ...]:
    """The members that have a price in the newest session.

    Membership is measured over sixty sessions, so a share that stopped trading
    yesterday is still a member today. Ranking it would rank a frozen price.
    """
    current = history.filter(pl.col("event_time").dt.date() == latest_session(history))
    present = set(current["instrument_id"])
    return tuple(i for i in universe if i in present)


def trailing_adv(history: pl.DataFrame) -> dict[InstrumentId, Decimal]:
    """Mean traded value over the trailing window, per name."""
    sessions = history["event_time"].unique().sort().tail(ADV_WINDOW)
    window = history.filter(pl.col("event_time").is_in(sessions.implode()))
    value = (
        window.with_columns((pl.col("close") * pl.col("volume")).alias("traded"))
        .group_by("instrument_id")
        .agg(pl.col("traded").mean())
    )
    return {
        InstrumentId(i): Decimal(str(round(v, 2)))
        for i, v in zip(value["instrument_id"], value["traded"], strict=True)
        if v is not None and v > 0
    }


#: How far ahead the results calendar is read for the blackout check.
RESULTS_HORIZON = 30

#: A calendar older than this is treated as no calendar. It reports quiet it
#: cannot vouch for, and clearing an order against a fortnight-old file is
#: worse than leaving it unmeasured.
STALE_CALENDAR_DAYS = 7


def announced_results(
    args: argparse.Namespace,
    history: pl.DataFrame,  # noqa: ARG001 - symmetry with the others
) -> dict[InstrumentId, int]:
    """Sessions until each name reports, where the calendar knows.

    Read here rather than inside the cycle so `PaperSession` stays a pure
    function of its inputs. A name the calendar cannot answer for is absent
    rather than zero, and the risk engine reports that as unmeasured.
    """
    return results_ahead(Path(args.lake) if args.lake else settings.lake)


def results_ahead(lake: Path) -> dict[InstrumentId, int]:
    """Days until each name's announced results, from a calendar still fresh."""
    from data.store.events import EventStore  # noqa: PLC0415

    today = utc_now().date()
    window = EventStore(lake).upcoming(today, within_days=RESULTS_HORIZON, results_only=True)
    if window.observed_at is None or window.age_days > STALE_CALENDAR_DAYS:
        return {}

    found: dict[InstrumentId, int] = {}
    for row in window.rows.iter_rows(named=True):
        instrument_id = row.get("instrument_id")
        if not instrument_id:
            continue
        ahead = (row["event_date"] - today).days
        key = InstrumentId(str(instrument_id))
        if key not in found or ahead < found[key]:
            found[key] = ahead
    return found
