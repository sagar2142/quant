"""The newest price and name of each share -- MASTER_PLAN §12.5.

Lookups the account screens, the paper books and the algorithm's answers all
need. They belong to none of those, and reading them here means they cannot
disagree about what a holding is worth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import lru_cache

import polars as pl

from apps.api.panel_source import _lake_fingerprint, _panel
from apps.cli.paper_market import latest_prices, latest_session, restricted_bars
from core.config import settings
from core.instruments import InstrumentId
from data.store.panel import RESTRICTED_VENUE

__all__ = [
    "Tail",
    "_clusters_for",
    "_latest_marks",
    "_price_tail",
    "_restricted",
    "_symbol_map",
    "_tail",
]


def _clusters_for(source: object | None, held: tuple[InstrumentId, ...]) -> dict[InstrumentId, str]:
    """Correlation groups over the names currently held.

    Computed for the book rather than the whole panel: the concentration limit
    is about what you are holding, and clustering three thousand names to label
    nine of them would cost seconds per request for no extra information.
    """
    if not held:
        return {}
    from quant.analytics.clusters import assign_clusters  # noqa: PLC0415

    try:
        history = source if isinstance(source, pl.DataFrame) else _panel()
        return assign_clusters(history, held)
    except Exception:  # noqa: BLE001 - a monitoring surface must not 500 on data
        return {}


def _symbol_map(source: object | None) -> dict[InstrumentId, str]:
    """Current venue symbol per instrument, for display only.

    An `instrument_id` is `NSE:INE340A01012`, so taking the last colon-segment
    yielded the ISIN and the Positions screen listed twelve-character ISINs
    where an operator expects BIRLACORPN. Resolved from the panel instead.

    Display only, and deliberately so: §3.3 is explicit that a symbol is not
    identity. The `instrument_id` remains the key everywhere it matters, and a
    name whose ticker cannot be resolved falls back to showing the id rather
    than an empty cell.
    """
    return _resolve(source).symbols


def _latest_marks(source: object | None) -> dict[InstrumentId, Decimal]:
    """Most recent close per instrument, for marking the book.

    Falls back to an empty map when the panel cannot be read: positions then
    show at cost, which is visibly wrong rather than invisibly stale.
    """
    return _resolve(source).marks


def _price_tail(source: object | None) -> Tail:
    """The same closes with the session each belongs to, for a screen that shows
    a holding and must say when its price is old."""
    return _resolve(source)


@dataclass(frozen=True)
class Tail:
    """The newest thing known about each instrument."""

    marks: dict[InstrumentId, Decimal] = field(default_factory=dict)
    symbols: dict[InstrumentId, str] = field(default_factory=dict)
    #: The session each close was struck in.
    dates: dict[InstrumentId, date] = field(default_factory=dict)
    #: Shares whose newest price came from NSE's trade-for-trade group.
    restricted: frozenset[InstrumentId] = frozenset()
    #: The newest session in the ordinary panel. None when there is no panel.
    session: date | None = None


def _tail(history: pl.DataFrame, restricted: pl.DataFrame | None = None) -> Tail:
    """Last close, its session and last symbol per instrument.

    A share NSE has moved to trade-for-trade leaves the ordinary panel and goes
    on trading. Its rows are read here too, so something already held is priced
    at what it is worth rather than at the last day it was ordinary.
    """
    if history.is_empty():
        return Tail()
    session = latest_session(history)
    columns = ["event_time", "instrument_id", "symbol", "close"]
    rows = history.select(columns)
    limited: frozenset[InstrumentId] = frozenset()
    if restricted is not None and not restricted.is_empty():
        ordinary = latest_prices(rows, session).dates
        aside = latest_prices(restricted, session).dates
        limited = frozenset(i for i, day in aside.items() if i not in ordinary or day > ordinary[i])
        rows = pl.concat([rows, restricted.select(columns)])
    prices = latest_prices(rows, session)
    names = rows.sort("event_time").group_by("instrument_id").agg(pl.col("symbol").last())
    symbols = {
        InstrumentId(i): str(s)
        for i, s in zip(names["instrument_id"], names["symbol"], strict=True)
    }
    return Tail(prices.marks, symbols, prices.dates, limited, session)


def _restricted() -> pl.DataFrame:
    """The trade-for-trade panel, re-read only when it has changed."""
    return _read_restricted(_lake_fingerprint(RESTRICTED_VENUE))


@lru_cache(maxsize=1)
def _read_restricted(fingerprint: tuple[int, str]) -> pl.DataFrame:
    del fingerprint  # cache identity only
    return restricted_bars(settings.lake)


@lru_cache(maxsize=1)
def _read_tail(fingerprint: tuple[int, str], restricted: tuple[int, str]) -> Tail:
    """`_tail` over one state of the lake.

    **The console polls once a second**, and three endpoints need these maps.
    Sorting 3.4M rows per request meant three full sorts per second for a result
    that changes once a day. Keyed on the lake as `_read_panel` is: cached on
    nothing, it went on marking the book at the closes it started with after
    every ingest, beside a feed light reporting the new session.
    """
    del fingerprint, restricted  # cache identity only
    return _tail(_panel(), _restricted())


def _cached_tail() -> Tail:
    return _read_tail(_lake_fingerprint(), _lake_fingerprint(RESTRICTED_VENUE))


def _resolve(source: object | None) -> Tail:
    """Marks and symbols, from an injected panel or the cached one.

    An injected frame is a test fixture and is never cached — caching it would
    leak one test's panel into the next.
    """
    try:
        if isinstance(source, pl.DataFrame):
            return _tail(source)
        return _cached_tail()
    except Exception:  # noqa: BLE001 - a monitoring surface must not 500 on data
        return Tail()
