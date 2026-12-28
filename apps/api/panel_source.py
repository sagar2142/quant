"""One reader for the panel, and one cache in front of it — §4, §M2.

Every analytics screen reads the same Parquet. Left to themselves they each
opened it, which on a seven-year panel is seconds of I/O per request and a
different snapshot per endpoint on a screen that fires several at once.

**Cached on a fingerprint, not a clock.** The key is the lake's own modification
time and size, so the cache is exact rather than approximately fresh: an ingest
lands and the next read misses, and nothing else ever does. A time-to-live
would have to choose between serving a stale panel and re-reading one that has
not changed.

**The venue is validated here, once.** A bad venue is a 422 at the edge rather
than an empty frame three layers in that reads as "this symbol has no history".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import lru_cache

import polars as pl
from fastapi import HTTPException

from apps.cli.paper_market import latest_prices, latest_session, restricted_bars
from core.clock import as_decision_time, utc_now
from core.config import settings
from core.instruments import InstrumentId
from data.feeds.nse_indices import BENCHMARK
from data.store.bars import NoDataError
from data.store.indices import IndexStore
from data.store.panel import RESTRICTED_VENUE, PanelStore

MAX_SYMBOLS = 40

#: Rows returned by the symbol search. Enough to pick from, few enough to scan.
SEARCH_LIMIT = 60

#: Candidates named in a 404. Enough to spot the one you meant, few enough to
#: read in a single line.
SUGGESTIONS = 8

#: A cross-section is a comparison; one name is a security screen.
MIN_CROSS_SECTION = 2

#: Symbols accepted by the pairs screen.
#:
#: Lower than `MAX_SYMBOLS` because every unordered pair is tested and the count
#: is quadratic: twenty names is 190 regressions, forty would be 780. It is also
#: a research limit rather than a performance one — searching a larger set makes
#: a spurious cointegration near-certain, and the trial count is the thing that
#: has to be declared.
MAX_PAIR_SYMBOLS = 20

#: Sessions a name needs before it can be tested for cointegration.
#:
#: An ADF on a short series has almost no power, so a shorter name is excluded
#: rather than tested and reported as "not cointegrated" — that verdict would
#: be a statement about the sample rather than the pair.
MIN_PAIR_OBSERVATIONS = 120

#: Trailing window used to rank the symbol search by liquidity.
LIQUIDITY_WINDOW = 60


#: Exchanges this console can serve.
#:
#: **Kept apart rather than merged into one tape.** A name listed on both
#: exchanges has an NSE row and a BSE row with the same ISIN and different
#: prices, and which venue you trade is a decision, not a detail. Merging them
#: here would make that decision silently, for every screen at once (§13.4).
VENUES = ("NSE", "BSE")
DEFAULT_VENUE = "NSE"


__all__ = [
    "DEFAULT_VENUE",
    "LIQUIDITY_WINDOW",
    "MAX_PAIR_SYMBOLS",
    "MAX_SYMBOLS",
    "MIN_CROSS_SECTION",
    "MIN_PAIR_OBSERVATIONS",
    "SEARCH_LIMIT",
    "SUGGESTIONS",
    "VENUES",
    "Tail",
    "_clusters_for",
    "_index_fingerprint",
    "_lake_fingerprint",
    "_latest_marks",
    "_not_found",
    "_panel",
    "_price_tail",
    "_read_panel",
    "_restricted",
    "_symbol_map",
    "_windowed",
    "benchmark",
    "benchmark_names",
    "latest_quote",
    "venue_or_422",
]


def venue_or_422(raw: str | None) -> str:
    """Validate a venue, or say which ones exist."""
    if not raw:
        return DEFAULT_VENUE
    name = raw.upper()
    if name not in VENUES:
        raise HTTPException(status_code=422, detail=f"unknown venue {raw!r}; expected {VENUES}")
    return name


#: One cached panel per venue. Two, not one: the BSE panel is 2.7M rows beside
#: NSE's 3.4M, and evicting one to read the other would make every switch
#: between them a full re-read.
@lru_cache(maxsize=len(VENUES))
def _read_panel(fingerprint: tuple[int, str], venue: str) -> pl.DataFrame:
    """Read one venue's whole panel. Keyed on the lake's own state.

    The fingerprint is not used for anything except cache identity: a different
    fingerprint is a different lake, so `lru_cache` evicts and re-reads.
    """
    del fingerprint
    return PanelStore(settings.lake, venue=venue).view(as_of=as_decision_time(utc_now()))


def _lake_fingerprint(venue: str = DEFAULT_VENUE) -> tuple[int, str]:
    """How many sessions this venue holds and the newest one, as a cache key.

    `sessions()` is a filename glob and touches no file contents, so this costs
    a directory walk rather than a parquet read. Cheap enough to check on every
    request, which is what lets an ingest be picked up without a restart.
    """
    try:
        sessions = PanelStore(settings.lake, venue=venue).sessions()
    except OSError:
        return (0, "")
    return (len(sessions), sessions[-1].isoformat() if sessions else "")


@lru_cache(maxsize=2)
def _read_benchmark(fingerprint: tuple[int, str], name: str) -> pl.DataFrame:
    """One index's whole history. Keyed on the index lake's own state."""
    del fingerprint  # cache identity only
    try:
        return IndexStore(settings.lake).series(name, as_of=as_decision_time(utc_now()))
    except NoDataError:
        return pl.DataFrame()


def _index_fingerprint() -> tuple[int, str]:
    """Sessions of index data held and the newest, as a cache key."""
    try:
        sessions = IndexStore(settings.lake).sessions()
    except OSError:
        return (0, "")
    return (len(sessions), sessions[-1].isoformat() if sessions else "")


def benchmark_names() -> list[str]:
    """Every index the lake holds, from the newest observable session.

    The feed stores all 165 indices NSE publishes because the file contains
    them all; without this only the default benchmark was reachable and the
    rest were ingested decoration.
    """
    try:
        return IndexStore(settings.lake).names(as_of=as_decision_time(utc_now()))
    except (NoDataError, OSError):
        return []


def benchmark(name: str = BENCHMARK) -> pl.DataFrame:
    """The benchmark index series, empty if it has not been ingested.

    Empty rather than raising: the console must still render a risk model with
    the equal-weight market proxy on a lake that has no index in it yet. What
    it must not do is claim the proxy is the index, which is why the model
    carries `market_source`.
    """
    return _read_benchmark(_index_fingerprint(), name)


def _panel(venue: str = DEFAULT_VENUE) -> pl.DataFrame:
    """The whole panel, re-read only when the lake has actually changed.

    Cached because it is large enough that a per-request read would be felt on
    every screen, and keyed on the lake's contents rather than on nothing. The
    previous version cached unconditionally and documented a restart as the way
    to pick up new sessions. That was honest — the staleness the console showed
    was the true age of the panel being served, red light and all — but it made
    a daily-ingest system need a restart after every daily ingest to see the
    day it had just fetched.
    """
    return _read_panel(_lake_fingerprint(venue), venue)


def _not_found(history: pl.DataFrame, name: str) -> str:
    """A 404 that names the near misses.

    "TATA is not in the panel" is true and useless when TATASTEEL, TATAPOWER
    and eight others are. An error that leaves the reader guessing the ticker
    is a dead end; one that lists candidates is a next step.
    """
    matches = (
        history.filter(pl.col("symbol").str.starts_with(name))["symbol"].unique().sort().to_list()
    )
    if not matches:
        # Fall back to a substring search: the typo may be a prefix, not a stem.
        matches = (
            history.filter(pl.col("symbol").str.contains(name, literal=True))["symbol"]
            .unique()
            .sort()
            .to_list()
        )
    if matches:
        listed = ", ".join(matches[:SUGGESTIONS])
        more = f" (+{len(matches) - SUGGESTIONS} more)" if len(matches) > SUGGESTIONS else ""
        return f"{name} is not a ticker. Did you mean: {listed}{more}"
    return f"{name} is not in the panel"


def _windowed(history: pl.DataFrame, sessions: int) -> pl.DataFrame:
    if sessions <= 0:
        return history
    recent = history["event_time"].unique().sort().tail(sessions)
    return history.filter(pl.col("event_time").is_in(recent.implode()))


def latest_quote(symbol: str, venue: str = DEFAULT_VENUE) -> dict[str, object] | None:
    """Identity, last close and ADV for one ticker, or None if unknown.

    **The instrument id is the point.** A ticket types "RELIANCE", but an order
    and a position are keyed on ISIN (§1.1) — a symbol can wear more than one
    ISIN over its life, and 344 names in this panel do. Sending a ticker to a
    broker as though it were an identity is how an order ends up against the
    wrong security after a face-value change.

    The last close and ADV are returned with it because the risk engine needs
    both: without a last price the fat-finger band cannot be evaluated, and it
    blocks rather than passes when it cannot — correctly, since an order whose
    sanity cannot be established has not been established as sane.
    """
    name = symbol.upper()
    recent = _windowed(_panel(venue), LIQUIDITY_WINDOW).filter(pl.col("symbol") == name)
    if recent.is_empty():
        return None
    last = recent.sort("event_time").tail(1)
    turnover = recent.select((pl.col("close") * pl.col("volume")).median().alias("adv")).item()
    return {
        "symbol": name,
        "venue": venue,
        "instrument_id": str(last["instrument_id"][0]),
        "last_close": float(last["close"][0]),
        "adv": float(turnover or 0.0),
        "as_of": last["event_time"][0].date().isoformat(),
    }


# ---- marks, symbols and clusters -------------------------------------
#
# Panel lookups the account screens and the forward test both need. They
# sat in `book.py` and moved with the paper routes when those were split
# out, which left the account side without them -- they belong to neither,
# and this is where the panel is already read.


def _clusters_for(source: object | None, held: tuple[InstrumentId, ...]) -> dict[InstrumentId, str]:
    """Correlation groups over the names currently held.

    Computed for the book rather than the whole panel: the concentration limit
    is about what you are holding, and clustering three thousand names to label
    nine of them would cost seconds per request for no extra information.
    """
    if not held:
        return {}
    from apps.api.panel_source import _panel  # noqa: PLC0415 - shares the cached panel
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
