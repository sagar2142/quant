"""Held shares that fell hard in the newest session -- MASTER_PLAN §12.7.

CUPID lost 23% on 30 December 2026 and 32% the day after. The main paper
account held it on both days and bought more on the second, and the opening
screen said that everything was running. It was: the algorithm leaves the last
few sessions out of its ranking, so a crash is nothing it reacts to. That makes
it something the person watching has to be told.

**Only told.** Nothing is sold because of this. A rule that sells on a fall has
to be tested first, like every other rule.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import polars as pl

from apps.api.panel_source import _lake_fingerprint
from apps.api.paper_books import MAIN_BOOK
from apps.cli.paper_compare import find_books
from apps.cli.paper_market import restricted_bars
from core.clock import as_decision_time, utc_now
from core.config import settings
from core.instruments import InstrumentId
from data.corpactions.continuity import follow_companies
from data.store.panel import RESTRICTED_VENUE, PanelStore
from trading.paper.state import PaperStateStore, StateCorruptError

__all__ = ["BIG_FALL", "Fall", "Move", "falls_held", "last_moves", "newest_falls"]

#: A tenth of the price. No share may be more than a tenth of the account, so
#: this is where one of them alone can cost it a hundredth in a day.
BIG_FALL = 0.10


@dataclass(frozen=True)
class Move:
    symbol: str
    session: date
    #: As a fraction, negative for a fall.
    change: float


@dataclass(frozen=True)
class Fall:
    move: Move
    #: The paper accounts holding it.
    books: tuple[str, ...]


def last_moves(bars: pl.DataFrame) -> dict[InstrumentId, Move]:
    """Each share's change over the newest session, with splits taken out.

    Args:
        bars: The newest two sessions. A share missing from either is left out:
            its last change belongs to some other day.
    """
    if bars.is_empty():
        return {}
    ordered = follow_companies(bars).adjusted.sort("event_time")
    lines = ordered.group_by("instrument_id").agg(
        pl.col("symbol").last(),
        pl.col("event_time").last().dt.date().alias("session"),
        pl.col("close").first().alias("before"),
        pl.col("close").last().alias("after"),
        pl.col("event_time").dt.date().n_unique().alias("days"),
    )
    traded = lines.filter((pl.col("days") > 1) & (pl.col("before") > 0))
    return {
        InstrumentId(name): Move(str(symbol), session, after / before - 1)
        for name, symbol, session, before, after in traded.select(
            "instrument_id", "symbol", "session", "before", "after"
        ).iter_rows()
    }


def falls_held(
    moves: dict[InstrumentId, Move], held: Iterable[tuple[str, frozenset[InstrumentId]]]
) -> list[Fall]:
    """The big falls among what the accounts hold, worst first."""
    holders: dict[InstrumentId, list[str]] = {}
    for book, names in held:
        for name in names:
            if name in moves and moves[name].change <= -BIG_FALL:
                holders.setdefault(name, []).append(book)
    falls = [Fall(moves[name], tuple(books)) for name, books in holders.items()]
    return sorted(falls, key=lambda fall: (fall.move.change, fall.move.symbol))


@lru_cache(maxsize=1)
def _read_moves(
    fingerprint: tuple[int, str], restricted: tuple[int, str]
) -> dict[InstrumentId, Move]:
    del fingerprint, restricted  # cache identity only
    store = PanelStore(settings.lake)
    sessions = store.sessions()
    if len(sessions) < 2:  # noqa: PLR2004 - a change needs two
        return {}
    start = sessions[-2]
    bars = store.view(as_of=as_decision_time(utc_now()), start=start)
    aside = restricted_bars(settings.lake)
    if not aside.is_empty():
        recent = aside.filter(pl.col("event_time").dt.date() >= start)
        bars = pl.concat([bars, recent.select(bars.columns)])
    return last_moves(bars)


def _held(store: PaperStateStore) -> frozenset[InstrumentId]:
    try:
        return frozenset(store.restore().portfolio.open_positions())
    except StateCorruptError:
        # Already a notice of its own.
        return frozenset()


def newest_falls(state_dir: Path) -> list[Fall]:
    """What the paper accounts hold that fell by a tenth or more."""
    held = [
        (MAIN_BOOK if store.root == state_dir else store.root.name, _held(store))
        for store in find_books(state_dir)
    ]
    try:
        moves = _read_moves(_lake_fingerprint(), _lake_fingerprint(RESTRICTED_VENUE))
    except Exception:  # noqa: BLE001 - a monitoring surface must not 500 on data
        return []
    return falls_held(moves, held)
