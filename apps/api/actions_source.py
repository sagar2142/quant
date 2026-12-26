"""Splits and dividends for the console, asked for once -- MASTER_PLAN §9.

Opening a security makes three requests, and each one asked Yahoo for the same
corporate actions. That was half the wait. It also let one page disagree with
itself: when a single one of those calls failed, its panel drew raw prices, and
a 1:1 bonus appeared as a crash beside figures that had been adjusted for it.

So one answer serves the whole page. It is kept for a few hours, because
actions are announced days ahead of taking effect.

**A failure is never remembered as "no actions".** A symbol that could not be
looked up is left out of the result, which is how the caller knows its prices
are raw and can say so. If an older answer exists it is used instead: last
night's list of splits is a far better guess than none.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

import polars as pl

from apps.cli import terminal
from data.corpactions.actions import CorporateAction

__all__ = ["ActionBook", "load_actions"]

#: How long a good answer is reused.
FRESH_SECONDS = 6 * 60 * 60.0

#: How long to wait after a failure before asking again. Long enough that a
#: machine with no network does not hold every screen up for its timeout.
RETRY_SECONDS = 60.0

Actions = dict[str, list[CorporateAction]]


@dataclass(frozen=True)
class _Answer:
    #: None when the source has never answered for this symbol.
    actions: list[CorporateAction] | None
    ask_again_at: float


class ActionBook:
    """Remembers corporate actions per symbol."""

    def __init__(
        self,
        fetch: Callable[[pl.DataFrame, list[str]], Actions] = terminal.load_actions,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._fetch = fetch
        self._clock = clock
        self._answers: dict[str, _Answer] = {}
        # One lock per symbol: the page's requests arrive together, and the
        # second should wait for the first one's answer rather than repeat it.
        self._locks: defaultdict[str, Lock] = defaultdict(Lock)
        self._guard = Lock()

    def load(self, history: pl.DataFrame, symbols: list[str]) -> Actions:
        """Actions for each symbol that could be looked up.

        A symbol missing from the result has unknown actions, not zero.
        """
        out: Actions = {}
        for symbol in symbols:
            with self._guard:
                lock = self._locks[symbol]
            with lock:
                actions = self._one(history, symbol)
            if actions is not None:
                out[symbol] = actions
        return out

    def _one(self, history: pl.DataFrame, symbol: str) -> list[CorporateAction] | None:
        now = self._clock()
        known = self._answers.get(symbol)
        if known is not None and now < known.ask_again_at:
            return known.actions

        found = self._fetch(history, [symbol]).get(symbol)
        if found is not None:
            self._answers[symbol] = _Answer(found, now + FRESH_SECONDS)
            return found

        earlier = known.actions if known is not None else None
        self._answers[symbol] = _Answer(earlier, now + RETRY_SECONDS)
        return earlier


#: The one the routes share.
_book = ActionBook()


def load_actions(history: pl.DataFrame, symbols: list[str]) -> Actions:
    """Drop-in for `apps.cli.terminal.load_actions`, with a memory."""
    return _book.load(history, symbols)
