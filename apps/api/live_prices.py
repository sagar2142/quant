"""Prices as they move, for looking at -- MASTER_PLAN §12.7.

**View only.** Nothing here reaches the panel, a strategy, a risk check or an
order. The algorithm decides once a day on closing prices, and a price that
moved during lunch must not be able to change that by accident.

**One reader, however many windows are open.** A screen names the shares it is
showing and gets back what was last read. A single background thread keeps those
fresh and stops when nobody has asked for a while, so a console left open in
five windows costs the source no more than one.

**Slower when there is nothing to see.** Every few seconds while the exchange is
open, once a minute when it is not, and further apart after a failure: a source
that has started refusing is not helped by being asked more often.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from apps.api.auth import ReadAccess
from apps.api.market_phase import market_phase
from apps.cli.ingest_holidays import expected_sessions
from core.config import settings
from data.feeds.quotes import QUOTE_TIMEOUT, Quote, QuoteFetchResult, fetch_quotes

__all__ = ["LivePrices", "LiveResponse", "build_live_prices_router"]

logger = logging.getLogger("uvicorn.error")

#: Seconds between reads while the exchange is open.
OPEN_EVERY = 3.0
#: And while it is not. The last trade of the day does not change.
SHUT_EVERY = 60.0
#: The longest wait after repeated failures.
LONGEST_WAIT = 120.0
#: A share nobody has asked about for this long is dropped.
FORGET_AFTER = 30.0
#: Shares one screen may follow.
MAX_SYMBOLS = 60

Phase = Literal["open", "pre_open", "closed"]
Fetch = Callable[[tuple[str, ...]], QuoteFetchResult]


class LivePrice(BaseModel):
    price: float
    previous_close: float | None
    change_pct: float | None
    #: When the trade was struck, by the source's own clock.
    struck_at: datetime
    age_seconds: float


class LiveResponse(BaseModel):
    phase: Phase
    source: str
    #: How often the prices are being refreshed right now, in seconds.
    every_seconds: float
    prices: dict[str, LivePrice]
    #: Shares the source has no price for.
    missing: list[str]
    #: Why the last read failed. Empty when it did not; the prices beside a
    #: reason are the ones from before.
    error: str


def _exchange_phase() -> Phase:
    return market_phase(calendar=expected_sessions(settings.lake)).phase


class LivePrices:
    """Keeps the shares being looked at fresh, and nothing else.

    Args:
        fetch: Reads a batch of shares. Injected for tests.
        phase: Whether the exchange is open. Injected for tests.
        clock: Seconds that only go forward. Injected for tests.
        background: False leaves the refreshing to `refresh`, for tests.
    """

    def __init__(
        self,
        fetch: Fetch | None = None,
        phase: Callable[[], Phase] = _exchange_phase,
        clock: Callable[[], float] = time.monotonic,
        background: bool = True,
    ) -> None:
        self._client = httpx.Client(
            timeout=QUOTE_TIMEOUT, headers={"User-Agent": "Mozilla/5.0 (neutron)"}
        )
        self._fetch = fetch or (lambda symbols: fetch_quotes(symbols, client=self._client))
        self._phase = phase
        self._clock = clock
        self._background = background
        self._lock = threading.Lock()
        self._asked: dict[str, float] = {}
        self._quotes: dict[str, Quote] = {}
        self._missing: set[str] = set()
        self._failures = 0
        self._error = ""
        self._running = False

    @property
    def every(self) -> float:
        """How long to wait before the next read."""
        base = OPEN_EVERY if self._phase() != "closed" else SHUT_EVERY
        return float(min(max(LONGEST_WAIT, base), base * 2**self._failures))

    def read(self, symbols: tuple[str, ...]) -> LiveResponse:
        """What is known about these shares, asking first about any new one."""
        now = self._clock()
        with self._lock:
            unknown = [s for s in symbols if s not in self._quotes and s not in self._missing]
            self._asked.update(dict.fromkeys(symbols, now))
        if unknown:
            self._store(tuple(unknown))
        self._start()
        with self._lock:
            return LiveResponse(
                phase=self._phase(),
                source="Yahoo",
                every_seconds=self.every,
                prices={s: _shown(self._quotes[s]) for s in symbols if s in self._quotes},
                missing=[s for s in symbols if s in self._missing],
                error=self._error,
            )

    def refresh(self) -> bool:
        """Read every share still wanted. False when there are none."""
        cutoff = self._clock() - FORGET_AFTER
        with self._lock:
            self._asked = {s: at for s, at in self._asked.items() if at >= cutoff}
            wanted = tuple(sorted(self._asked))
            # Forgotten entirely, so a share looked at again tomorrow is read
            # again rather than shown at the price it had when it was dropped.
            self._quotes = {s: q for s, q in self._quotes.items() if s in self._asked}
            self._missing &= self._asked.keys()
        if not wanted:
            return False
        self._store(wanted)
        return True

    def _store(self, symbols: tuple[str, ...]) -> None:
        result = self._fetch(symbols)
        with self._lock:
            self._quotes.update(
                {s: q for s, q in result.quotes.items() if not self._is_older(s, q)}
            )
            if result.quotes:
                # The source is answering, so what it left out it does not have.
                self._missing |= result.failures.keys()
                self._missing -= result.quotes.keys()
                self._failures, self._error = 0, ""
            elif result.failures:
                self._failures += 1
                self._error = next(iter(result.failures.values()))

    def _is_older(self, symbol: str, quote: Quote) -> bool:
        """Whether a later trade is already held. Answers can arrive out of order."""
        held = self._quotes.get(symbol)
        return held is not None and quote.quoted_at < held.quoted_at

    def _start(self) -> None:
        with self._lock:
            if self._running or not self._background:
                return
            self._running = True
        threading.Thread(target=self._keep_fresh, name="live-prices", daemon=True).start()

    def _keep_fresh(self) -> None:
        try:
            while True:
                time.sleep(self.every)
                if not self.refresh():
                    return
        except Exception:
            logger.exception("the live price reader stopped; the next request starts it again")
        finally:
            with self._lock:
                self._running = False


def _shown(quote: Quote) -> LivePrice:
    before = quote.previous_close
    return LivePrice(
        price=float(quote.price),
        previous_close=float(before) if before else None,
        change_pct=float(quote.price / before - 1) if before else None,
        struck_at=quote.quoted_at,
        age_seconds=quote.age_seconds,
    )


def build_live_prices_router(prices: LivePrices | None = None) -> APIRouter:
    router = APIRouter(tags=["market"])
    live = prices or LivePrices()

    @router.get("/live/prices", response_model=LiveResponse, dependencies=[ReadAccess])
    def live_prices(symbols: str = Query(..., max_length=2_000)) -> LiveResponse:
        """The last trade of each share, and how long ago it was."""
        wanted = tuple(dict.fromkeys(s.strip().upper() for s in symbols.split(",") if s.strip()))
        if not wanted or len(wanted) > MAX_SYMBOLS:
            raise HTTPException(status_code=422, detail=f"name between 1 and {MAX_SYMBOLS} shares")
        return live.read(wanted)

    return router
