"""Prices during the day, for display -- MASTER_PLAN §3.3, §12.7.

**This is not a research feed and must never become one.** Everything in
`quant/` and `engine/` reads the panel, which carries `receive_time` on every
row so a decision can only see what had actually arrived. A quote fetched now
has no such history: it is today's price with no record of when it would have
been knowable, and joining it to the panel would silently destroy the
point-in-time discipline the whole system rests on (§3). Nothing here is
importable from the research path, and the import contract enforces that.

**What it is for.** The console marks a book at the previous session's close,
because that is the freshest price the panel holds. During a trading day that
number is hours old, and an operator looking at a position is entitled to know
what it is worth now rather than what it was worth last night.

**Its age is measured, never assumed.** Yahoo has been fifteen minutes behind
NSE and, when this was measured on 28 December 2026, one to six seconds
behind. It promises neither. Every quote carries the moment the trade was
struck, from the vendor's own field, and that travels to the screen untouched:
a quote labelled with its age is useful, and one presented as live is a lie
that costs money the first time somebody sizes an order against it.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from uuid import uuid4

import httpx

from core.clock import UTC, utc_now

__all__ = ["BATCH", "QUOTE_TIMEOUT", "Quote", "QuoteFetchResult", "fetch_quotes"]

#: Yahoo's sparkline endpoint: the last trade of many symbols in one request,
#: with no key. Its proper quote endpoint has needed a cookie since 2023.
QUOTE_URL = "https://query1.finance.yahoo.com/v7/finance/spark"

#: Symbols per request. Yahoo refuses twenty-one.
BATCH = 20

#: Seconds before a quote request is abandoned. Short on purpose: this decorates
#: a console that must stay responsive, and a slow quote is worth less than a
#: fast admission that there is none.
QUOTE_TIMEOUT = 4.0

#: Requests in flight at once. This is a courtesy endpoint, not one to hammer.
CONCURRENCY = 3

#: The coarsest series it will send. Only the block beside it is wanted.
SPARK_PARAMS = {"range": "1d", "interval": "1d"}


@dataclass(frozen=True)
class Quote:
    """One instrument's most recent traded price, and when it was struck."""

    symbol: str
    price: Decimal
    #: When the exchange recorded this trade, from the vendor's own field.
    #: Never `utc_now()`: stamping arrival time onto a delayed quote is how a
    #: fifteen-minute-old price starts looking current.
    quoted_at: datetime
    currency: str = "INR"
    #: The vendor's previous close, so a change can be shown without subtracting
    #: one source's price from another's. None when it did not say.
    previous_close: Decimal | None = None

    @property
    def age_seconds(self) -> float:
        return max(0.0, (utc_now() - self.quoted_at).total_seconds())


@dataclass(frozen=True)
class QuoteFetchResult:
    """Quotes that arrived, and the symbols that did not.

    Failures are returned rather than logged, for the same reason the corporate
    action loader returns them: a missing quote and a quote of zero are
    different, and a caller that cannot tell them apart will eventually treat
    one as the other.
    """

    quotes: dict[str, Quote]
    failures: dict[str, str]

    @property
    def stalest_seconds(self) -> float | None:
        """Age of the oldest quote, or None when none arrived."""
        return max((q.age_seconds for q in self.quotes.values()), default=None)


def _to_decimal(value: object) -> Decimal | None:
    """Vendor numbers arrive as floats; money does not stay one (§14.1.2)."""
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _parse(row: dict[str, object]) -> Quote | None:
    """One quote, or None when it lacks a price or a timestamp.

    A row missing either is dropped rather than defaulted. A quote with an
    invented timestamp cannot be aged, and an unaged quote is indistinguishable
    from a fresh one on screen.
    """
    raw_symbol = row.get("symbol")
    price = _to_decimal(row.get("regularMarketPrice"))
    struck = row.get("regularMarketTime")
    if not isinstance(raw_symbol, str) or price is None or not isinstance(struck, int | float):
        return None
    return Quote(
        symbol=raw_symbol.removesuffix(".NS"),
        price=price,
        quoted_at=datetime.fromtimestamp(float(struck), tz=UTC),
        currency=str(row.get("currency") or "INR"),
        previous_close=_to_decimal(row.get("previousClose") or row.get("chartPreviousClose")),
    )


def _metas(payload: object) -> list[dict[str, object]]:
    """The per-symbol blocks of one answer. Raises when it is not that shape."""
    if not isinstance(payload, dict):
        raise TypeError(f"expected an object, got {type(payload).__name__}")
    return [row["response"][0]["meta"] for row in payload["spark"]["result"] or []]


def _fetch_batch(session: httpx.Client, symbols: tuple[str, ...]) -> QuoteFetchResult:
    # The answer may be cached for five minutes at each of several servers, so
    # asking the same address again returned copies up to forty seconds old, and
    # not in order. An address nobody has asked for is answered fresh.
    params = {
        **SPARK_PARAMS,
        "symbols": ",".join(f"{symbol}.NS" for symbol in symbols),
        "_": uuid4().hex,
    }
    try:
        response = session.get(QUOTE_URL, params=params)
        response.raise_for_status()
        rows = _metas(response.json())
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return QuoteFetchResult({}, dict.fromkeys(symbols, reason))

    parsed = [quote for quote in map(_parse, rows) if quote is not None]
    quotes = {quote.symbol: quote for quote in parsed if quote.symbol in symbols}
    missing = [symbol for symbol in symbols if symbol not in quotes]
    return QuoteFetchResult(quotes, dict.fromkeys(missing, "no price in the response"))


def fetch_quotes(
    symbols: tuple[str, ...],
    client: httpx.Client | None = None,
    timeout: float = QUOTE_TIMEOUT,
) -> QuoteFetchResult:
    """Most recent traded price per NSE symbol, with its own timestamp.

    Args:
        symbols: Bare NSE tickers. The `.NS` suffix is added and stripped here
            so no caller has to know about Yahoo's naming.
        client: Injected for tests, and by a caller that asks every few seconds
            and wants one connection kept open.

    Returns:
        A `QuoteFetchResult`. Network failure is reported per symbol rather than
        raised: a console that 500s because a quote vendor is down is less
        useful than one that shows last night's close and says so.
    """
    wanted = tuple(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if not wanted:
        return QuoteFetchResult({}, {})

    batches = [wanted[start : start + BATCH] for start in range(0, len(wanted), BATCH)]
    session = client or httpx.Client(
        timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (neutron)"}
    )
    quotes: dict[str, Quote] = {}
    failures: dict[str, str] = {}
    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            for result in pool.map(lambda batch: _fetch_batch(session, batch), batches):
                quotes.update(result.quotes)
                failures.update(result.failures)
    finally:
        if client is None:
            session.close()
    return QuoteFetchResult(quotes=quotes, failures=failures)
