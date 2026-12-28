"""Intraday candles from Yahoo — MASTER_PLAN §1.2, §12.6.

**Chart pixels only. Never the panel, never a factor, never an order.**

Groww is the broker and stays the broker: orders, positions, funds, margins and
the option chain all come from it. What it does not sell is historical candle
data -- `/historical/candle/range` answers 403 on a key without that
entitlement, while `/positions/user`, `/margins/detail/user` and `/order/list`
on the same token answer 200. So intraday charts had no source at all.

This is that source, and it is deliberately the narrowest one that works. Yahoo
is unofficial, delayed, and adjusts prices on its own schedule, so a close here
will not tie out to the bhavcopy to the paisa. That is tolerable for a picture
someone is reading a trend off, and intolerable anywhere a number is paid,
reconciled or researched -- which is why nothing in this module reaches the
panel, and why the response says `yahoo` so the screen can name its own source.

The same endpoint already backs the live quote in `quotes.py`; this asks it for
the candle arrays rather than the `meta` block.

**Yahoo's own limits, which are the interval list's limits too.** One-minute
data goes back seven days and the rest sixty, and asking for more returns fewer
bars rather than an error -- a silent truncation, so the caller is told the
ceiling instead of discovering it.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

__all__ = [
    "YAHOO_INTERVALS",
    "CandleFetchError",
    "fetch_candles",
    "yahoo_symbol",
]


class CandleFetchError(RuntimeError):
    """Yahoo could not be read. Never returns an empty series instead.

    An empty candle list would draw a blank chart, which reads as "this
    security did not trade" rather than "this request failed".
    """


#: Our interval key -> (Yahoo's interval, how many days it serves).
#:
#: Only what Yahoo actually returns. 10m and 4H are absent because it does not
#: serve them, and deriving them by folding finer bars would put a number on
#: screen that no source published -- at a 6h15m NSE session, a 4H bar is one
#: full bar and a stub, which is a worse answer than not offering it.
YAHOO_INTERVALS: dict[str, tuple[str, int]] = {
    "1m": ("1m", 7),
    "5m": ("5m", 60),
    "15m": ("15m", 60),
    "1h": ("60m", 60),
}

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"

#: Yahoo refuses a bare client. The quote feed learned this already.
HEADERS = {"User-Agent": "Mozilla/5.0"}

REQUEST_TIMEOUT = 10.0

#: Yahoo's own suffixes. A ticker with neither is not addressable here.
VENUE_SUFFIX = {"NSE": ".NS", "BSE": ".BO"}


def yahoo_symbol(symbol: str, venue: str = "NSE") -> str:
    """RELIANCE on NSE -> RELIANCE.NS; on BSE -> RELIANCE.BO."""
    suffix = VENUE_SUFFIX.get(venue.upper())
    if suffix is None:
        raise CandleFetchError(f"no Yahoo namespace for venue {venue!r}")
    return f"{symbol.upper()}{suffix}"


@dataclass(frozen=True)
class Candles:
    """Epoch seconds and the five series, all the same length."""

    timestamps: list[int]
    open: list[float]  # lint: allow-money-float
    high: list[float]  # lint: allow-money-float
    low: list[float]  # lint: allow-money-float
    close: list[float]  # lint: allow-money-float
    volume: list[float]  # lint: allow-money-float


def _rows(payload: dict[str, object]) -> Candles:
    """Yahoo's column arrays, with the incomplete bars dropped.

    A forming bar arrives with nulls in it, and a null plotted as zero is a
    candle that wicks to the axis. Dropped by index across every series at once
    so the five stay aligned -- filtering them one at a time is how a close
    ends up beside another bar's volume.
    """
    chart = payload.get("chart")
    if not isinstance(chart, dict):
        raise CandleFetchError("Yahoo returned no chart block")
    error = chart.get("error")
    if error:
        raise CandleFetchError(f"Yahoo refused: {error}")
    results = chart.get("result")
    if not isinstance(results, list) or not results:
        raise CandleFetchError("Yahoo returned no result for this symbol")

    first = results[0]
    stamps = first.get("timestamp") or []
    indicators = first.get("indicators", {})
    quote = (indicators.get("quote") or [{}])[0]

    keep = [
        i
        for i, _ in enumerate(stamps)
        if all(
            isinstance((quote.get(field) or [None] * len(stamps))[i], int | float)
            for field in ("open", "high", "low", "close")
        )
    ]

    def series(field: str) -> list[float]:  # lint: allow-money-float
        values = quote.get(field) or []
        return [float(values[i]) for i in keep]  # lint: allow-money-float

    return Candles(
        timestamps=[int(stamps[i]) for i in keep],
        open=series("open"),
        high=series("high"),
        low=series("low"),
        close=series("close"),
        # Volume can legitimately be null on a bar that printed no trade, and
        # zero is the honest reading for it -- unlike a price, which has no
        # sensible zero.
        volume=[
            float((quote.get("volume") or [0])[i] or 0) for i in keep
        ],  # lint: allow-money-float
    )


def fetch_candles(
    symbol: str,
    interval: str,
    days: int,
    venue: str = "NSE",
    client: httpx.Client | None = None,
) -> Candles:
    """Intraday candles for one security.

    Args:
        symbol: Plain ticker. The venue suffix is added here.
        interval: One of `YAHOO_INTERVALS`.
        days: Trailing window. Capped at what Yahoo serves for the interval,
            because asking beyond it truncates silently.
        venue: NSE or BSE.
        client: Injected for tests. No test here touches the network.

    Raises:
        CandleFetchError: on an unknown interval, a refusal, or an unreadable
            payload. Never an empty series: a blank chart reads as a security
            that did not trade rather than a request that failed.
    """
    mapped = YAHOO_INTERVALS.get(interval.lower())
    if mapped is None:
        raise CandleFetchError(
            f"Yahoo does not serve {interval!r}; it serves {sorted(YAHOO_INTERVALS)}"
        )
    yahoo_interval, ceiling = mapped
    window = max(1, min(days or ceiling, ceiling))

    http = client or httpx.Client(timeout=REQUEST_TIMEOUT, headers=HEADERS)
    try:
        response = http.get(
            CHART_URL.format(symbol=yahoo_symbol(symbol, venue)),
            params={"interval": yahoo_interval, "range": f"{window}d"},
        )
    except httpx.HTTPError as exc:
        raise CandleFetchError(f"could not reach Yahoo: {exc}") from exc
    finally:
        if client is None:
            http.close()

    if response.status_code == httpx.codes.NOT_FOUND:
        raise CandleFetchError(f"Yahoo does not know {yahoo_symbol(symbol, venue)}")
    if not response.is_success:
        raise CandleFetchError(f"Yahoo returned HTTP {response.status_code}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise CandleFetchError("Yahoo returned a body that is not JSON") from exc

    return _rows(payload)
