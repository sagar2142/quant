"""Candles at any interval — MASTER_PLAN §12.6, §3.

**Two sources, and the boundary between them is the session.** Daily and weekly
candles come from the panel this system stores: free, offline, and complete
back to 2019 for NSE. Anything finer has to come from the broker, because the
lake holds bhavcopy and a bhavcopy is one row per session — there is no
intraday in it to slice.

**Intraday is never written into the panel.** Everything in `quant/` and
`engine/` reads rows carrying a `receive_time`, so a decision can only see what
had arrived by then (§3). Broker candles carry no such stamp, and joining them
to the panel would quietly destroy the point-in-time discipline the research
plane rests on. They are for looking at, not for backtesting.

**The limits are the broker's, and they are reported rather than hidden.**
Groww keeps three months of intraday and caps the span of a single request by
interval — seven days at one minute, a hundred and fifty at an hour. Asking for
more returns an error, so this refuses first, naming the limit it hit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from apps.api.auth import ReadAccess
from core.clock import utc_now

__all__ = ["INTERVALS", "build_candles_router"]


@dataclass(frozen=True)
class Interval:
    """One candle size, and what the data behind it allows."""

    key: str
    label: str
    minutes: int
    #: Longest span a single request may cover, in days. None means no limit.
    max_span_days: int | None
    #: How far back the source holds this interval, in days. None means all.
    history_days: int | None
    #: Daily and coarser come from the panel; the rest need a broker.
    from_panel: bool


#: Intervals offered, in the order a chart should show them.
INTERVALS: tuple[Interval, ...] = (
    Interval("1m", "1m", 1, 7, 7, False),
    Interval("5m", "5m", 5, 60, 60, False),
    Interval("15m", "15m", 15, 60, 60, False),
    Interval("1h", "1H", 60, 60, 60, False),
    Interval("1d", "1D", 1440, None, None, True),
    Interval("1w", "1W", 10080, None, None, True),
)

BY_KEY = {interval.key: interval for interval in INTERVALS}


class IntervalInfo(BaseModel):
    key: str
    label: str
    minutes: int
    intraday: bool
    max_span_days: int | None
    history_days: int | None
    available: bool
    detail: str


class CandleResponse(BaseModel):
    symbol: str
    venue: str
    interval: str
    source: str
    dates: list[str]
    open: list[float]
    high: list[float]
    low: list[float]
    close: list[float]
    volume: list[float]


def _intraday_available(interval: Interval) -> tuple[bool, str]:
    """Whether intraday can be fetched, and why not when it cannot.

    **Nothing to do with the broker any more.** This asked `live_gates` first
    -- live environment, live flag, credentials, kill switch -- so charting a
    one-minute bar required the system to be armed for real trading, and the
    reason it gave pointed at a setting the operator should not change. It
    then asked `credential_gate`, which was right while Groww was the source
    and wrong the moment it stopped being one.

    Candles now come from Yahoo, which wants no credentials, no account and no
    plane. So the only question left is whether the source publishes this
    interval, and the answer does not depend on who is asking.
    """
    from data.feeds.yahoo_candles import YAHOO_INTERVALS  # noqa: PLC0415 - avoids a cycle

    if interval.key in YAHOO_INTERVALS:
        return True, "available"
    return False, f"{interval.label} is not published by the candle source"


def _from_panel(symbol: str, venue: str, sessions: int, interval: Interval) -> CandleResponse:
    """Daily and weekly, from the stored panel."""
    import polars as pl  # noqa: PLC0415

    from apps.api.actions_source import load_actions  # noqa: PLC0415
    from apps.api.panel_source import (  # noqa: PLC0415
        _panel,
        _windowed,
        venue_or_422,
    )
    from apps.cli.terminal import series_for  # noqa: PLC0415

    history = _windowed(_panel(venue_or_422(venue)), sessions)
    name = symbol.upper()
    rows = series_for(history, name, load_actions(history, [name]))
    if rows.is_empty():
        raise HTTPException(status_code=404, detail=f"{name} is not in the {venue} panel")

    if interval.key == "1w":
        # Weekly bars are built from daily ones rather than fetched: the open
        # of the week, the extremes within it, the last close, the summed
        # volume. Grouped on the week start so a partial final week is still a
        # bar rather than being dropped.
        rows = (
            rows.sort("event_time")
            .group_by_dynamic("event_time", every="1w")
            .agg(
                pl.col("open").first(),
                pl.col("high").max(),
                pl.col("low").min(),
                pl.col("close").last(),
                pl.col("volume").sum(),
            )
        )

    return CandleResponse(
        symbol=name,
        venue=venue.upper(),
        interval=interval.key,
        source="panel",
        dates=[d.date().isoformat() for d in rows["event_time"].to_list()],
        open=[float(v) for v in rows["open"].to_list()],
        high=[float(v) for v in rows["high"].to_list()],
        low=[float(v) for v in rows["low"].to_list()],
        close=[float(v) for v in rows["close"].to_list()],
        volume=[float(v) for v in rows["volume"].to_list()],
    )


def _from_yahoo(
    symbol: str,
    venue: str,
    sessions: int,
    interval: Interval,
) -> CandleResponse:
    """Intraday, from Yahoo.

    Takes no session, because it needs no account. Everything that moves money
    still goes to Groww; this is the one read it does not sell.
    """
    usable, reason = _intraday_available(interval)
    if not usable:
        raise HTTPException(
            status_code=409,
            detail=(
                f"{interval.label} candles are intraday and the stored panel holds daily "
                f"bars only: {reason}."
            ),
        )

    span_days = sessions or (interval.max_span_days or 30)
    if interval.max_span_days and span_days > interval.max_span_days:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{interval.label} candles can be fetched {interval.max_span_days} days at a "
                f"time; {span_days} were asked for."
            ),
        )
    if interval.history_days and span_days > interval.history_days:
        raise HTTPException(
            status_code=422,
            detail=f"{interval.label} history goes back {interval.history_days} days.",
        )

    from data.feeds.yahoo_candles import CandleFetchError, fetch_candles  # noqa: PLC0415

    try:
        candles = fetch_candles(symbol, interval.key, span_days, venue)
    except CandleFetchError as exc:
        # The source could not answer. 502 because this server is fine and the
        # one upstream of it is not -- and the message carries its words, so an
        # operator is told who refused rather than left with a bare failure.
        raise HTTPException(
            status_code=502,
            detail=f"{interval.label} candles come from Yahoo, which could not answer: {exc}",
        ) from exc

    rows = list(
        zip(
            candles.timestamps,
            candles.open,
            candles.high,
            candles.low,
            candles.close,
            candles.volume,
            strict=True,
        )
    )

    return CandleResponse(
        symbol=symbol.upper(),
        venue=venue.upper(),
        interval=interval.key,
        source="yahoo",
        dates=[datetime.fromtimestamp(row[0], tz=utc_now().tzinfo).isoformat() for row in rows],
        open=[row[1] for row in rows],
        high=[row[2] for row in rows],
        low=[row[3] for row in rows],
        close=[row[4] for row in rows],
        volume=[row[5] for row in rows],
    )


def build_candles_router() -> APIRouter:
    """Interval metadata, and candles at any of them."""
    router = APIRouter(tags=["analytics"])

    @router.get("/intervals", response_model=list[IntervalInfo], dependencies=[ReadAccess])
    def intervals() -> list[IntervalInfo]:
        """Which candle sizes exist, and which are usable right now.

        Reported rather than assumed by the console: a chart offering a button
        that silently returns nothing is worse than one that says why it is
        unavailable.

        No session argument any more. This depended on the signed-in account
        while intraday came from the broker, and the answer is now the same for
        everyone -- Yahoo asks for no credentials.
        """

        def described(interval: Interval) -> IntervalInfo:
            usable, reason = _intraday_available(interval)
            return IntervalInfo(
                key=interval.key,
                label=interval.label,
                minutes=interval.minutes,
                intraday=not interval.from_panel,
                max_span_days=interval.max_span_days,
                history_days=interval.history_days,
                available=interval.from_panel or usable,
                detail=(
                    "from the stored panel"
                    if interval.from_panel
                    else (f"{interval.history_days} days of history" if usable else reason)
                ),
            )

        return [described(interval) for interval in INTERVALS]

    @router.get(
        "/security/{symbol}/candles", response_model=CandleResponse, dependencies=[ReadAccess]
    )
    def candles(
        symbol: str,
        interval: str = Query("1d"),
        sessions: int = Query(0, ge=0),
        venue: str = Query("NSE"),
    ) -> CandleResponse:
        """Candles for one security at one interval."""
        chosen = BY_KEY.get(interval.lower())
        if chosen is None:
            raise HTTPException(
                status_code=422,
                detail=f"unknown interval {interval!r}; expected one of {list(BY_KEY)}",
            )

        if chosen.from_panel:
            return _from_panel(symbol, venue, sessions, chosen)
        return _from_yahoo(symbol, venue, sessions, chosen)

    return router
