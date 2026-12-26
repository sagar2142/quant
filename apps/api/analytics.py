"""Analytics endpoints — MASTER_PLAN §12.6.

Serves what `apps.cli.terminal` prints, as JSON, so the console and the
terminal read the same numbers from the same code. A second implementation of
"what is this security" would eventually disagree with the first, and the one
you were looking at would be the wrong one.

**Prices are back-adjusted here**, exactly as in the terminal and for the same
reason: the panel stores raw closes because the backtester applies corporate
actions to *positions*, and a 1:1 bonus read from raw closes is a -50% day
(§9). The panel itself is never mutated.

**The panel is loaded once and cached.** It is 3.3M rows and immutable between
ingests; re-reading it per request would make every screen slow enough to stop
being a terminal.
"""

from __future__ import annotations

import polars as pl
from fastapi import APIRouter, HTTPException, Query

from apps.api.actions_source import load_actions
from apps.api.auth import ReadAccess
from apps.api.pairs import register_pairs
from apps.api.panel_source import (
    DEFAULT_VENUE,
    LIQUIDITY_WINDOW,
    MAX_SYMBOLS,
    MIN_CROSS_SECTION,
    SEARCH_LIMIT,
    VENUES,
    _panel,
    _windowed,
    benchmark,
    benchmark_names,
    venue_or_422,
)
from apps.api.schemas import (
    CrossSectionResponse,
    NameRow,
    ScreenResponse,
    ScreenRowResponse,
)
from apps.api.sectors import SectorResponse, sector_breakdown
from apps.api.security_routes import register_quote, register_security
from apps.cli.terminal import aligned_returns
from core.config import settings
from data.store.bars import NoDataError
from data.store.panel import PanelStore
from quant.analytics.crosssection import analyse_cross_section
from quant.analytics.screener import ScreenCriteria, SortKey, screen_universe

__all__ = [
    "benchmark",
    "benchmark_names",
    "build_analytics_router",
    "sector_breakdown",
]


#: Cap on symbols per cross-section request. The correlation work is O(n^2) and
#: a browser cannot read a 200-name matrix anyway.
def _register_venues(router: APIRouter) -> None:
    @router.get("/venues", dependencies=[ReadAccess])
    def venues() -> list[dict[str, object]]:
        """Which exchanges have data, and how much.

        Reported rather than assumed, because they do not cover the same
        period: NSE runs from 2019, while BSE's UDiFF archive only begins in
        2024 — ask for an earlier BSE session and the exchange returns its
        homepage with a 200. A console that offered both as though they were
        interchangeable would show an empty chart and no reason for it.
        """
        rows: list[dict[str, object]] = []
        for name in VENUES:
            try:
                sessions = PanelStore(settings.lake, venue=name).sessions()
            except OSError:
                sessions = []
            rows.append(
                {
                    "venue": name,
                    "sessions": len(sessions),
                    "first": sessions[0].isoformat() if sessions else None,
                    "last": sessions[-1].isoformat() if sessions else None,
                }
            )
        return rows


def _register_search(router: APIRouter) -> None:
    @router.get("/symbols", dependencies=[ReadAccess])
    def symbols(
        q: str = Query("", max_length=32), venue: str = Query(DEFAULT_VENUE)
    ) -> list[dict[str, object]]:
        """Symbol search, ranked by liquidity.

        Ranked rather than alphabetical: the name you want is almost always one
        you can actually trade, and an alphabetical list buries it under
        illiquid tickers sharing a prefix.
        """
        try:
            history = _panel(venue_or_422(venue))
        except NoDataError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        recent = _windowed(history, LIQUIDITY_WINDOW)
        ranked = (
            recent.with_columns((pl.col("close") * pl.col("volume")).alias("traded"))
            .group_by("symbol")
            .agg(pl.col("traded").median().alias("adv"), pl.len().alias("bars"))
            .sort("adv", descending=True)
        )
        if q:
            ranked = ranked.filter(pl.col("symbol").str.starts_with(q.upper()))
        return [
            {"symbol": r["symbol"], "adv": float(r["adv"] or 0.0), "bars": int(r["bars"])}
            for r in ranked.head(SEARCH_LIMIT).to_dicts()
        ]


def _register_watchlist(router: APIRouter) -> None:
    @router.get("/watchlist", dependencies=[ReadAccess])
    def watchlist(
        symbols: str = Query("", max_length=1024), venue: str = Query(DEFAULT_VENUE)
    ) -> list[dict[str, object]]:
        """Last close and session change for a handful of names.

        From the panel, not from a vendor. `/quotes` fetches live delayed
        prices and is the right thing mid-session; this is the close-to-close
        move, which is what the charts on the same screen are drawing. Mixing
        the two in one row would put a live price next to a change computed
        from closes and invite the reader to subtract them.

        Unknown symbols are omitted rather than returned as zeros: a watchlist
        row reading 0.00 is indistinguishable from a stock that fell to nothing.
        """
        wanted = [s.strip().upper() for s in symbols.split(",") if s.strip()][:MAX_SYMBOLS]
        if not wanted:
            return []

        recent = _windowed(_panel(venue_or_422(venue)), 2).filter(pl.col("symbol").is_in(wanted))
        rows: list[dict[str, object]] = []
        for symbol in wanted:
            series = recent.filter(pl.col("symbol") == symbol).sort("event_time")
            if series.is_empty():
                continue
            closes = [float(c) for c in series["close"].to_list()]
            last = closes[-1]
            previous = closes[-2] if len(closes) > 1 else None
            rows.append(
                {
                    "symbol": symbol,
                    "last": last,
                    "change_pct": None if previous in (None, 0) else (last / previous - 1) * 100,
                    "volume": float(series["volume"].to_list()[-1]),
                    "as_of": series["event_time"].to_list()[-1].date().isoformat(),
                }
            )
        return rows


def _register_cross_section(router: APIRouter) -> None:
    @router.get("/crosssection", response_model=CrossSectionResponse, dependencies=[ReadAccess])
    def crosssection(
        symbols: str = Query(..., description="Comma-separated symbols"),
        sessions: int = Query(750, ge=0),
        venue: str = Query(DEFAULT_VENUE),
    ) -> CrossSectionResponse:
        wanted = [s.strip().upper() for s in symbols.split(",") if s.strip()][:MAX_SYMBOLS]
        if len(wanted) < MIN_CROSS_SECTION:
            raise HTTPException(status_code=422, detail="a cross-section needs 2+ symbols")

        history = _windowed(_panel(venue_or_422(venue)), sessions)
        actions = load_actions(history, wanted)
        kept, matrix = aligned_returns(history, wanted, actions)
        if not matrix.size:
            raise HTTPException(status_code=404, detail="none of those symbols are in the panel")

        try:
            section = analyse_cross_section(kept, matrix)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return CrossSectionResponse(
            names=[
                NameRow(
                    symbol=n.symbol,
                    total_return=n.total_return,
                    annual_volatility=n.annual_volatility,
                    sharpe=n.sharpe,
                    beta=n.beta,
                    correlation_to_market=n.correlation_to_market,
                    weight_hrp=n.weight_hrp,
                    weight_erc=n.weight_erc,
                    cluster=n.cluster,
                )
                for n in section.ranked_by("total_return")
            ],
            sessions=section.sessions,
            mean_correlation=section.mean_correlation,
            clusters=len(section.clusters),
            effective_bets=section.effective_bets,
            diversification_ratio=section.diversification_ratio,
            condition_number=section.condition_number,
            shrinkage=section.shrinkage,
            market_return=section.market_return,
            market_volatility=section.market_volatility,
            is_ill_conditioned=section.is_ill_conditioned,
            concentration_warning=section.concentration_warning,
            correlation_labels=kept,
            correlation=[[float(v) for v in row] for row in section.correlation],
        )


def _register_screen(router: APIRouter) -> None:
    @router.get("/screen", response_model=ScreenResponse, dependencies=[ReadAccess])
    def screen(  # noqa: PLR0913, PLR0917 - a screen is its criteria; grouping them hides the API
        sort: str = Query("liquidity"),
        limit: int = Query(25, ge=1, le=200),
        window: int = Query(250, ge=60),
        min_adv: float = Query(1e7, ge=0),
        stationary_only: bool = Query(default=False),
        venue: str = Query(DEFAULT_VENUE),
    ) -> ScreenResponse:
        """Which names, rather than what is this name.

        Two-stage by construction: the vectorised filter runs over every symbol
        in a fraction of a second, and only the shortlist pays for ADF, KPSS
        and Hurst.
        """
        try:
            key = SortKey(sort)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"unknown sort {sort!r}") from exc

        result = screen_universe(
            _panel(venue_or_422(venue)),
            ScreenCriteria(
                window=window,
                min_adv=min_adv,
                sort_by=key,
                limit=limit,
                stationary_only=stationary_only,
            ),
        )
        rows = []
        for row in result.rows:
            profile = row.profile
            if profile is None:
                continue
            rows.append(
                ScreenRowResponse(
                    symbol=row.symbol,
                    adv=row.adv,
                    bars=row.bars,
                    last_close=row.last_close,
                    window_return=row.window_return,
                    annual_volatility=profile.annual_volatility,
                    sharpe=profile.sharpe,
                    max_drawdown=profile.max_drawdown,
                    hurst=profile.stationarity.hurst,
                    verdict=row.verdict,
                    fadeable=row.fadeable,
                    is_implausible=profile.is_implausible,
                    fat_left_tail=profile.fat_left_tail,
                )
            )
        return ScreenResponse(
            rows=rows,
            considered=result.considered,
            passed_filters=result.passed_filters,
            profiled=result.profiled,
            suspected_actions=result.suspected_actions,
            sort_by=key.value,
        )


def build_analytics_router() -> APIRouter:
    """Every analytics endpoint, registered onto one router.

    Split into three registrars because they share nothing but the router: one
    function holding all of them grows past the complexity limit as endpoints
    are added, and the limit is there to catch exactly that.
    """
    router = APIRouter(tags=["analytics"])
    _register_venues(router)
    _register_search(router)
    register_security(router)

    @router.get("/sectors", response_model=SectorResponse, dependencies=[ReadAccess])
    def sectors(
        top: int = Query(100, ge=2, le=500),
        venue: str | None = None,
    ) -> SectorResponse:
        """What the tradable universe is made of, by industry."""
        return sector_breakdown(top, venue_or_422(venue))

    register_quote(router)
    _register_watchlist(router)
    _register_cross_section(router)
    register_pairs(router)
    _register_screen(router)
    return router
