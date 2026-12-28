"""One security, read three ways — MASTER_PLAN §M2, §6.

The detail screen, the plain series behind a sparkline, and the OHLC a chart
draws. They sit together because they answer the same question at three levels
of detail, and apart from the rest of the analytics because everything else
there is cross-sectional: those screens rank a universe, these describe a name.

**A symbol that is absent is told apart from one that is quiet.** A name with no
rows gets a 404 that says which venue was searched and what nearly matched --
"not found on NSE" and "no history since 2019" are different problems with
different fixes, and a bare empty series conflates them.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from apps.api.actions_source import load_actions
from apps.api.auth import ReadAccess
from apps.api.panel_source import (
    DEFAULT_VENUE,
    _not_found,
    _panel,
    _windowed,
    latest_quote,
    venue_or_422,
)
from apps.api.schemas import HorizonReturn, SecurityResponse
from apps.cli.terminal import series_for
from data.store.bars import NoDataError
from quant.analytics.security import profile_security

__all__ = ["register_quote", "register_security"]


def register_security(router: APIRouter) -> None:
    @router.get("/security/{symbol}", response_model=SecurityResponse, dependencies=[ReadAccess])
    def security(
        symbol: str, sessions: int = Query(0, ge=0), venue: str = Query(DEFAULT_VENUE)
    ) -> SecurityResponse:
        try:
            history = _windowed(_panel(venue_or_422(venue)), sessions)
        except NoDataError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        name = symbol.upper()
        actions = load_actions(history, [name])
        rows = series_for(history, name, actions)
        if rows.is_empty():
            raise HTTPException(status_code=404, detail=_not_found(history, name))

        try:
            p = profile_security(name, rows["close"].to_list(), rows["volume"].to_list())
        except ValueError as exc:
            # Too little history is a 422, not a 500: the request was
            # well-formed and the answer is "not enough data", which the
            # console should show rather than swallow.
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return SecurityResponse(
            symbol=p.symbol,
            observations=p.observations,
            last_close=p.last_close,
            horizons=[HorizonReturn(label=k, value=v) for k, v in p.horizon_returns.items()],
            cagr=p.cagr,
            high_52w=p.high_52w,
            low_52w=p.low_52w,
            off_high=p.off_high,
            annual_volatility=p.annual_volatility,
            max_drawdown=p.max_drawdown,
            current_drawdown=p.current_drawdown,
            adv_value=p.adv_value,
            sharpe=p.sharpe,
            sortino=p.sortino,
            calmar=p.calmar,
            hit_rate=p.hit_rate,
            skewness=p.skewness,
            kurtosis=p.kurtosis,
            var_5=p.var_5,
            cvar_5=p.cvar_5,
            tail_ratio=p.tail_ratio,
            verdict=p.stationarity.verdict.value,
            adf_pvalue=p.stationarity.adf_pvalue,
            kpss_pvalue=p.stationarity.kpss_pvalue,
            hurst=p.stationarity.hurst,
            tradable_as_mean_reversion=p.stationarity.tradable_as_mean_reversion,
            autocorrelation={str(k): v for k, v in p.autocorrelation.items()},
            realised_vol=p.realised_vol.annualised,
            ewma_vol=p.ewma_vol.annualised,
            vol_regime=p.vol_regime,
            is_implausible=p.is_implausible,
            fat_left_tail=p.fat_left_tail,
            adjusted=name in actions,
        )

    @router.get("/security/{symbol}/series", dependencies=[ReadAccess])
    def series(
        symbol: str, sessions: int = Query(0, ge=0), venue: str = Query(DEFAULT_VENUE)
    ) -> dict[str, list[object]]:
        """Back-adjusted close series, for charting."""
        history = _windowed(_panel(venue_or_422(venue)), sessions)
        name = symbol.upper()
        rows = series_for(history, name, load_actions(history, [name]))
        if rows.is_empty():
            raise HTTPException(status_code=404, detail=_not_found(history, name))
        return {
            "dates": [d.date().isoformat() for d in rows["event_time"].to_list()],
            "closes": [float(c) for c in rows["close"].to_list()],
        }

    @router.get("/security/{symbol}/ohlc", dependencies=[ReadAccess])
    def ohlc(
        symbol: str, sessions: int = Query(0, ge=0), venue: str = Query(DEFAULT_VENUE)
    ) -> dict[str, object]:
        """Back-adjusted OHLC and volume — what a candle chart needs.

        `series_for` has always returned all five columns; the close-only
        endpoint above simply discarded four of them, which is why the console
        could draw a sparkline and not a chart.

        Back-adjusted for the same reason every other analytics screen is: a
        1:1 bonus read from raw prices is a -50% candle that never happened
        (§9). The panel itself still stores raw prices, because the backtester
        applies actions to positions instead.
        """
        history = _windowed(_panel(venue_or_422(venue)), sessions)
        name = symbol.upper()
        rows = series_for(history, name, load_actions(history, [name]))
        if rows.is_empty():
            raise HTTPException(status_code=404, detail=_not_found(history, name))
        return {
            "symbol": name,
            "dates": [d.date().isoformat() for d in rows["event_time"].to_list()],
            "open": [float(v) for v in rows["open"].to_list()],
            "high": [float(v) for v in rows["high"].to_list()],
            "low": [float(v) for v in rows["low"].to_list()],
            "close": [float(v) for v in rows["close"].to_list()],
            "volume": [float(v) for v in rows["volume"].to_list()],
        }


def register_quote(router: APIRouter) -> None:
    @router.get("/quote/{symbol}", dependencies=[ReadAccess])
    def quote(symbol: str, venue: str = Query(DEFAULT_VENUE)) -> dict[str, object]:
        """Identity, last close and ADV for one ticker.

        What a ticket needs before it can price anything: an order priced off a
        blank field is not an order, and a market order still needs a reference
        for the fat-finger band to be measured against.
        """
        found = latest_quote(symbol, venue_or_422(venue))
        if found is None:
            raise HTTPException(status_code=404, detail=f"{symbol.upper()} is not in the panel")
        return found
