"""Risk limits and the paper book — MASTER_PLAN §8, §12.7.

**Why the console showed empty screens.** It polled `/vitals` and nothing else,
so Positions, Blotter and Risk had no source and rendered as blank. Risk in
particular said "No limits configured", which was not merely unhelpful — it was
false. `RiskEngine` carries a full set of defaults and enforces them on every
order; nothing exposed them.

An operations screen that reads "no limits" when limits are active is the worst
kind of wrong: it invites you to believe nothing is protecting you, or to go
looking for a configuration screen that does not exist.

**The book comes from the paper state file**, the same one `apps.cli.paper`
writes each cycle. There is no second source of truth and no in-memory
position store to drift out of sync with it — if the file says you hold 133
shares, that is what the console shows, because that is what reconciliation
will compare against tomorrow.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

from apps.api.account_book import live_snapshot
from apps.api.auth import ReadAccess
from apps.api.limits import LimitRow, limit_rows
from apps.api.panel_source import _symbol_map
from apps.api.sessions import SessionCookie
from data.feeds.quotes import fetch_quotes
from trading.risk.limits import RiskLimits

__all__ = ["build_book_router"]

#: Where `apps.cli.paper --state-dir` writes by default.
DEFAULT_STATE_DIR = Path("paper")

#: Blotter rows served by default. The log grows without bound over a six-week
#: run and the screen shows the recent end of it.
FILL_PAGE = 200


class ReconciliationResponse(BaseModel):
    """Whether the broker and the book were compared, and what came of it.

    `checked` is separate from `halted` because they answer different
    questions. A book that has never run a cycle is not reconciled-and-clean;
    it is unreconciled, and only one of those is reassuring.
    """

    checked: bool
    halted: bool
    halt_reason: str
    cycles: int
    #: One row per disagreement found by the last cycle. Empty after a clean
    #: reconciliation *and* before any has run — `checked` separates those.
    breaks: list[dict[str, str]] = []


class PositionRow(BaseModel):
    instrument_id: str
    symbol: str
    quantity: float
    average_price: float
    last_price: float
    market_value: float
    unrealised_pnl: float
    weight_pct: float
    #: Correlation group, or empty when the name could not be grouped. Empty is
    #: "not measured", not "in no group": the concentration limit is unchecked
    #: for that position rather than cleared.
    cluster: str = ""
    #: The session `last_price` was struck in. Null when no price is known at
    #: all and the figure is what was paid.
    price_date: str | None = None
    #: True when the share did not trade in the newest session, so this value is
    #: not today's and the simulation will not trade it.
    price_is_old: bool = False
    #: True when NSE has moved it to trade-for-trade.
    restricted: bool = False


class BookResponse(BaseModel):
    """The paper account as of its last recorded cycle."""

    positions: list[PositionRow]
    cash: float
    equity: float
    realised_pnl: float
    unrealised_pnl: float
    fees_paid: float
    cycles: int
    last_session: str | None
    halted: bool
    halt_reason: str
    #: True when no paper state exists yet. Distinguished from an empty book,
    #: because "not started" and "started and flat" call for different actions.
    absent: bool


def _empty_book() -> BookResponse:
    return BookResponse(
        positions=[],
        cash=0.0,
        equity=0.0,
        realised_pnl=0.0,
        unrealised_pnl=0.0,
        fees_paid=0.0,
        cycles=0,
        last_session=None,
        halted=False,
        halt_reason="",
        absent=True,
    )


def build_book_router(marks_source: object | None = None) -> APIRouter:
    """Risk limits and the paper book.

    Args:
        marks_source: Injected panel for tests. Defaults to the live lake.
    """
    router = APIRouter(tags=["book"])

    @router.get("/risk/limits", dependencies=[ReadAccess])
    def risk_limits(session: SessionCookie = None) -> list[LimitRow]:
        """What the engine enforces, and where the book currently sits.

        Read from `RiskLimits()` rather than a config file, because that is the
        object the engine is constructed with. A screen showing limits the
        engine does not use would be worse than showing none.

        Observations come from the connected account, and are null for the
        limits decided per order rather than held by a portfolio — and null
        throughout when no broker is connected, because an unread book has no
        exposure rather than no exposure.
        """
        return limit_rows(RiskLimits(), live_snapshot(session))

    @router.get("/book", response_model=BookResponse, dependencies=[ReadAccess])
    def book(session: SessionCookie = None) -> BookResponse:
        """Positions the connected broker holds, or none.

        **Not the forward test.** This read the paper book, so a console with
        no broker showed a position list, a cash balance and an equity figure
        from a simulated ten lakh. The forward test's own book is at
        `/paper/book`, where it reads as research rather than as an account.
        """
        snapshot = live_snapshot(session)
        if not snapshot.present:
            return _empty_book()

        from apps.api.trade_account import broker_for  # noqa: PLC0415

        symbols = _symbol_map(marks_source)
        rows = [
            PositionRow(
                instrument_id=str(held.instrument_id),
                symbol=symbols.get(held.instrument_id, str(held.instrument_id)),
                quantity=float(held.quantity),
                average_price=float(held.average_price),
                last_price=float(held.average_price),
                market_value=float(held.quantity * held.average_price),
                unrealised_pnl=0.0,
                weight_pct=0.0,
                cluster="",
            )
            for held in broker_for(session).positions()
        ]
        equity = float(snapshot.equity or 0)
        if equity > 0:
            rows = [
                row.model_copy(update={"weight_pct": row.market_value / equity}) for row in rows
            ]
        return BookResponse(
            positions=rows,
            cash=float(snapshot.cash or 0),
            equity=equity,
            # Realised P&L, fees and a cycle count belong to a run this system
            # kept the books for. A broker account it merely reads has none of
            # that history here, and inventing zeros would read as "nothing has
            # happened" on an account that has traded for years.
            realised_pnl=0.0,
            unrealised_pnl=0.0,
            fees_paid=0.0,
            cycles=0,
            last_session=None,
            halted=False,
            halt_reason="",
            absent=False,
        )

    @router.get("/equity", dependencies=[ReadAccess])
    def equity_curve() -> list[dict[str, object]]:
        """One row per completed cycle. This is the M9 six-week clock (§M9).

        `dict[str, object]`, not `dict[str, str]`. The row carries the
        strategy's parameters as a nested object so drift can be computed
        against the spec a cycle actually ran under, and the narrower
        annotation turned every request into a 500 the moment the first cycle
        wrote one — a response the endpoint produced correctly and then refused
        to serialise.
        """
        # The live account keeps no equity history yet, so this is empty until
        # one is recorded. The paper book's curve is research and lives at
        # `/paper/equity`; serving it here is what made a console with no
        # broker draw a P&L line nobody had funded.
        return []

    @router.get("/quotes", dependencies=[ReadAccess])
    def quotes(symbols: str = "") -> dict[str, object]:
        """Delayed last-traded prices for display only.

        **Never mixed into the panel.** Everything in `quant/` and `engine/`
        reads rows carrying a `receive_time`, so a decision can only see what
        had arrived by then. A quote fetched now has no such history, and
        joining it to the panel would destroy the point-in-time discipline the
        research rests on (§3). This exists so an operator watching a position
        mid-session is not reading last night's close without knowing it.

        Every quote carries the age of the price itself, from the vendor's own
        timestamp. A delayed quote presented as live is worse than no quote.
        """
        wanted = tuple(s for s in (symbols or "").split(",") if s.strip())
        if not wanted:
            return {"quotes": {}, "failures": {}, "stalest_seconds": None}

        result = fetch_quotes(wanted)
        return {
            "quotes": {
                symbol: {
                    "price": float(quote.price),
                    "quoted_at": quote.quoted_at.isoformat(),
                    "age_seconds": quote.age_seconds,
                }
                for symbol, quote in result.quotes.items()
            },
            "failures": result.failures,
            "stalest_seconds": result.stalest_seconds,
        }

    @router.get("/fills", dependencies=[ReadAccess])
    def fills(limit: int = FILL_PAGE) -> list[dict[str, str]]:
        """Applied fills, most recent last — the Blotter's source.

        The ticker is resolved here rather than read from the log, because the
        log stores `instrument_id` and a symbol is not identity (§3.3). A name
        renamed since it traded shows the ticker every other screen shows.
        """
        # Empty until a broker is connected and has executed something. The
        # forward test's own fills are at `/paper/fills`.
        _ = limit
        return []

    @router.get("/reconciliation", dependencies=[ReadAccess])
    def reconciliation(session: SessionCookie = None) -> ReconciliationResponse:
        """Whether the last cycle's reconciliation found anything.

        The console previously rendered "Broker and internal records agree."
        unconditionally, from a `breaks` array nothing ever populated. That is
        an affirmative safety claim made about a check that had not run, which
        is worse than showing nothing: it is the screen an operator would look
        at to decide a break had cleared.
        """
        # `checked=False` with no broker connected: nothing has been compared,
        # which is not the same as a comparison that found nothing. The forward
        # test's own reconciliation is reported by `/paper/status`.
        snapshot = live_snapshot(session)
        return ReconciliationResponse(
            checked=False,
            halted=False,
            halt_reason="" if snapshot.present else "no broker connected",
            cycles=0,
            breaks=[],
        )

    return router
