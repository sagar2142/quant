"""The forward test, reported as research — MASTER_PLAN §M9, §35.

**A simulation is not an account.** These endpoints serve the paper book: the
positions it holds, the equity curve it has traced, the fills it recorded and
how far the M9 clock has run. They live apart from the account routes because
the console used to serve them *as* the account, and a screen with no broker
connected still showed a P&L in rupees, a drawdown and a risk utilisation —
all of it derived from a simulated ten lakh nobody had funded.

**It is still the most important measurement here.** The forward test is the
only thing that checks a strategy against sessions nobody chose, through the
code path that will place real orders, and `apps.cli.drift` compares its curve
against the backtest that predicted it. Six weeks of it is the gate M9 puts
between a strategy and real money.

So it is kept, and it is labelled. What changed is where it appears: under
`/paper`, beside the research it belongs to, rather than on the bar that
reports what you own.
"""

from __future__ import annotations

from decimal import Decimal

from fastapi import APIRouter

from apps.api.auth import ReadAccess
from apps.api.book import DEFAULT_STATE_DIR, BookResponse, PositionRow, _empty_book
from apps.api.panel_source import _clusters_for, _price_tail, _symbol_map
from apps.api.paper_books import MAIN_BOOK, book_store
from apps.api.paper_status import PaperStatus, paper_status_of
from core.instruments import InstrumentId
from trading.paper.state import StateCorruptError

__all__ = ["build_paper_router"]


def build_paper_router(marks_source: object | None = None) -> APIRouter:
    """The forward test's own screens.

    Args:
        marks_source: Injected panel for tests. Defaults to the live lake.
    """
    router = APIRouter(tags=["paper"])

    @router.get("/paper/book", response_model=BookResponse, dependencies=[ReadAccess])
    def paper_book(book: str = MAIN_BOOK) -> BookResponse:
        """One paper book, marked to the latest panel close."""
        store = book_store(DEFAULT_STATE_DIR, book)
        if not store.exists():
            return _empty_book()

        try:
            state = store.restore()
        except StateCorruptError:
            # A corrupt file is reported as absent rather than crashing the
            # console. The CLI is where that gets diagnosed; a monitoring
            # surface that 500s on bad state tells you less than one that says
            # "nothing here".
            return _empty_book()

        tail = _price_tail(marks_source)
        held = tuple(i for i, p in state.portfolio.positions.items() if not p.is_flat)
        clusters = _clusters_for(marks_source, held)
        rows: list[PositionRow] = []
        position_value = Decimal(0)

        for instrument_id, position in sorted(state.portfolio.positions.items()):
            if position.is_flat:
                continue
            last = tail.marks.get(instrument_id, position.average_price)
            priced = tail.dates.get(instrument_id)
            value = position.market_value(last)
            position_value += value
            rows.append(
                PositionRow(
                    instrument_id=str(instrument_id),
                    symbol=tail.symbols.get(instrument_id, str(instrument_id)),
                    quantity=float(position.quantity),
                    average_price=float(position.average_price),
                    last_price=float(last),
                    market_value=float(value),
                    unrealised_pnl=float(position.unrealised_pnl(last)),
                    weight_pct=0.0,
                    cluster=clusters.get(instrument_id, ""),
                    price_date=priced.isoformat() if priced else None,
                    price_is_old=priced is None or priced != tail.session,
                    restricted=instrument_id in tail.restricted,
                )
            )

        equity = state.portfolio.cash + position_value
        if equity > 0:
            rows = [
                row.model_copy(update={"weight_pct": row.market_value / float(equity)})
                for row in rows
            ]

        return BookResponse(
            positions=rows,
            cash=float(state.portfolio.cash),
            equity=float(equity),
            realised_pnl=float(state.portfolio.realised_pnl),
            unrealised_pnl=sum(r.unrealised_pnl for r in rows),
            fees_paid=float(state.portfolio.fees_paid),
            cycles=state.cycles,
            last_session=state.last_session.isoformat() if state.last_session else None,
            halted=state.halted,
            halt_reason=state.halt_reason,
            absent=False,
        )

    _register_logs(router, marks_source)

    return router


def _register_logs(router: APIRouter, marks_source: object | None) -> None:
    """The append-only paper logs, plus the reconciliation verdict.

    Split out of `build_book_router` to keep it under the complexity lint,
    the same way `analytics` registers its groups.
    """

    @router.get("/paper/equity", dependencies=[ReadAccess])
    def paper_equity(book: str = MAIN_BOOK) -> list[dict[str, object]]:
        """The forward test's equity curve, cycle by cycle.

        Research, and labelled as such by where it lives. It is the series
        `apps.cli.drift` compares against the backtest, and the M9 gate counts
        its cycles.
        """
        return book_store(DEFAULT_STATE_DIR, book).equity_history()

    @router.get("/paper/status", response_model=PaperStatus, dependencies=[ReadAccess])
    def paper_status(book: str = MAIN_BOOK) -> PaperStatus:
        """Whether the paper cycle is running, and how far the M9 clock has run.

        The console could say which plane was *armed* — environment, live flag,
        the four gates — but nothing said whether the scheduled cycle was
        actually running. Those are different questions with the same answer
        shape, and the one that goes wrong silently is this one: a workflow that
        stopped firing looks exactly like a quiet market until someone counts
        the sessions.
        """
        return paper_status_of(book_store(DEFAULT_STATE_DIR, book))

    @router.get("/paper/fills", dependencies=[ReadAccess])
    def paper_fills(limit: int = 200, book: str = MAIN_BOOK) -> list[dict[str, object]]:
        """Fills the forward test simulated, most recent last."""
        symbols = _symbol_map(marks_source)
        rows = book_store(DEFAULT_STATE_DIR, book).fill_history(limit=max(0, limit))
        return [
            {**row, "symbol": symbols.get(InstrumentId(row["instrument_id"]), row["instrument_id"])}
            for row in rows
        ]
