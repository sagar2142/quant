"""Every paper book, side by side, and what each would owe -- MASTER_PLAN §35.

There is more than one simulated book: the forward test, and the same strategy
decided once a month in a folder beneath it. The console read the first and had
no way to be asked for another, so the comparison the second exists for could
only be made in a terminal.

**A book is chosen by name from the ones that exist, never by path.** The name
arrives from a browser, and joining it to a folder would let `..` choose the
file.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from apps.api.auth import ReadAccess
from apps.api.marks import _symbol_map
from apps.cli.paper_compare import MIN_SHARED, compare, find_books
from apps.cli.paper_earnings import newest_against
from apps.cli.tax import paper_trades, turning_long_term
from core.calendars import IST
from core.clock import utc_now
from engine.tax_lots import TaxRates, match_lots, summarise_years
from trading.paper.state import PaperStateStore, StateCorruptError
from trading.risk.limits import DrawdownLadder

__all__ = ["MAIN_BOOK", "BooksResponse", "TaxResponse", "book_store", "build_paper_books_router"]

#: The forward test itself, which lives in the folder the others sit beneath.
MAIN_BOOK = "main"


class SharedSpan(BaseModel):
    """A book over the sessions every book traded."""

    growth: float
    worst_fall: float
    fees: float


class ListSpan(BaseModel):
    """A book beside the average of the shares it chose from."""

    since: date
    account: float
    average: float


class BookSummary(BaseModel):
    book: str
    strategy: str
    equity: float | None
    #: Change over the last recorded cycle. None until there are two.
    last_change: float | None
    last_change_pct: float | None
    #: Since this book's own first cycle.
    growth: float | None
    fees_paid: float | None
    cycles: int
    first_session: str | None
    last_session: str | None
    halted: bool
    halt_reason: str
    #: How far under its best it closed, as a fraction. None before it has traded.
    below_best: float | None = None
    #: Far enough under that the risk checks refuse every order it makes.
    refused: bool = False
    #: None when the books share no session, so there is nothing to compare.
    shared: SharedSpan | None
    #: Only for the book that is judged this way, and only on its newest session.
    against_list: ListSpan | None = None


class BooksResponse(BaseModel):
    books: list[BookSummary]
    shared_sessions: int
    shared_from: date | None
    shared_to: date | None
    #: Fewer shared sessions than this and a difference is one good day.
    sessions_to_conclude: int


class TaxYearRow(BaseModel):
    year: str
    short_term: float
    long_term: float
    estimated_tax: float
    #: Sales with no purchase on record, left out of the figures.
    unmatched: int


class SoonLongTerm(BaseModel):
    symbol: str
    quantity: float
    days_left: int


class TaxResponse(BaseModel):
    years: list[TaxYearRow]
    lots_held: int
    turning_long_term: list[SoonLongTerm]
    short_term_rate: float
    long_term_rate: float
    long_term_exempt: float


def _key(store: PaperStateStore, root: Path) -> str:
    return MAIN_BOOK if store.root == root else store.root.name


def book_store(root: Path, book: str) -> PaperStateStore:
    """The named book. The forward test is answered for before it has begun."""
    if book == MAIN_BOOK:
        return PaperStateStore(root)
    for store in find_books(root):
        if _key(store, root) == book:
            return store
    raise HTTPException(status_code=404, detail=f"there is no paper book called {book!r}")


def _halt(store: PaperStateStore) -> tuple[bool, str, Decimal]:
    """Whether it is halted, why, and the most it has ever been worth."""
    try:
        state = store.restore()
    except StateCorruptError as exc:
        return True, str(exc), Decimal(0)
    return state.halted, state.halt_reason, state.peak_equity


def _against(store: PaperStateStore, newest: str | None) -> ListSpan | None:
    found = newest_against(store)
    if found is None or found.session.isoformat() != newest:
        return None
    return ListSpan(since=found.since, account=found.account, average=found.average)


def _summary(store: PaperStateStore, book: str, shared: SharedSpan | None) -> BookSummary:
    rows = store.equity_history()
    equity = [Decimal(str(row["equity"])) for row in rows]
    change = equity[-1] - equity[-2] if len(equity) > 1 else None
    halted, reason, best = _halt(store)
    below = equity[-1] / best - 1 if equity and best > 0 else None
    last = str(rows[-1]["session"])[:10] if rows else None
    return BookSummary(
        book=book,
        strategy=str(rows[-1].get("strategy") or "") if rows else "",
        equity=float(equity[-1]) if equity else None,
        last_change=None if change is None else float(change),
        last_change_pct=None if change is None or not equity[-2] else float(change / equity[-2]),
        growth=float(equity[-1] / equity[0] - 1) if len(equity) > 1 and equity[0] else None,
        fees_paid=float(Decimal(str(rows[-1]["fees_paid"]))) if rows else None,
        cycles=len(rows),
        first_session=str(rows[0]["session"])[:10] if rows else None,
        last_session=last,
        halted=halted,
        halt_reason=reason,
        below_best=None if below is None else float(below),
        refused=below is not None and DrawdownLadder().halts_at(below),
        shared=shared,
        against_list=_against(store, last),
    )


def books_under(root: Path) -> BooksResponse:
    """Every book that has traded, and how they compare over shared sessions."""
    stores = find_books(root)
    days, lines = compare(stores)
    spans = [
        SharedSpan(growth=float(x.growth), worst_fall=float(x.worst_fall), fees=float(x.fees))
        for x in lines
    ]
    # One session in common is a starting point, not a span.
    comparable = len(days) > 1 and len(stores) > 1
    return BooksResponse(
        books=[
            _summary(store, _key(store, root), spans[index] if comparable else None)
            for index, store in enumerate(stores)
        ],
        shared_sessions=len(days),
        shared_from=days[0] if days else None,
        shared_to=days[-1] if days else None,
        sessions_to_conclude=MIN_SHARED,
    )


def tax_for(store: PaperStateStore, today: date, symbols: dict[str, str]) -> TaxResponse:
    """What this book's sales would owe, by Indian financial year."""
    sales, lots = match_lots(paper_trades(store.root))
    rates = TaxRates()
    return TaxResponse(
        years=[
            TaxYearRow(
                year=year.label,
                short_term=float(year.short_term),
                long_term=float(year.long_term),
                estimated_tax=float(year.tax(rates)),
                unmatched=year.unmatched,
            )
            for year in summarise_years(sales)
        ],
        lots_held=len(lots),
        turning_long_term=[
            SoonLongTerm(
                symbol=symbols.get(str(lot.instrument_id), str(lot.instrument_id)),
                quantity=float(lot.quantity),
                days_left=days,
            )
            for lot, days in turning_long_term(lots, today)
        ],
        short_term_rate=float(rates.short_term),
        long_term_rate=float(rates.long_term),
        long_term_exempt=float(rates.long_term_exempt),
    )


def build_paper_books_router(state_dir: Path, marks_source: object | None = None) -> APIRouter:
    router = APIRouter(tags=["paper"])

    @router.get("/paper/books", response_model=BooksResponse, dependencies=[ReadAccess])
    def books() -> BooksResponse:
        """Every simulated book, and how they compare."""
        return books_under(state_dir)

    @router.get("/paper/tax", response_model=TaxResponse, dependencies=[ReadAccess])
    def tax(book: str = MAIN_BOOK) -> TaxResponse:
        """An estimate to plan with. See `engine.tax_lots` for what it leaves out."""
        names = {str(key): name for key, name in _symbol_map(marks_source).items()}
        return tax_for(book_store(state_dir, book), utc_now().astimezone(IST).date(), names)

    return router
