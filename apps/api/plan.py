"""The orders the algorithm would place next -- MASTER_PLAN §20.

The evening run decides after the close and, in the simulation, trades at that
close. A person following it places the same orders the next morning, and until
now had nowhere to read them.

**These are the evening run's own orders.** They come from running its cycle on
a copy of an account, risk checks included, and throwing the copy away. Nothing
here is saved, and nothing here can reach a broker.

Two accounts to start from. The paper book, which has usually traded already
and shows what it did. Or a sum of money and no shares, which is the question
somebody starting today has.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from apps.api.algorithm import Algorithm, current_algorithm, evening_args
from apps.api.auth import ReadAccess
from apps.api.evidence import Evidence, evidence
from apps.api.marks import _symbol_map
from apps.api.paper_books import MAIN_BOOK, book_store
from apps.cli.paper_market import results_ahead
from apps.cli.paper_plan import preview
from core.config import settings
from core.instruments import InstrumentId
from core.orders import Side
from data.store.bars import NoDataError
from engine.accounting import Portfolio
from trading.paper.session import CycleReport
from trading.paper.state import PaperState, StateCorruptError

__all__ = ["PlanResponse", "build_plan_router", "plan_from_cash", "plan_from_paper"]

#: Below this almost every share is too dear to buy one of at a tenth each.
SMALLEST_ACCOUNT = 10_000
LARGEST_ACCOUNT = 100_000_000

#: The order's place in the evening: placed already, still to place, or refused.
Status = Literal["done", "ready", "blocked"]


class PlannedOrder(BaseModel):
    instrument_id: str
    symbol: str
    side: str
    quantity: float
    #: What it was sized at: the close it was decided on, plus slippage once
    #: simulated. The next morning's price will differ.
    #: The close it was decided on.
    close: float
    #: What the simulation pays: the close, and a little worse for slippage.
    price: float
    value: float
    costs: float
    status: Status
    #: Why the risk checks refused it. Empty unless blocked.
    reasons: list[str] = []


class Target(BaseModel):
    """One share the algorithm wants held."""

    instrument_id: str
    symbol: str
    place: int
    past_return: float
    weight: float
    #: Shares this account would hold after the orders. Zero when it cannot
    #: afford one, or when the order was refused.
    quantity: float
    results_in_days: int | None


class PlanResponse(BaseModel):
    #: The close these were decided on.
    session: date
    start: Literal["paper", "cash"]
    capital: float
    orders: list[PlannedOrder]
    targets: list[Target]
    cash_after: float
    costs: float
    #: How the choice was made, for the sentence above the table.
    considered: int
    places: int
    lookback: int
    skip: int
    evidence: Evidence


def _planned(report: CycleReport, names: dict[InstrumentId, str]) -> list[PlannedOrder]:
    orders = [
        PlannedOrder(
            instrument_id=str(fill.instrument_id),
            symbol=names.get(fill.instrument_id, str(fill.instrument_id)),
            side=fill.side.value,
            quantity=float(fill.quantity),
            close=float(_close_of(fill.instrument_id)),
            price=float(fill.price),
            value=float(fill.quantity * fill.price),
            costs=float(fill.costs.total),
            status="ready",
        )
        for fill in report.filled
    ]
    for refused in report.blocked:
        checks = refused.verdict.breaches
        price = _close_of(refused.instrument_id)
        orders.append(
            PlannedOrder(
                instrument_id=str(refused.instrument_id),
                symbol=names.get(refused.instrument_id, str(refused.instrument_id)),
                side=(Side.BUY if refused.quantity > 0 else Side.SELL).value,
                quantity=float(abs(refused.quantity)),
                close=float(price),
                price=float(price),
                value=float(abs(refused.quantity) * price),
                costs=0.0,
                status="blocked",
                reasons=[check.message or check.name for check in checks],
            )
        )
    return orders


def _close_of(name: InstrumentId) -> Decimal:
    return current_algorithm().market.prices.marks[name]


def _targets(
    algorithm: Algorithm, state: PaperState, names: dict[InstrumentId, str]
) -> list[Target]:
    due = results_ahead(settings.lake)
    return [
        Target(
            instrument_id=str(name),
            symbol=names.get(name, str(name)),
            place=place,
            past_return=score,
            weight=float(algorithm.ranking.weights[name]),
            quantity=float(state.portfolio.position(name).quantity),
            results_in_days=due.get(name),
        )
        for place, (name, score) in enumerate(algorithm.ranking.scores.items(), start=1)
        if name in algorithm.ranking.weights
    ]


def _respond(
    algorithm: Algorithm,
    state: PaperState,
    orders: list[PlannedOrder],
    start: Literal["paper", "cash"],
    capital: Decimal,
) -> PlanResponse:
    ranking = algorithm.ranking
    return PlanResponse(
        session=ranking.session,
        start=start,
        capital=float(capital),
        # Sells first: that is the order they have to be placed in.
        orders=sorted(orders, key=lambda order: (order.side != Side.SELL.value, -order.value)),
        targets=_targets(algorithm, state, _symbol_map(None)),
        cash_after=float(state.portfolio.cash),
        costs=sum(order.costs for order in orders),
        considered=len(ranking.scores),
        places=ranking.places,
        lookback=ranking.lookback,
        skip=ranking.skip,
        evidence=evidence(),
    )


#: The close, and which results are due: a date announced after the close can
#: stop an order that the close alone would allow.
_Inputs = tuple[date, tuple[tuple[InstrumentId, int], ...]]


def _inputs(algorithm: Algorithm) -> _Inputs:
    return algorithm.ranking.session, tuple(sorted(results_ahead(settings.lake).items()))


@lru_cache(maxsize=16)
def _cash_run(inputs: _Inputs, capital: Decimal) -> tuple[PaperState, CycleReport]:
    """One preview per amount, for as long as nothing it reads has changed."""
    del inputs  # cache identity only
    state = PaperState("preview", Portfolio(cash=capital), peak_equity=capital)
    return preview(state, current_algorithm().market, evening_args())


@lru_cache(maxsize=1)
def _paper_run(inputs: _Inputs, saved: str, state_dir: Path) -> tuple[PaperState, CycleReport]:
    """The same for the paper book, which each cycle rewrites."""
    del inputs, saved  # cache identity only
    before = book_store(state_dir, MAIN_BOOK).restore()
    return preview(before, current_algorithm().market, evening_args())


#: Whoever asks first works it out; the others wait for that one. A console
#: opening asks more than once, and twice the work took twice as long.
_running = Lock()


def plan_from_cash(capital: Decimal) -> PlanResponse:
    """What to buy with this much money and nothing held."""
    algorithm = current_algorithm()
    with _running:
        state, report = _cash_run(_inputs(algorithm), capital)
    return _respond(algorithm, state, _planned(report, _symbol_map(None)), "cash", capital)


def plan_from_paper(state_dir: Path) -> PlanResponse:
    """What the paper book did on the newest close, or is about to do."""
    store = book_store(state_dir, MAIN_BOOK)
    if not store.exists():
        raise HTTPException(status_code=404, detail="the paper book has not started")
    try:
        before = store.restore()
    except StateCorruptError as exc:
        raise HTTPException(
            status_code=409, detail=f"the paper book cannot be read: {exc}"
        ) from exc

    algorithm = current_algorithm()
    names = _symbol_map(None)
    marks = algorithm.market.prices.marks
    with _running:
        after, report = _paper_run(
            _inputs(algorithm), store.state_path.read_text(encoding="utf-8"), state_dir
        )
    orders = _planned(report, names)
    session = algorithm.ranking.session.isoformat()
    for row in store.fill_history():
        if row.get("session") != session:
            continue
        name = InstrumentId(row["instrument_id"])
        quantity, price = float(row["quantity"]), float(row["price"])
        orders.append(
            PlannedOrder(
                instrument_id=str(name),
                symbol=names.get(name, str(name)),
                side=row["side"],
                quantity=quantity,
                close=float(marks.get(name, price)),
                price=price,
                value=quantity * price,
                costs=float(row["costs"]),
                status="done",
            )
        )
    return _respond(algorithm, after, orders, "paper", before.portfolio.equity(marks))


def build_plan_router(state_dir: Path) -> APIRouter:
    router = APIRouter(tags=["paper"])

    @router.get("/paper/plan", response_model=PlanResponse, dependencies=[ReadAccess])
    def plan(
        start: Literal["paper", "cash"] = "paper",
        capital: int = Query(1_000_000, ge=SMALLEST_ACCOUNT, le=LARGEST_ACCOUNT),
    ) -> PlanResponse:
        """The next session's orders, from the paper book or from cash.

        A preview. It saves nothing and sends nothing.
        """
        try:
            return (
                plan_from_cash(Decimal(capital)) if start == "cash" else plan_from_paper(state_dir)
            )
        except NoDataError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return router
