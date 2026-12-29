"""One share, one answer -- MASTER_PLAN §12.6, §20.

Every other screen describes a share. None of them said what came of it: would
the algorithm hold it, and if not, which rule turned it down. The page called
"Verdict" reported a statistical test on past prices and read like advice.

**Three answers, not two.** Hold it, do not hold it, or the algorithm has no
view, because it never looked. The last is the commonest by far -- it ranks the
thirty most-traded shares and nothing else -- and calling that "do not hold"
would claim a judgement nobody made.

**And the answer is only as good as the algorithm.** So the state of the
evidence is part of the response rather than a footnote on another screen.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import polars as pl
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from apps.api.ai_check import build_ai_check_router
from apps.api.algorithm import Algorithm, current_algorithm, evening_args
from apps.api.auth import ReadAccess
from apps.api.decision_signals import SignalStanding, signal_standings
from apps.api.evidence import Evidence, evidence
from apps.api.marks import Tail, _price_tail
from apps.api.panel_source import _not_found, _panel
from apps.api.paper_books import MAIN_BOOK, book_store
from apps.api.plan import build_plan_router
from apps.cli.backtest import ENTRY
from apps.cli.paper_market import RESULTS_HORIZON, results_ahead
from apps.cli.paper_plan import score_alone
from core.config import settings
from core.instruments import InstrumentId
from data.store.bars import NoDataError
from trading.paper.state import StateCorruptError
from trading.risk.limits import RiskLimits

__all__ = ["DecisionResponse", "build_decision_router", "decide"]

Answer = Literal["hold", "leave", "no_view"]

CRORE = 1e7
LAKH = 1e5


class CheckRow(BaseModel):
    """One thing that could stop an order in this share."""

    name: str
    #: `stops` refuses the order, `watch` does not, `unknown` was not measured.
    state: Literal["ok", "watch", "stops", "unknown"]
    detail: str


class DecisionResponse(BaseModel):
    symbol: str
    instrument_id: str
    answer: Answer
    #: The rule that settled it, in words.
    reason: str
    #: The close this was decided on.
    session: date
    last_close: float
    price_date: date
    #: Share of the account the algorithm gives it. Zero unless `hold`.
    weight: float
    #: How many shares the paper book holds. Null when there is no paper book.
    paper_quantity: float | None
    #: Its past return on the algorithm's own measure, whether or not it was in
    #: the running. Null with too little history.
    past_return: float | None
    #: What the weakest chosen share scored: the bar to clear.
    needed: float | None
    #: 1 for the strongest candidate. Null when it was not ranked.
    place: int | None
    ranked: int
    places: int
    #: 1 for the most traded share on the exchange.
    trading_place: int | None
    #: How many of the most traded are considered.
    considered: int
    lookback: int
    skip: int
    checks: list[CheckRow]
    evidence: Evidence


@dataclass(frozen=True)
class _Subject:
    """The share being asked about, as the algorithm stands on it."""

    name: InstrumentId
    symbol: str
    algorithm: Algorithm
    tail: Tail

    @property
    def current(self) -> bool:
        return self.tail.dates[self.name] == self.tail.session

    @property
    def restricted(self) -> bool:
        return self.name in self.tail.restricted


def _find(symbol: str, tail: Tail) -> InstrumentId:
    """The instrument wearing this ticker now.

    A ticker can have belonged to more than one, so the one that traded last.
    """
    wearing = [name for name, worn in tail.symbols.items() if worn == symbol]
    if not wearing:
        raise HTTPException(status_code=404, detail=_not_found(_panel(), symbol))
    return max(wearing, key=lambda name: tail.dates[name])


def _answer(subject: _Subject) -> tuple[Answer, str]:
    """The rule that settles it, first match first."""
    ranking = subject.algorithm.ranking
    considered = len(subject.algorithm.market.members)
    place = ranking.place(subject.name)
    trading_place = subject.algorithm.trading_place(subject.name)

    if place is not None and subject.name in ranking.weights:
        return "hold", (
            f"It came {_ordinal(place)} of the {len(ranking.scores)} shares ranked, "
            f"and the strongest {ranking.places} are held."
        )
    if place is not None:
        return "leave", (
            f"It came {_ordinal(place)} of the {len(ranking.scores)} shares ranked. "
            f"Only the strongest {ranking.places} are held."
        )
    if subject.restricted:
        return (
            "no_view",
            "NSE has limited it to trade-for-trade, and those shares are not considered.",
        )
    if not subject.current:
        return "no_view", "It did not trade in the newest session, so there is no price to act on."
    if trading_place is None:
        return "no_view", _why_filtered(subject)
    if trading_place > considered:
        return "no_view", (
            f"Only the {considered} most-traded shares are considered. "
            f"This one is number {trading_place:,}."
        )
    return "no_view", (
        f"It has fewer than the {ranking.lookback} sessions of history needed to rank it."
    )


def _why_filtered(subject: _Subject) -> str:
    """Which of the entry conditions it misses, before size is even compared."""
    history = subject.algorithm.market.history
    recent = history["event_time"].unique().sort().tail(ENTRY.lookback_days)
    rows = history.filter(
        (pl.col("instrument_id") == subject.name) & pl.col("event_time").is_in(recent.implode())
    )
    if rows.height < ENTRY.min_sessions:
        return (
            f"It traded in the ordinary group on {rows.height} of the last {recent.len()} "
            f"sessions, and {ENTRY.min_sessions} are needed to be considered."
        )
    if float(subject.tail.marks[subject.name]) < ENTRY.min_price:
        return f"Shares under ₹{ENTRY.min_price:.0f} are not considered."
    return "Too little of it changes hands in a day for it to be considered."


def _ordinal(number: int) -> str:
    if number % 100 in {11, 12, 13}:
        return f"{number}th"
    return f"{number}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(number % 10, 'th') }"


def _checks(subject: _Subject) -> list[CheckRow]:
    priced = subject.tail.dates[subject.name]
    price = CheckRow(name="Price", state="ok", detail="It has a price for the newest session.")
    if not subject.current:
        price = CheckRow(
            name="Price",
            state="stops",
            detail=f"The last one is from {priced:%d %b %Y}. No order is placed at an old price.",
        )
    group = CheckRow(name="Trading group", state="ok", detail="Ordinary.")
    if subject.restricted:
        group = CheckRow(
            name="Trading group",
            state="stops",
            detail=(
                "Trade-for-trade: every purchase must be delivered, and it cannot be sold "
                "the same day. The algorithm sells these if it holds one and never buys them."
            ),
        )
    return [price, group, _results_check(subject.name), _trading_check(subject)]


def _results_check(name: InstrumentId) -> CheckRow:
    title = "Results"
    due = results_ahead(settings.lake)
    if not due:
        return CheckRow(
            name=title, state="unknown", detail="The results calendar is missing or out of date."
        )
    days = due.get(name)
    if days is None:
        return CheckRow(
            name=title, state="ok", detail=f"None announced for the next {RESULTS_HORIZON} days."
        )
    blackout = RiskLimits().event_blackout_days
    when = "today" if days == 0 else f"in {days} day{'' if days == 1 else 's'}"
    if days <= blackout:
        return CheckRow(
            name=title,
            state="stops",
            detail=f"Due {when}. Nothing is bought within {blackout} days of results.",
        )
    return CheckRow(name=title, state="ok", detail=f"Due {when}.")


def _trading_check(subject: _Subject) -> CheckRow:
    title = "Daily trading"
    traded = subject.algorithm.market.adv.get(subject.name)
    if not traded:
        return CheckRow(name=title, state="unknown", detail="No recent trading to measure.")
    limit = RiskLimits().max_adv_participation
    largest = traded * limit
    return CheckRow(
        name=title,
        state="ok",
        detail=(
            f"About {_rupees(float(traded))} a day. The largest order allowed is "
            f"{float(limit):.0%} of that, {_rupees(float(largest))}."
        ),
    )


def _rupees(value: float) -> str:
    """In the units an Indian desk speaks."""
    if value >= CRORE:
        return f"₹{value / CRORE:,.1f} crore"
    return f"₹{value / LAKH:,.1f} lakh"


def _paper_quantity(state_dir: Path, name: InstrumentId) -> float | None:
    store = book_store(state_dir, MAIN_BOOK)
    if not store.exists():
        return None
    try:
        return float(store.restore().portfolio.position(name).quantity)
    except StateCorruptError:
        return None


def decide(symbol: str, state_dir: Path) -> DecisionResponse:
    """What the algorithm makes of one share, and why."""
    tail = _price_tail(None)
    wanted = symbol.strip().upper()
    name = _find(wanted, tail)
    algorithm = current_algorithm()
    subject = _Subject(name, wanted, algorithm, tail)
    ranking = algorithm.ranking
    answer, reason = _answer(subject)
    past_return = ranking.scores.get(name)
    if past_return is None:
        past_return = score_alone(algorithm.market, evening_args(), name)
    return DecisionResponse(
        symbol=wanted,
        instrument_id=str(name),
        answer=answer,
        reason=reason,
        session=ranking.session,
        last_close=float(tail.marks[name]),
        price_date=tail.dates[name],
        weight=float(ranking.weights.get(name, 0)),
        paper_quantity=_paper_quantity(state_dir, name),
        past_return=past_return,
        needed=ranking.last_chosen_score,
        place=ranking.place(name),
        ranked=len(ranking.scores),
        places=ranking.places,
        trading_place=algorithm.trading_place(name),
        considered=len(algorithm.market.members),
        lookback=ranking.lookback,
        skip=ranking.skip,
        checks=_checks(subject),
        evidence=evidence(),
    )


def build_decision_router(state_dir: Path) -> APIRouter:
    """The algorithm's answers: about one share, and the orders they add up to."""
    router = APIRouter(tags=["research"])
    router.include_router(build_plan_router(state_dir))
    router.include_router(build_ai_check_router(state_dir))

    @router.get("/decision/{symbol}", response_model=DecisionResponse, dependencies=[ReadAccess])
    def decision(symbol: str) -> DecisionResponse:
        """Whether the algorithm would hold this share, and which rule decided."""
        try:
            return decide(symbol, state_dir)
        except NoDataError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @router.get(
        "/decision/{symbol}/signals",
        response_model=list[SignalStanding],
        dependencies=[ReadAccess],
    )
    def signals(symbol: str) -> list[SignalStanding]:
        """Where it stands on the signals still being tested.

        Apart from the answer above because it takes longer, and because none of
        these takes part in that answer.
        """
        return signal_standings(_find(symbol.strip().upper(), _price_tail(None)))

    return router
