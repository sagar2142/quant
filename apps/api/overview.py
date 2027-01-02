"""Is everything all right, and what is waiting for me -- MASTER_PLAN §12.7.

The console had a screen for every subsystem and none for the question asked
first. Answering it meant reading the feed lights, the evening log, the gates
and a terminal, and knowing which of them mattered.

**Kinds of notice are not mixed.** `urgent` and `fix` are things that have gone
wrong. `look` is the market doing something the owner would want to be told of,
with everything working. `decide` is a choice only the operator can make, and
one of those can wait a month without anything being broken. A list that treated
them alike would never be empty, and would stop being read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from apps.api.ai_check import last_check
from apps.api.algorithm import evening_args
from apps.api.auth import ReadAccess
from apps.api.evening import FeedState, feed_states
from apps.api.falls import Fall, newest_falls
from apps.api.paper_books import MAIN_BOOK, BookSummary, books_under
from apps.api.recent import Recent
from apps.api.sessions import SessionCookie
from apps.api.signoffs import ReadinessResponse, readiness
from apps.api.trade_gates import credential_gate
from apps.cli.ai_notes import AI_BOOK
from apps.cli.heartbeat import overdue
from apps.cli.ingest_holidays import expected_sessions
from apps.cli.paper_earnings import EARNINGS_BOOK
from core.clock import utc_now
from core.config import settings
from ops.attestations import AttestationStore
from ops.db import database_answers
from trading.paper.state import PaperStateStore
from trading.risk.engine import RiskEngine
from trading.risk.limits import DrawdownLadder

__all__ = ["Facts", "Notice", "build_overview_router", "notices"]

#: Asked by every open window; a closed port still costs over half a second.
_database: Recent[bool] = Recent(15.0, database_answers)

#: How the console names the accounts. Any other goes by its folder.
ACCOUNTS = {MAIN_BOOK: "main", AI_BOOK: "AI-checked", EARNINGS_BOOK: "earnings"}


class Notice(BaseModel):
    level: Literal["urgent", "fix", "look", "decide"]
    title: str
    detail: str
    #: Where in the console to go, as a route without its leading hash.
    link: str


class Service(BaseModel):
    name: str
    up: bool
    detail: str


class OverviewResponse(BaseModel):
    as_of: datetime
    notices: list[Notice]
    services: list[Service]


@dataclass(frozen=True)
class Facts:
    """What the notices are decided from, gathered in one place."""

    killed: bool = False
    #: From the heartbeat: what should have happened by now and has not.
    late: list[str] = field(default_factory=list)
    feeds: list[FeedState] = field(default_factory=list)
    books: list[BookSummary] = field(default_factory=list)
    #: Held shares that fell hard in the newest session.
    falls: list[Fall] = field(default_factory=list)
    database: bool = True
    #: Why the newest AI check gave no opinion. Empty when it did, or is off.
    ai_problem: str = ""
    live_armed: bool = False
    readiness: ReadinessResponse = field(
        default_factory=lambda: ReadinessResponse(progress=[], signoffs=[])
    )


def _broken(facts: Facts) -> list[Notice]:
    found = []
    if facts.killed:
        found.append(
            Notice(
                level="urgent",
                title="Trading is stopped",
                detail="The kill switch is on. No order leaves until it is released.",
                link="system/limits",
            )
        )
    if facts.late:
        found.append(
            Notice(
                level="fix",
                title="The evening run is overdue",
                detail=". ".join(line[:1].upper() + line[1:] for line in facts.late) + ".",
                link="system/evening",
            )
        )
    # Prices are the evening run's own notice above; this is the other four.
    behind = [feed for feed in facts.feeds if feed.state != "current" and feed.name != "nse"]
    if behind:
        found.append(
            Notice(
                level="fix",
                title=f"{len(behind)} data feed{'s are' if len(behind) > 1 else ' is'} behind",
                detail=", ".join(feed.description for feed in behind) + ".",
                link="system/data",
            )
        )
    # The forward test's own halt is already in `late`, as the cause of it.
    found.extend(
        Notice(
            level="fix",
            title=f"The {book.book} paper book is halted",
            detail=book.halt_reason,
            link="paper/overview",
        )
        for book in facts.books
        if book.halted and book.book != "main"
    )
    if facts.ai_problem:
        found.append(
            Notice(
                level="fix",
                title="The last AI check did not finish",
                detail=(
                    f"{facts.ai_problem[:1].upper()}{facts.ai_problem[1:]}. The accounts traded "
                    "without it."
                ),
                link="paper/orders",
            )
        )
    if not facts.database:
        found.append(
            Notice(
                level="fix",
                title="The research database is off",
                detail=(
                    "Registered questions cannot be read, and a test run now would not be "
                    "counted. Start Docker Desktop, then: docker compose up -d postgres"
                ),
                link="research/questions",
            )
        )
    return found


def _fallen(falls: list[Fall]) -> list[Notice]:
    """One line a share: how far, who holds it, and what the algorithm will do."""
    found = []
    for fall in falls:
        names = [ACCOUNTS.get(book, book) for book in fall.books]
        accounts = f"{' and '.join(names)} paper account{'s' if len(names) > 1 else ''}"
        found.append(
            Notice(
                level="look",
                title=(
                    f"{fall.move.symbol} fell {-fall.move.change:.0%} on "
                    f"{fall.move.session.day} {fall.move.session:%B}"
                ),
                detail=f"Held by the {accounts}. {_reaction(fall.books)}",
                link="paper/overview",
            )
        )
    return found


def _reaction(books: tuple[str, ...]) -> str:
    """What the accounts holding a share that crashed will do about it."""
    said = []
    if set(books) - {EARNINGS_BOOK}:
        said.append(
            f"The algorithm leaves the last {evening_args().skip} sessions out of its ranking, "
            "so it does not sell because of this and may buy more."
        )
    if EARNINGS_BOOK in books:
        said.append(
            "The earnings account goes by company results and not by price, so it keeps the "
            "share at least until it next chooses."
        )
    return " ".join(said)


def _refused(books: list[BookSummary]) -> list[Notice]:
    """Accounts so far under their best that every order they make is refused."""
    limit = -DrawdownLadder().rungs[-1].drawdown_pct
    return [
        Notice(
            level="look",
            title=f"The {ACCOUNTS.get(book.book, book.book)} paper account has stopped trading",
            detail=(
                f"It is {-(book.below_best or 0):.0%} below its best. From {limit:.0%} down the "
                "safety checks refuse every order, sales included, until it recovers."
            ),
            link="paper/overview",
        )
        for book in books
        if book.refused and not book.halted
    ]


def _undecided(facts: Facts) -> list[Notice]:
    unmet = [check for check in facts.readiness.progress if not check.passed]
    unsigned = [item for item in facts.readiness.signoffs if not item.current]
    found = []
    if facts.live_armed and (unmet or unsigned):
        found.append(
            Notice(
                level="decide",
                title="Live trading is switched on before the checks are done",
                detail=(
                    "Set NEUTRON_LIVE_ENABLED=0 in .env until the paper run and the "
                    "sign-offs are complete, or leave it on knowingly."
                ),
                link="system/readiness",
            )
        )
    if unsigned:
        found.append(
            Notice(
                level="decide",
                title=f"{len(unsigned)} of {len(facts.readiness.signoffs)} sign-offs outstanding",
                detail="Statements only you can make, such as your tax position being understood.",
                link="system/readiness",
            )
        )
    return found


def notices(facts: Facts) -> list[Notice]:
    """What is wrong, then what the market did, then what is waiting on a decision."""
    return [
        *_broken(facts),
        *_refused(facts.books),
        *_fallen(facts.falls),
        *_undecided(facts),
    ]


def _ai_problem(state_dir: Path) -> str:
    check = last_check(state_dir) if settings.ai_check else None
    return check.problem if check else ""


def _facts(risk: RiskEngine, state_dir: Path, now: datetime) -> Facts:
    feeds = feed_states(settings.lake, now)
    prices = next(feed.newest for feed in feeds if feed.name == "nse")
    return Facts(
        killed=risk.is_killed,
        late=overdue(prices, PaperStateStore(state_dir), now, expected_sessions(settings.lake)),
        feeds=feeds,
        books=books_under(state_dir).books,
        falls=newest_falls(state_dir),
        database=_database.get(),
        ai_problem=_ai_problem(state_dir),
        live_armed=settings.env.is_live and bool(settings.live_enabled),
        readiness=readiness(AttestationStore()),
    )


def build_overview_router(risk: RiskEngine, state_dir: Path) -> APIRouter:
    router = APIRouter(tags=["overview"])

    @router.get("/overview", response_model=OverviewResponse, dependencies=[ReadAccess])
    def overview(session: SessionCookie = None) -> OverviewResponse:
        """What needs attention, and which services are up."""
        now = utc_now()
        facts = _facts(risk, state_dir, now)
        broker = credential_gate(session)
        return OverviewResponse(
            as_of=now,
            notices=notices(facts),
            services=[
                Service(
                    name="Research database",
                    up=facts.database,
                    detail="Running" if facts.database else "Not running",
                ),
                Service(name="Broker", up=broker.ready, detail=broker.detail),
            ],
        )

    return router
