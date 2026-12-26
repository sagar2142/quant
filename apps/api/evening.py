"""The evening run and the data it keeps current, for the console -- §13.4, §12.7.

`/system/feeds` says which sessions each feed holds against which have been
published, holidays taken into account. `/system/evening` says what the recent
runs did and what is overdue. `/system/schedule` says when Windows will start
the next one, on its own because it is the only one of the three that is slow.

Both read what the terminal commands read, through the same functions: a second
opinion about which session is due would sooner or later be a different one.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from apps.api.auth import ReadAccess
from apps.api.recent import Recent
from apps.cli.daily import held_sessions
from apps.cli.heartbeat import overdue
from apps.cli.ingest_holidays import expected_sessions
from core.clock import utc_now
from core.config import settings
from ops.evening_log import EveningRun, read_runs
from ops.schedule import FEEDS, latest_due_session
from ops.task_schedule import TaskState, task_state
from trading.paper.state import PaperStateStore

__all__ = [
    "EveningResponse",
    "FeedState",
    "build_evening_router",
    "evening",
    "feed_states",
    "prices_held",
]

LOG = Path("logs") / "daily.log"

#: A log still being written to belongs to a run still going. The longest quiet
#: stretch inside a healthy one is a feed waiting out a slow exchange.
STILL_RUNNING_SECONDS = 10 * 60

#: Task Scheduler takes about a second to answer and the answer changes daily.
_task: Recent[TaskState] = Recent(600.0, task_state)


class FeedState(BaseModel):
    """One feed: what is held, against what has been published."""

    name: str
    description: str
    required: bool
    sessions: int
    first: date | None
    newest: date | None
    #: The newest session whose file exists by now. None before the first one.
    due: date | None
    #: Trading days published and not held, counted from the newest one held.
    behind: int
    state: Literal["current", "behind", "empty"]


class StepRow(BaseModel):
    name: str
    outcome: str


class RunRow(BaseModel):
    started: datetime
    ended: datetime
    kind: str
    outcome: str
    problem: str
    warnings: list[str]
    steps: list[StepRow]


class EveningResponse(BaseModel):
    #: What should have happened by now and has not. Empty is the good answer.
    late: list[str]
    due: date | None
    prices_through: date | None
    paper_through: date | None
    #: Newest first.
    runs: list[RunRow]


class ScheduleResponse(BaseModel):
    #: None when this machine has no Task Scheduler, or it did not answer.
    installed: bool | None
    next_run: datetime | None


def feed_states(lake: Path, now: datetime) -> list[FeedState]:
    calendar = expected_sessions(lake)
    found = []
    for feed in FEEDS:
        held = held_sessions(feed, lake)
        newest = max(held, default=None)
        due = latest_due_session(feed, now, calendar)
        missing = 0
        if newest is not None and due is not None and newest < due:
            missing = len(calendar.sessions_between(newest, due)) - calendar.is_session(newest)
        state: Literal["current", "behind", "empty"] = "behind" if missing else "current"
        found.append(
            FeedState(
                name=feed.name,
                description=feed.description,
                required=feed.required,
                sessions=len(held),
                first=min(held, default=None),
                newest=newest,
                due=due,
                behind=missing,
                state="empty" if newest is None else state,
            )
        )
    return found


#: The console asks once a second, from every window that is open.
_feeds: Recent[list[FeedState]] = Recent(5.0, lambda: feed_states(settings.lake, utc_now()))


def prices_held() -> FeedState:
    """The NSE price feed, a few seconds old at most."""
    return next(feed for feed in _feeds.get() if feed.name == "nse")


def _outcome(run: EveningRun, latest: bool, now: datetime) -> str:
    quiet = (now - run.last_line).total_seconds()
    if latest and run.outcome == "unfinished" and quiet < STILL_RUNNING_SECONDS:
        return "running"
    return run.outcome


def _rows(runs: list[EveningRun], now: datetime) -> list[RunRow]:
    return [
        RunRow(
            started=run.started,
            ended=run.last_line,
            kind=run.kind,
            outcome=_outcome(run, latest=index == 0, now=now),
            problem=run.problem,
            warnings=run.warnings,
            steps=[StepRow(name=step.name, outcome=step.outcome) for step in run.steps],
        )
        for index, run in enumerate(runs)
    ]


def _last_traded(store: PaperStateStore) -> date | None:
    sessions = [str(row["session"])[:10] for row in store.equity_history() if row.get("session")]
    return date.fromisoformat(sessions[-1]) if sessions else None


def evening(log: Path, state_dir: Path, lake: Path, now: datetime) -> EveningResponse:
    """Everything known about the evening run, from what it leaves behind."""
    prices = next(feed for feed in feed_states(lake, now) if feed.name == "nse")
    store = PaperStateStore(state_dir)
    return EveningResponse(
        late=overdue(prices.newest, store, now, expected_sessions(lake)),
        due=prices.due,
        prices_through=prices.newest,
        paper_through=_last_traded(store),
        runs=_rows(read_runs(log), now),
    )


def build_evening_router(state_dir: Path) -> APIRouter:
    router = APIRouter(prefix="/system", tags=["operations"])

    @router.get("/feeds", response_model=list[FeedState], dependencies=[ReadAccess])
    def feeds() -> list[FeedState]:
        """What each feed holds, against what has been published."""
        return feed_states(settings.lake, utc_now())

    @router.get("/evening", response_model=EveningResponse, dependencies=[ReadAccess])
    def evening_() -> EveningResponse:
        """What the recent runs did, and anything overdue."""
        return evening(LOG, state_dir, settings.lake, utc_now())

    @router.get("/schedule", response_model=ScheduleResponse, dependencies=[ReadAccess])
    def schedule() -> ScheduleResponse:
        """When Windows will next start the evening run."""
        task = _task.get()
        return ScheduleResponse(installed=task.installed, next_run=task.next_run)

    return router
