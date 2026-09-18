"""Running the daily jobs from the console — MASTER_PLAN §13.6, §20.

**Everything here already existed as a command.** The ingest and the simulation
cycle were run by hand in a terminal, which is fine for the person who wrote
them and a poor answer for anyone operating the system: the console could show
you that the panel was six days stale and offer no way to fix it, which is the
same failure as a screen that reports a problem it cannot act on.

These endpoints call the CLI's own `run()` rather than reimplementing it. A
second copy of "work out which sessions are missing and fetch them" would
eventually disagree with the first, and the disagreement would be a silently
missing session. What is added here is the plumbing a browser needs — a job id,
progress, and the printed output kept where it can be read afterwards.

**They share the lab's job runner**, which is one worker pulling one queue. That
serialisation is doing real work: two ingests writing the same Parquet
directory, or two cycles racing on one account, are corruption rather than
contention, and the queue makes both impossible without a lock of its own.

**Read access, not write**, on the same reasoning as the lab. `WriteAccess`
gates the kill switch and order entry and is disabled outright without an API
token; the fail-safe direction for money. Neither of these is money. The ingest
spends bandwidth, and the cycle is guarded by `assert_not_live` so it cannot run
at all in a live environment — and by `already_traded`, so a second cycle on a
session already traded is a no-op rather than a duplicate.
"""

from __future__ import annotations

import contextlib
import io
import sys
import threading
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from typing import TextIO

from apps.api.auth import ReadAccess
from apps.api.jobs import JobQueueFullError, JobRunner, Progress
from apps.api.lab import JobResponse, _as_response

__all__ = ["build_operations_router"]

#: Lines of a command's output kept in the job result.
#:
#: The ingest prints a line per feed and the cycle prints its whole report, so
#: this is generous for both. The tail rather than the head: the summary a
#: reader wants is at the end, and a truncated run should show how it finished.
OUTPUT_LINES = 60


class IngestRequest(BaseModel):
    """Which feeds to fetch, and how politely."""

    #: Fetch the announced board-meeting calendar too. NSE keeps no archive of
    #: it, so a day not fetched is a day nobody can recover.
    events: bool = True
    #: Evaluate the alert rules against the lake this run produced.
    alerts: bool = True
    #: Seconds between requests. The exchanges rate-limit, and an evening run
    #: has time.
    pause: float = Field(default=1.0, ge=0.0, le=10.0)


class CycleRequest(BaseModel):
    """One simulation cycle."""

    top: int = Field(default=30, ge=2, le=200)
    #: Acknowledge a reconciliation halt and continue. A human decision (§9),
    #: which is why it is a field rather than something the console sets for
    #: you — a halt that a retry clears is not a halt.
    clear_halt: bool = False


class _ThreadStdout:
    """A `sys.stdout` that answers to whichever thread is writing.

    **`contextlib.redirect_stdout` is process-wide, and the job is not.** It
    assigns `sys.stdout`, which every thread shares, while the work it captures
    runs on the single job worker. For the minutes an ingest takes, that means
    every other thread in the API process — uvicorn's own logging above all —
    had its output silently diverted into the job's buffer: gone from the
    terminal, and appearing in the console as if the ingest had printed it.

    So the redirect is kept, and made thread-scoped. A thread that has asked to
    capture writes to its own buffer; every other thread reaches the real
    stream, which is what it was always doing.
    """

    def __init__(self, real: Any) -> None:
        # `_real` first: `__getattr__` reads it, so anything touching the
        # instance before it exists would recurse until the stack ended.
        self._real = real
        self._local = threading.local()

    def _target(self) -> Any:
        return getattr(self._local, "buffer", None) or self._real

    def write(self, text: str) -> int:
        return int(self._target().write(text))

    def flush(self) -> None:
        self._target().flush()

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        # Asked by anything that colours its output. Answered about the real
        # terminal, never the capture buffer: a captured run is not a terminal,
        # and claiming otherwise would put escape codes in the stored log.
        return bool(getattr(self._real, "isatty", bool)())

    def __getattr__(self, name: str) -> Any:
        """Everything not overridden is the real stream's.

        `encoding`, `buffer`, `fileno` and the rest are delegated rather than
        reimplemented, because a partial file object is the kind of thing that
        works until some library asks it one question nobody anticipated. Not
        a `TextIOBase` subclass for the same reason in reverse: that class
        declares `encoding` a read-only slot, so the shim could neither carry
        the real stream's encoding nor let anything set one.
        """
        return getattr(self._real, name)

    @contextlib.contextmanager
    def capture(self) -> Iterator[io.StringIO]:
        """Send *this* thread's writes to a fresh buffer for the duration."""
        buffer = io.StringIO()
        previous = getattr(self._local, "buffer", None)
        self._local.buffer = buffer
        try:
            yield buffer
        finally:
            # Restored rather than cleared: nesting is not expected, but a
            # cleared slot would silently promote an inner capture's exit into
            # an outer one's loss of output.
            self._local.buffer = previous


_INSTALL_LOCK = threading.Lock()


def _thread_stdout() -> _ThreadStdout:
    """The installed shim, installing it on first use.

    Re-wraps whenever something else has taken `sys.stdout` since — pytest's
    capture does exactly that — so the shim always sits on top of whatever the
    real destination currently is rather than pinning the one it first saw.
    """
    with _INSTALL_LOCK:
        current = sys.stdout
        if isinstance(current, _ThreadStdout):
            return current
        shim = _ThreadStdout(current)
        # Cast because the shim is a duck-typed stream, not a `TextIO`; it
        # answers every attribute the real one does, through `__getattr__`.
        sys.stdout = cast("TextIO", shim)
        return shim


def _captured(argv: list[str], entry: Any, report: Progress) -> dict[str, Any]:
    """Run a CLI entry point, keeping what it printed.

    A CLI's output *is* its interface — the ingest says which feeds were due
    and which were not served, and the cycle prints its whole report. Throwing
    that away and returning an exit code would leave the console showing
    "failed" with nowhere to look.
    """
    report("running")
    with _thread_stdout().capture() as buffer:
        code = int(entry(argv))
    lines = [line for line in buffer.getvalue().splitlines() if line.strip()]
    return {"exit_code": code, "output": lines[-OUTPUT_LINES:]}


def build_operations_router(runner: JobRunner) -> APIRouter:
    """Ingest and simulation, as jobs.

    Args:
        runner: The lab's runner, shared so `/lab/jobs` lists every kind of
            work in one place. A console that had to poll two queues to find
            out whether anything was running would eventually show one of them.
    """
    router = APIRouter(prefix="/system", tags=["operations"])

    def _submit(kind: str, label: str, work: Any) -> JobResponse:
        try:
            return _as_response(runner.submit(kind, label, work), with_result=False)
        except JobQueueFullError as exc:
            # 429, not 500: the request was fine and the machine is busy.
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @router.post("/ingest", response_model=JobResponse, dependencies=[ReadAccess])
    def ingest(request: IngestRequest) -> JobResponse:
        """Fetch whatever every feed is missing.

        Safe to run repeatedly and at the wrong time of day: the planner's
        whole job is to make "too early" a no-op rather than a session recorded
        as unavailable.
        """
        from apps.cli import daily  # noqa: PLC0415 - heavy, and only on demand

        argv = ["--pause", str(request.pause)]
        if request.events:
            argv.append("--events")
        if request.alerts:
            argv.append("--alerts")

        return _submit(
            "ingest",
            "every feed" if request.events else "market feeds",
            lambda report: _captured(argv, daily.run, report),
        )

    @router.post("/cycle", response_model=JobResponse, dependencies=[ReadAccess])
    def cycle(request: CycleRequest) -> JobResponse:
        """Run one simulation cycle against the latest session held.

        Exit code 2 is a halt, and it reaches the result rather than raising:
        a halted cycle ran and produced a finding, which is different from a
        cycle that could not run at all.
        """
        from apps.cli import paper  # noqa: PLC0415 - heavy, and only on demand

        argv = ["--top", str(request.top)]
        if request.clear_halt:
            argv.append("--clear-halt")

        return _submit(
            "cycle",
            f"simulation · top {request.top}",
            lambda report: _captured(argv, paper.run, report),
        )

    return router
