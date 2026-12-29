"""The drift number, over HTTP — MASTER_PLAN §M9, §35.

**Its own endpoint, deliberately, because it runs a backtest.** `/paper/status`
is polled every second by the console; this reads the whole panel and replays
the strategy over it, which takes seconds. Putting it behind the same route
would make the cheapest screen in the system the most expensive one, and the
poll would spend the machine re-deriving a number that changes once a day.

**Cached on the log rather than on a clock.** The key is the cycle count and
the last session traded, so a new cycle invalidates it exactly and nothing else
ever does. A time-to-live would have to choose between serving a stale number
and recomputing one that cannot have moved.

**Absence is reported, never rounded to zero.** `measurable` says whether a
number was computed at all; `reason` says why not. A tracking error of zero on
an unmeasured report is not agreement — nothing looked.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from apps.api.auth import ReadAccess
from quant.math.metrics.drift import MIN_SESSIONS, DriftReport

__all__ = ["DriftResponse", "build_drift_router", "forget_drift"]


class DriftResponse(BaseModel):
    """Paper against backtest, as the console reads it."""

    #: Whether a number was computed. False means the fields below are unset,
    #: not that the curves agree.
    measurable: bool
    #: Why there is no number, when there is none. Empty once there is one.
    reason: str
    #: Sessions present in both curves.
    sessions: int
    #: Sessions needed before a tracking error means anything.
    sessions_required: int
    paper_return: float | None
    backtest_return: float | None
    #: Total-return difference. Negative is the expected direction — paper pays
    #: costs the backtest only estimated.
    gap: float | None
    #: Annualised dispersion of the daily differences. The headline: two curves
    #: can end together having disagreed every session.
    tracking_error: float | None
    mean_drift: float | None
    worst_session: str | None
    worst_gap: float | None
    #: Evenings only the backtest traded, because the machine was off.
    missed: int
    #: True when paper *beat* the model, which is the worse finding: the
    #: backtest was pessimistic in a way nobody designed.
    paper_ahead: bool


#: Last computed report, keyed on the log it was computed from.
_cached: tuple[tuple[int, str], DriftResponse] | None = None


def forget_drift() -> None:
    """Drop the cache. For tests, and for a log rewritten underneath us."""
    global _cached  # noqa: PLW0603 - one process-wide cache, as intended
    _cached = None


def _response(report: DriftReport) -> DriftResponse:
    if not report.measurable:
        return DriftResponse(
            measurable=False,
            reason=report.reason or "drift has not been computed",
            sessions=report.sessions,
            sessions_required=MIN_SESSIONS,
            paper_return=None,
            backtest_return=None,
            gap=None,
            tracking_error=None,
            mean_drift=None,
            worst_session=None,
            worst_gap=None,
            missed=0,
            paper_ahead=False,
        )
    return DriftResponse(
        measurable=True,
        reason="",
        sessions=report.sessions,
        sessions_required=MIN_SESSIONS,
        paper_return=report.paper_return,
        backtest_return=report.backtest_return,
        gap=report.gap,
        tracking_error=report.tracking_error,
        mean_drift=report.mean_drift,
        worst_session=report.worst_session.isoformat() if report.worst_session else None,
        worst_gap=report.worst_gap,
        missed=report.missed,
        paper_ahead=report.gap > 0,
    )


def build_drift_router(state_dir: Any) -> APIRouter:
    """Routes for the paper-versus-backtest comparison."""
    router = APIRouter(tags=["paper"])

    @router.get("/paper/drift", response_model=DriftResponse, dependencies=[ReadAccess])
    def drift() -> DriftResponse:
        """Compare the paper book against a backtest of the same strategy.

        Seconds, not milliseconds: it replays the strategy over the panel. The
        console fetches it on demand rather than in its poll loop, and the
        result is cached until another cycle is recorded.
        """
        global _cached  # noqa: PLW0603 - one process-wide cache, as intended
        from apps.cli.drift import measure_drift  # noqa: PLC0415 - heavy, on demand
        from trading.paper.state import PaperStateStore  # noqa: PLC0415

        store = PaperStateStore(state_dir)
        rows = store.equity_history()
        # The log itself is the cache key: how many cycles, and the last one
        # traded. A new cycle misses; nothing else does.
        key = (len(rows), str(rows[-1].get("session", "")) if rows else "")
        if _cached is not None and _cached[0] == key:
            return _cached[1]

        answer = _response(measure_drift(store))
        _cached = (key, answer)
        return answer

    return router
