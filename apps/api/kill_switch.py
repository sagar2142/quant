"""The kill switch over HTTP, and its memory -- MASTER_PLAN §8, §12.7.

**A halt has to outlive the process that recorded it.** It lived in the risk
engine's memory, and the API runs under a reloader, so saving a source file
released it. It is now written to Postgres and read back at startup.

**Engaging and releasing fail in opposite directions, on purpose.** Engaging
takes effect in memory first and reports whether it was also saved: a halt must
not wait for a database. Releasing is saved first and refused when it cannot be:
a release that only this process knew about would leave the record saying halted
and the order path saying go.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from apps.api.auth import WriteAccess
from ops.alerts import AlertRouter
from ops.db import optional_connection
from trading.risk.engine import RiskEngine
from trading.risk.kill_store import read_kill, write_engaged, write_released

__all__ = ["KillRecord", "KillStore", "PostgresKillStore", "build_kill_router"]

logger = logging.getLogger("uvicorn.error")


@dataclass
class KillRecord:
    """Whether the halt in force would survive a restart.

    Reported with the vitals. Only the answer to the request that engaged it
    used to carry this, so refreshing the page lost the warning.
    """

    saved: bool = True


class KillStore(Protocol):
    """Where a halt is remembered."""

    def restore(self, risk: RiskEngine) -> None: ...

    def save_engaged(self, reason: str, operator: str) -> bool: ...

    def save_released(self, operator: str) -> bool: ...


class PostgresKillStore:
    """The `kill_switch` row."""

    def restore(self, risk: RiskEngine) -> None:
        """Re-engage a halt this process has not heard about.

        Never releases. An unreachable database is logged and left alone: the
        order path needs the same database and refuses without it.
        """
        try:
            with optional_connection() as conn:
                if conn is None:
                    logger.warning("kill switch state could not be read; live orders will refuse")
                    return
                state = read_kill(conn)
        except Exception:
            logger.exception("kill switch state could not be read")
            return
        if state.engaged and not risk.is_killed:
            risk.engage_kill(state.reason or "halt restored", state.engaged_by or "unknown")
            logger.warning("kill switch is ENGAGED, restored from the last run")

    def save_engaged(self, reason: str, operator: str) -> bool:
        try:
            with optional_connection() as conn:
                if conn is None:
                    return False
                write_engaged(conn, reason, operator)
                conn.commit()
        except Exception:
            logger.exception("the halt is in force but could not be saved")
            return False
        return True

    def save_released(self, operator: str) -> bool:
        try:
            with optional_connection() as conn:
                if conn is None:
                    return False
                write_released(conn, operator)
                conn.commit()
        except Exception:
            logger.exception("the release could not be saved")
            return False
        return True


class KillRequest(BaseModel):
    reason: str = Field(min_length=3, description="Why. Required for review.")
    operator: str = Field(min_length=1, description="Who. Required for attribution.")


class KillResponse(BaseModel):
    engaged: bool
    reason: str
    operator: str
    #: False when the halt is in force here but would not survive a restart.
    persisted: bool = True


def build_kill_router(
    risk: RiskEngine,
    alerts: AlertRouter,
    store: KillStore | None = None,
    record: KillRecord | None = None,
) -> APIRouter:
    """Engage and release.

    Args:
        risk: The engine whose switch this is.
        alerts: Where both events are announced. The console is never the only
            place a halt is recorded (§12.7).
        store: Where the halt is remembered. None keeps it in memory, which is
            for tests: the suite must not halt the machine it runs on.
        record: Kept up to date with whether the halt was saved.
    """
    router = APIRouter(tags=["risk"])
    record = record or KillRecord()

    @router.post("/kill", response_model=KillResponse, dependencies=[WriteAccess])
    def engage_kill(request: KillRequest) -> KillResponse:
        """Halt all new orders.

        Both a reason and an operator are required: an unattributed halt with
        no stated cause cannot be reviewed afterwards, and the same constraint
        exists in the database and in the engine.
        """
        try:
            risk.engage_kill(request.reason, request.operator)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        saved = store.save_engaged(request.reason, request.operator) if store else True
        record.saved = saved
        reason = request.reason if saved else f"{request.reason} (NOT SAVED: lost on restart)"
        alerts.kill_switch(engaged=True, by=request.operator, reason=reason)
        return KillResponse(
            engaged=True, reason=request.reason, operator=request.operator, persisted=saved
        )

    @router.post("/kill/release", response_model=KillResponse, dependencies=[WriteAccess])
    def release_kill(request: KillRequest) -> KillResponse:
        """Resume trading. Manual only — there is deliberately no auto-release."""
        if not request.operator.strip():
            raise HTTPException(status_code=422, detail="releasing requires an operator")
        if store is not None and not store.save_released(request.operator):
            raise HTTPException(
                status_code=503,
                detail="still halted: the release could not be saved. Start Postgres and retry.",
            )
        risk.release_kill(request.operator)
        record.saved = True
        alerts.kill_switch(engaged=False, by=request.operator, reason=request.reason)
        return KillResponse(engaged=False, reason=request.reason, operator=request.operator)

    return router
