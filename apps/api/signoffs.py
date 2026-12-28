"""How ready this is for real money, and what only a person can say -- §40.

`apps.cli.readiness` prints three lists: checks a machine runs, how far the
paper run has got, and statements somebody has to make. The first takes minutes
and stays in the terminal. The other two are read here.

**Recording one changes no switch.** Live trading is decided by the environment
and nothing reads this file to decide it. That is also why a sign-off does not
need the write token an order does, while still needing a name: the record is of
who said it.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from apps.api.auth import ReadAccess
from apps.cli.readiness import ATTESTATION_VALIDITY, HUMAN_ATTESTATIONS, operational_checks
from ops.attestations import AttestationStore, slug_for

__all__ = ["ReadinessResponse", "build_signoffs_router", "readiness"]


class CheckRow(BaseModel):
    name: str
    passed: bool
    detail: str


class SignOff(BaseModel):
    slug: str
    title: str
    why: str
    #: Signed, and not since expired.
    current: bool
    operator: str
    note: str
    signed_at: datetime | None
    expires_at: datetime | None
    #: How long a signature counts for. None when it does not lapse.
    valid_days: int | None


class ReadinessResponse(BaseModel):
    #: How far the paper run has got.
    progress: list[CheckRow]
    signoffs: list[SignOff]


class SignRequest(BaseModel):
    operator: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)


def _signoff(title: str, why: str, store: AttestationStore) -> SignOff:
    slug = slug_for(title)
    found = store.get(slug)
    return SignOff(
        slug=slug,
        title=title,
        why=why,
        current=found is not None and found.is_current(),
        operator=found.operator if found else "",
        note=found.note if found else "",
        signed_at=found.attested_at if found else None,
        expires_at=found.expires_at if found else None,
        valid_days=ATTESTATION_VALIDITY.get(slug),
    )


def _named(slug: str) -> tuple[str, str]:
    for title, why in HUMAN_ATTESTATIONS:
        if slug_for(title) == slug:
            return title, why
    raise HTTPException(status_code=404, detail=f"the checklist has no item {slug!r}")


def readiness(store: AttestationStore) -> ReadinessResponse:
    return ReadinessResponse(
        progress=[
            CheckRow(name=check.name, passed=check.passed, detail=check.detail)
            for check in operational_checks()
        ],
        signoffs=[_signoff(title, why, store) for title, why in HUMAN_ATTESTATIONS],
    )


def build_signoffs_router(store: AttestationStore | None = None) -> APIRouter:
    router = APIRouter(prefix="/system", tags=["operations"])
    record = store or AttestationStore()

    @router.get("/readiness", response_model=ReadinessResponse, dependencies=[ReadAccess])
    def readiness_() -> ReadinessResponse:
        """The paper run's progress, and every statement a person has to make."""
        return readiness(record)

    @router.post("/signoffs/{slug}", response_model=SignOff, dependencies=[ReadAccess])
    def sign(slug: str, request: SignRequest) -> SignOff:
        """Record that somebody stands behind one item."""
        title, why = _named(slug)
        if not request.operator.strip():
            raise HTTPException(status_code=422, detail="a sign-off needs a name")
        record.record(slug, request.operator, request.note, ATTESTATION_VALIDITY.get(slug))
        return _signoff(title, why, record)

    @router.delete("/signoffs/{slug}", response_model=SignOff, dependencies=[ReadAccess])
    def withdraw(slug: str) -> SignOff:
        """Take a sign-off back. The item then reads as never signed."""
        title, why = _named(slug)
        record.withdraw(slug)
        return _signoff(title, why, record)

    return router
