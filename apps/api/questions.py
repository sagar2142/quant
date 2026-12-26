"""The registered questions and what became of them -- MASTER_PLAN §5.1, §5.5.

A question is written down with what would answer it before anything is run, and
from then on every attempt at it is counted. That record is the reason a result
here can be believed, and it was readable only through SQL.

**An unreachable database is said, never shown as an empty list.** "No questions
registered" and "the record cannot be read" call for opposite responses, and the
first invites registering one again.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import date, datetime
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from apps.api.auth import ReadAccess
from ops.db import database_answers, optional_connection

__all__ = ["QuestionsResponse", "build_questions_router", "read_questions"]

UNREACHABLE = (
    "The research database is not running. Start Docker Desktop, then: "
    "docker compose up -d postgres"
)

#: The newest rejection only. A question can be tested at more than one stage,
#: and the last one is why it is closed.
_QUERY = """
SELECT h.hypothesis_id::text, h.statement, h.economic_mechanism, h.prediction,
       h.success_criteria, h.kill_criteria, h.status::text, h.n_trials,
       h.created_at, h.resolved_at, h.dev_start, h.test_start, h.test_end,
       r.killed_at_stage, r.reason
  FROM hypotheses h
  LEFT JOIN LATERAL (
        SELECT killed_at_stage, reason FROM rejection_log
         WHERE hypothesis_id = h.hypothesis_id
         ORDER BY rejected_at DESC LIMIT 1) r ON TRUE
 ORDER BY (h.status = 'OPEN') DESC, h.created_at DESC
"""


class Question(BaseModel):
    id: str
    statement: str
    mechanism: str
    prediction: str
    success_criteria: dict[str, Any]
    kill_criteria: dict[str, Any]
    #: OPEN, CONFIRMED, REJECTED or ABANDONED.
    status: str
    #: Attempts so far. The database counts them; nothing here can forget to.
    trials: int
    registered: datetime
    resolved: datetime | None
    data_from: date
    #: The year kept back, to be read once.
    locked_from: date
    locked_to: date
    rejected_at_stage: str | None
    rejection_reason: str | None


class QuestionsResponse(BaseModel):
    available: bool
    #: Why there is nothing to show, when the record could not be read.
    reason: str
    questions: list[Question]


def read_questions(connection: Any) -> list[Question]:
    with connection.cursor() as cur:
        cur.execute(_QUERY)
        rows = cur.fetchall()
    fields = list(Question.model_fields)
    return [Question(**dict(zip(fields, row, strict=True))) for row in rows]


def questions(
    connect: Callable[[], AbstractContextManager[Any | None]] = optional_connection,
    answers: Callable[[], bool] = database_answers,
) -> QuestionsResponse:
    """Every registered question, open ones first."""
    if not answers():
        return QuestionsResponse(available=False, reason=UNREACHABLE, questions=[])
    with connect() as connection:
        if connection is None:
            return QuestionsResponse(available=False, reason=UNREACHABLE, questions=[])
        return QuestionsResponse(available=True, reason="", questions=read_questions(connection))


def build_questions_router() -> APIRouter:
    router = APIRouter(tags=["research"])

    @router.get("/research/questions", response_model=QuestionsResponse, dependencies=[ReadAccess])
    def questions_() -> QuestionsResponse:
        """The register: what was asked, what would settle it, and what happened."""
        return questions()

    return router
