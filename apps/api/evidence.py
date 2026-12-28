"""What has shown that the algorithm's way of choosing works -- MASTER_PLAN §6, §20.

Shown beside every answer the algorithm gives, because an untested one looks
exactly as sure of itself as a tested one.

**Only a question about this ranking counts.** The register holds questions
about many signals. A confirmed one about earnings says nothing about buying
what has risen, and "one question confirmed" next to a momentum order would be
read as though it did.
"""

from __future__ import annotations

from functools import lru_cache
from time import monotonic
from typing import Literal

from pydantic import BaseModel

from apps.api.questions import QuestionsResponse, questions
from apps.cli.questions_fourth import ALGORITHM_QUESTION
from apps.cli.resolve import factor_for
from quant.research.factors import Factor

__all__ = ["Evidence", "evidence", "recent_questions"]

#: Seconds the register's answer is kept. With the database off, asking takes
#: over half a second to fail, and a share's page asks twice.
KEPT_FOR = 30

#: The signals that are the algorithm's own: past return, most recent days left
#: out. Volatility, earnings and the rest are other ideas.
OWN_RANKING = frozenset({Factor.MOMENTUM_12_1, Factor.MOMENTUM_6_1, Factor.MOMENTUM_1M})

_STANDING = {
    "OPEN": "The question behind this way of choosing shares is still being tested.",
    "REJECTED": "The question behind this way of choosing shares was tested and rejected.",
    "ABANDONED": "The question behind this way of choosing shares was dropped before an answer.",
}


class Evidence(BaseModel):
    """Whether anything has shown that this kind of choice makes money."""

    #: `unknown` when the record could not be read, which is not "unproven".
    state: Literal["proven", "unproven", "unknown"]
    detail: str


@lru_cache(maxsize=1)
def _read(moment: int) -> QuestionsResponse:
    del moment  # cache identity only
    return questions()


def recent_questions() -> QuestionsResponse:
    """The register, read at most once in `KEPT_FOR` seconds."""
    return _read(int(monotonic() // KEPT_FOR))


def evidence() -> Evidence:
    """What the register says about the algorithm's own ranking, not rounded up."""
    register = recent_questions()
    if not register.available:
        return Evidence(
            state="unknown",
            detail="The record of tests cannot be read, because the research database is off.",
        )
    own = [
        question.status
        for question in register.questions
        if question.statement.startswith(ALGORITHM_QUESTION)
        or factor_for(question.statement)[0] in OWN_RANKING
    ]
    if "CONFIRMED" in own:
        return Evidence(
            state="proven", detail="The question behind this way of choosing shares was confirmed."
        )
    if own:
        return Evidence(state="unproven", detail=_STANDING.get(own[0], _STANDING["OPEN"]))
    return Evidence(
        state="unproven",
        detail="No registered question tests this way of choosing shares.",
    )
