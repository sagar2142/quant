"""Where one share stands on the signals under test -- MASTER_PLAN §5.1, §6.

Three published effects cleared the first measurement on Indian data. None is
confirmed and none takes part in any decision. They are shown beside a share so
that somebody researching it sees what the evidence so far would say, with the
state of that evidence attached.

**A score, never a result.** This reads the newest session's ranking. It does
not look at what any share went on to do, so it cannot spend the year of data
held back for the final test.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from threading import Lock

import polars as pl
from pydantic import BaseModel

from apps.api.evidence import recent_questions
from apps.api.panel_source import _lake_fingerprint, _panel
from apps.cli.resolve import factor_for
from core.instruments import InstrumentId
from quant.research.factors import Factor, FactorSpec, build_factor

__all__ = ["SignalStanding", "signal_standings"]

#: Enough sessions for a filing and the same quarter a year before it.
WINDOW = 420

#: What each signal measures, in one plain sentence. Higher is the better end
#: for all three.
UNDER_TEST: dict[Factor, tuple[str, str]] = {
    Factor.EARNINGS_SURPRISE: (
        "Earnings surprise",
        "Profit per share against the same quarter last year. Counted for 90 days after results.",
    ),
    Factor.EARNINGS_YIELD: (
        "Earnings yield",
        "Quarterly profit per share against the price. High means cheap for what it earns.",
    ),
    Factor.DELIVERY_SHIFT: (
        "Delivery shift",
        "Whether buyers are keeping more of what they buy than they usually do in this share.",
    ),
}


class SignalStanding(BaseModel):
    key: str
    label: str
    meaning: str
    #: Share of the ranked market this one beats, 0 to 1. Null when it has no
    #: score, and `detail` says why.
    beats: float | None
    ranked: int
    session: date | None
    #: OPEN, CONFIRMED, REJECTED or ABANDONED. Empty when the record of tests
    #: could not be read or holds no such question.
    status: str
    detail: str


@dataclass(frozen=True)
class _Scores:
    session: date | None
    beats: dict[InstrumentId, float]


@lru_cache(maxsize=len(UNDER_TEST))
def _scores(fingerprint: tuple[int, str], factor: Factor) -> _Scores:
    """Every share's standing on one signal, for the newest session."""
    del fingerprint  # cache identity only
    scored = build_factor(_panel(), FactorSpec(factor, window=WINDOW), horizons=(1,))
    if scored.is_empty():
        return _Scores(None, {})
    newest = scored["event_time"].max()
    latest = scored.filter(pl.col("event_time") == newest).with_columns(
        ((pl.col("signal").rank("average") - 1) / pl.max_horizontal(pl.len() - 1, 1)).alias("beats")
    )
    return _Scores(
        latest["event_time"].dt.date()[0],
        dict(zip(map(InstrumentId, latest["instrument_id"]), latest["beats"], strict=True)),
    )


_scoring = Lock()


def _statuses() -> dict[Factor, str]:
    """How far each signal's question has got. Empty when the record is unreadable."""
    found: dict[Factor, str] = {}
    for question in recent_questions().questions:
        factor, _ = factor_for(question.statement)
        if factor is not None:
            found.setdefault(factor, question.status)
    return found


def signal_standings(name: InstrumentId) -> list[SignalStanding]:
    statuses = _statuses()
    rows = []
    for factor, (label, meaning) in UNDER_TEST.items():
        with _scoring:
            scores = _scores(_lake_fingerprint(), factor)
        beats = scores.beats.get(name)
        rows.append(
            SignalStanding(
                key=factor.value,
                label=label,
                meaning=meaning,
                beats=beats,
                ranked=len(scores.beats),
                session=scores.session,
                status=statuses.get(factor, ""),
                detail="" if beats is not None else _why_absent(factor),
            )
        )
    return rows


def _why_absent(factor: Factor) -> str:
    if factor is Factor.EARNINGS_SURPRISE:
        return "No profit per share from the last 90 days that can be compared with a year before."
    if factor is Factor.EARNINGS_YIELD:
        return "No recent profit per share on file. Banks file a form this does not read yet."
    return "Too little trading or history to measure."
