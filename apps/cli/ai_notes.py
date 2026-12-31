"""What the AI said about each evening's choices, kept -- MASTER_PLAN §20.

One line per check in the folder of the account that listens to it. What was
said has to be on record before anybody knows how it turned out, or there is no
telling later whether it helped. A check that only worked on a later attempt can
follow that account's trades; `asked_at` says when it was made.

**A check that failed is written down too.** An evening with no opinion and an
evening with no objections are different findings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from ai.review import Review, View
from apps.cli.ingest_holidays import expected_sessions
from core.clock import utc_now
from core.config import settings
from core.instruments import InstrumentId
from trading.paper.logs import append_row, read_rows

__all__ = ["AI_BOOK", "Note", "NoteShare", "keep_note", "newest_note", "note_for", "too_late"]

#: The account that listens, beneath the main one.
AI_BOOK = "ai"

NOTES_FILE = "ai_notes.ndjson"


class NoteShare(BaseModel):
    instrument_id: str
    symbol: str
    rank: int
    view: View
    reason: str
    source: str


class Note(BaseModel):
    #: The close the choices were made on.
    session: date
    asked_at: datetime
    model: str
    summary: str = ""
    shares: list[NoteShare] = []
    searches: int = 0
    #: Why there is no opinion. Empty when there is one.
    problem: str = ""

    @property
    def checked(self) -> bool:
        return not self.problem

    @property
    def avoided(self) -> frozenset[InstrumentId]:
        return frozenset(InstrumentId(s.instrument_id) for s in self.shares if s.view == "avoid")


@dataclass(frozen=True)
class Asked:
    """The choices that were put to it, so an answer can be tied back to them."""

    session: date
    model: str
    #: Symbol to identifier, strongest first.
    chosen: dict[str, InstrumentId] = field(default_factory=dict)


def keep_note(folder: Path, asked: Asked, outcome: Review | str, searches: int = 0) -> Note:
    """Write one check down. `outcome` is the reason when there was no answer."""
    note = Note(session=asked.session, asked_at=utc_now(), model=asked.model, searches=searches)
    if isinstance(outcome, str):
        note.problem = outcome
    else:
        said = {share.symbol: share for share in outcome.shares}
        note.summary = outcome.summary
        note.shares = [
            NoteShare(
                instrument_id=str(name),
                rank=rank,
                **said[symbol].model_dump(),
            )
            for rank, (symbol, name) in enumerate(asked.chosen.items(), start=1)
        ]
    append_row(folder / NOTES_FILE, note.model_dump(mode="json"))
    return note


def too_late(session: date, moment: datetime) -> bool:
    """Whether the market has opened again since these choices were made.

    From then on the news includes what happened next. The laptop once slept two
    days between choosing and asking, and an answer given then would have let
    the account that listens trade on the day before with it.
    """
    calendar = expected_sessions(settings.lake)
    opens, _ = calendar.session_bounds(calendar.next_session(session))
    return moment >= opens


def _notes(folder: Path) -> list[Note]:
    notes = []
    for row in read_rows(folder / NOTES_FILE):
        try:
            notes.append(Note.model_validate(row))
        except ValidationError:
            # A line from another version. The rest of the record still reads.
            continue
    return notes


def newest_note(folder: Path) -> Note | None:
    return next(reversed(_notes(folder)), None)


def note_for(folder: Path, session: date) -> Note | None:
    """The check made on this session's choices. One that worked, if any did."""
    made = [note for note in _notes(folder) if note.session == session]
    worked = [note for note in made if note.checked]
    return next(reversed(worked or made), None)
