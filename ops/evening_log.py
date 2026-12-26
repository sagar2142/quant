"""What the evening runs did, read back from their log -- MASTER_PLAN §13.4.

`ops/deploy/daily_task.ps1` appends one stamped line per step to
``logs/daily.log`` and indents everything a command printed. The answer to "did
it run, and how far did it get" was in that file and nowhere else, which made it
a question only somebody with a text editor could ask.

**A run with no ending is reported as unfinished, not as failed.** The laptop
going to sleep part way leaves a start line and silence. That is a different
fault from an exchange refusing a file, and it has a different fix.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

__all__ = ["EveningRun", "Step", "parse_runs", "read_runs"]

STAMPED = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)  (\w+)\s+(.*)$")

#: The step a run cannot be called finished without. Everything after it is a
#: measurement of the cycle rather than part of it.
DECISIVE_STEP = "simulation cycle"

#: How the script's own words read as a step's outcome.
OUTCOMES = {"ok": "ok", "FAILED": "failed", "HALTED": "halted"}


@dataclass
class Step:
    name: str
    outcome: str = "unfinished"


@dataclass
class EveningRun:
    """One attempt at the evening job."""

    started: datetime
    #: "evening" or "catch-up", or "run" in a log written before the script said
    #: which it was.
    kind: str
    last_line: datetime
    steps: list[Step] = field(default_factory=list)
    #: The line that ended it, when something did.
    problem: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> str:
        """ "ok", "failed", "halted" or "unfinished"."""
        found = {step.outcome for step in self.steps}
        for word in ("halted", "failed"):
            if word in found:
                return word
        done = any(s.name == DECISIVE_STEP and s.outcome == "ok" for s in self.steps)
        return "ok" if done and "unfinished" not in found else "unfinished"

    def take(self, word: str, text: str) -> None:
        """Fold one stamped line into the run."""
        if word == "start":
            self.steps.append(Step(text))
        elif word == "WARN":
            self.warnings.append(text)
        elif word in OUTCOMES:
            if not self.steps:
                self.steps.append(Step("start"))
            self.steps[-1].outcome = OUTCOMES[word]
            if word != "ok":
                self.problem = text


def _announced(text: str) -> str | None:
    if text.startswith("evening run"):
        return "evening"
    return "catch-up" if text.startswith("catch-up") else None


def parse_runs(lines: Iterable[str]) -> list[EveningRun]:
    """Every run the log still holds, oldest first."""
    runs: list[EveningRun] = []
    for line in lines:
        found = STAMPED.match(line.rstrip())
        if found is None:
            continue
        # Written by the machine this runs on, in its own zone.
        at = datetime.strptime(found[1], "%Y-%m-%d %H:%M:%S").astimezone()
        word, text = found[2], found[3]
        if word == "skipped":
            continue
        kind = _announced(text) if word == "start" else None
        if kind is not None:
            runs.append(EveningRun(at, kind, at))
            continue
        # Logs from before the script announced a run open with the ingest.
        fresh = not runs or any(step.name == "ingest" for step in runs[-1].steps)
        if word == "start" and text == "ingest" and fresh:
            runs.append(EveningRun(at, "run", at))
        if not runs:
            continue
        runs[-1].last_line = at
        runs[-1].take(word, text)
    return runs


def read_runs(path: Path, limit: int = 14) -> list[EveningRun]:
    """The most recent runs, newest first. Empty when nothing has run here."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_runs(text.splitlines())[-limit:][::-1]
