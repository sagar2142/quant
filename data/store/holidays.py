"""Declared exchange holidays, kept between runs -- MASTER_PLAN §13.4."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

__all__ = ["HolidayStore"]


class HolidayStore:
    """``<root>/holidays/NSE.json``."""

    def __init__(self, root: Path) -> None:
        self.path = Path(root) / "holidays" / "NSE.json"

    def days(self) -> frozenset[date]:
        """What is held. Empty when there is no list, or it cannot be read.

        Empty is the safe answer: with no holidays every weekday is expected,
        and the worst that follows is a notice nobody needed.
        """
        try:
            return frozenset(date.fromisoformat(d) for d in json.loads(self.path.read_bytes()))
        except (OSError, ValueError, TypeError):
            return frozenset()

    def write(self, declared: frozenset[date]) -> None:
        """Replace the years `declared` covers and keep the others.

        NSE lists one year at a time and corrects it, so the reply is the whole
        truth about its own year and says nothing about the last one.
        """
        years = {d.year for d in declared}
        kept = {d for d in self.days() if d.year not in years}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".tmp")
        partial.write_text(
            json.dumps([d.isoformat() for d in sorted(kept | declared)], indent=0),
            encoding="utf-8",
        )
        partial.replace(self.path)
