"""What a human signed off, and when — MASTER_PLAN §40.

**A checkbox that is always empty stops being read.** The readiness checklist
printed a dozen attestations every run with an unticked box beside each, which
is the same output on the day you start and the day you go live. Nothing
recorded that any of them had been done, so nothing could show that one had
gone stale either.

This records them: who attested, when, and what they wrote. Three states
replace the one box — never attested, attested on a date, or attested and since
expired.

**Some attestations go stale and most do not.** "Kill switch tested this month"
is a claim about the last thirty-one days and means nothing older than that;
"legal advice obtained" does not expire on a timer. Only the ones whose wording
carries a period get one, because inventing an expiry for the others would
manufacture a red line nobody agreed to.

**Kept out of git.** These are claims about one operator and one deployment —
a tax position, a broker contract, a drawdown ladder — and they belong to the
machine they were made on, not to a public repository. The file path is printed
on every write so it can be backed up deliberately.

**Nothing here decides anything.** Recording an attestation does not unblock
live trading; the two-key gate (§21) is unmoved by it. This is a record, and
the point of a record is that it can be read back and disputed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from core.clock import utc_now

__all__ = [
    "DEFAULT_PATH",
    "Attestation",
    "AttestationStore",
    "slug_for",
]

#: Where the record lives. Beside the paper book's state, because it is the
#: same kind of thing: an operational record of this machine, not source.
DEFAULT_PATH = Path("paper") / "attestations.json"


def slug_for(title: str) -> str:
    """A stable key for an attestation's wording.

    Derived from the title rather than stored beside it, so the checklist stays
    the single place the wording lives. Reworded titles therefore read as new
    attestations, which is the honest outcome: an attestation to a sentence
    that has changed is an attestation to something else.
    """
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


@dataclass(frozen=True)
class Attestation:
    """One signed-off item."""

    slug: str
    operator: str
    note: str
    attested_at: datetime
    #: When it stops counting, for the items whose wording carries a period.
    #: `None` means it does not go stale on a timer.
    expires_at: datetime | None = None

    def is_current(self, at: datetime | None = None) -> bool:
        """Whether this still counts."""
        if self.expires_at is None:
            return True
        return (at or utc_now()) < self.expires_at

    def age_days(self, at: datetime | None = None) -> int:
        return ((at or utc_now()) - self.attested_at).days

    def describe(self, at: datetime | None = None) -> str:
        """One line, as the checklist prints it."""
        when = self.attested_at.date().isoformat()
        who = self.operator or "unnamed operator"
        if self.is_current(at):
            return f"{who}, {when}"
        overdue = ((at or utc_now()) - self.expires_at).days if self.expires_at else 0
        return f"{who}, {when} — EXPIRED {overdue} day(s) ago"


class AttestationStore:
    """The record on disk. One JSON object, keyed by slug."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else DEFAULT_PATH

    def _read(self) -> dict[str, dict[str, str]]:
        if not self.path.exists():
            return {}
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A corrupt record reads as no record. It must never read as an
            # attestation that was never made -- the direction of that failure
            # is the whole reason this file exists.
            return {}
        return loaded if isinstance(loaded, dict) else {}

    def records(self) -> dict[str, Attestation]:
        """Every recorded attestation, keyed by slug."""
        found: dict[str, Attestation] = {}
        for slug, row in self._read().items():
            if not isinstance(row, dict) or "attested_at" not in row:
                continue
            try:
                attested = datetime.fromisoformat(str(row["attested_at"]))
            except ValueError:
                continue
            expires_raw = row.get("expires_at")
            expires: datetime | None = None
            if expires_raw:
                try:
                    expires = datetime.fromisoformat(str(expires_raw))
                except ValueError:
                    expires = None
            found[slug] = Attestation(
                slug=slug,
                operator=str(row.get("operator", "")),
                note=str(row.get("note", "")),
                attested_at=attested,
                expires_at=expires,
            )
        return found

    def get(self, slug: str) -> Attestation | None:
        return self.records().get(slug)

    def record(
        self,
        slug: str,
        operator: str,
        note: str = "",
        valid_days: int | None = None,
    ) -> Attestation:
        """Write one attestation, replacing any earlier one for the same slug.

        Args:
            slug: The item, from `slug_for`.
            operator: Who is attesting. Required — an unsigned attestation is
                a note, and the point of this record is that someone said it.
            note: What they want the record to carry.
            valid_days: How long it counts for, where the wording carries a
                period. `None` means it does not expire on a timer.

        Raises:
            ValueError: if no operator is given.
        """
        if not operator.strip():
            raise ValueError(
                "an attestation needs an operator: it is a record of who said "
                "this, and an unsigned one cannot be disputed later"
            )
        now = utc_now()
        rows = self._read()
        rows[slug] = {
            "operator": operator.strip(),
            "note": note.strip(),
            "attested_at": now.isoformat(),
        }
        if valid_days is not None:
            rows[slug]["expires_at"] = (now + timedelta(days=valid_days)).isoformat()

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
        recorded = self.get(slug)
        assert recorded is not None
        return recorded

    def withdraw(self, slug: str) -> bool:
        """Remove an attestation. Returns whether there was one.

        Withdrawing is a supported act, not an edge case: an attestation that
        turned out to be wrong should be removable without editing JSON by
        hand, and removing it must leave the checklist showing the item as
        never attested rather than as still signed.
        """
        rows = self._read()
        if slug not in rows:
            return False
        del rows[slug]
        self.path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
        return True
