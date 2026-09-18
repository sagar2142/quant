"""Where the traded universe's weight actually sits — MASTER_PLAN §6, §8.

A cross-sectional book is only diversified if its names are. Concentration by
industry is the exposure that a position-size limit cannot see: ten names at
eight percent each is a well-behaved book by every per-name rule and a single
sector bet by every practical one.

**Counted over the traded universe, not the whole panel.** Most of the panel is
too illiquid to hold, and including it would report the classification of names
no strategy will ever buy.

**An unclassified name is reported as unclassified**, never folded into an
"other" bucket that reads as a real sector. The share of the book that cannot
be classified is itself a number worth seeing -- it bounds how much the rest of
this screen is allowed to claim.
"""

from __future__ import annotations

from pydantic import BaseModel

from apps.api.panel_source import DEFAULT_VENUE
from core.clock import as_decision_time, utc_now
from core.config import settings
from data.store.panel import PanelStore
from data.store.sectors import SectorStore
from data.universe.pit import UniverseBuilder, UniverseSpec

__all__ = ["SectorResponse", "SectorRow", "sector_breakdown"]


class SectorRow(BaseModel):
    industry: str
    names: int
    #: Share of the universe in this industry, by name count.
    share: float


class SectorResponse(BaseModel):
    """What the tradable universe is actually made of."""

    observed_at: str | None
    #: Share of the requested universe NSE classifies. A name delisted before
    #: the classification was observed appears in no constituent list, so
    #: coverage over history is missing exactly the names that failed — the
    #: direction that flatters, hence reported rather than assumed.
    coverage: float
    universe: int
    rows: list[SectorRow]
    note: str = ""


def sector_breakdown(top: int = 100, venue: str = DEFAULT_VENUE) -> SectorResponse:
    """The universe's industry composition.

    Nothing in this system knew what a company does until the classification
    was ingested; a book eleven-thirtieths in one industry looked, from every
    screen, like thirty independent positions.
    """
    from collections import Counter  # noqa: PLC0415

    # Present-tense by design: this screen describes the universe as it stands
    # now, so the newest classification is the right one. A dated read here
    # would be answering a question nobody asked.
    view = SectorStore(settings.lake).view()  # lint: allow-unbounded-read
    if not view.industries:
        return SectorResponse(
            observed_at=None,
            coverage=0.0,
            universe=0,
            rows=[],
            note="No classification ingested. Run: python -m apps.cli.ingest_sectors",
        )

    store = PanelStore(settings.lake, venue=venue)
    universe = UniverseBuilder(store).build(
        as_decision_time(utc_now()),
        UniverseSpec(top_n=top, min_sessions=20, lookback_days=60),
    )
    members = [str(m) for m in universe.members]
    if not members:
        return SectorResponse(
            observed_at=view.observed_at.isoformat() if view.observed_at else None,
            coverage=0.0,
            universe=0,
            rows=[],
            note="The universe is empty — ingest more sessions.",
        )

    counts = Counter(view.industry_of(m) or "unclassified" for m in members)
    return SectorResponse(
        observed_at=view.observed_at.isoformat() if view.observed_at else None,
        coverage=view.coverage(members),
        universe=len(members),
        rows=[
            SectorRow(industry=name, names=n, share=n / len(members))
            for name, n in counts.most_common()
        ],
    )
