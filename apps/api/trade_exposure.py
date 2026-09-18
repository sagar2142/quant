"""What the book is already exposed to — MASTER_PLAN §8.

The cluster tag and the per-industry exposure the risk engine checks a new
order against. Both order paths need it, equity and options alike, so it sits
where neither has to import the other.

**An unclassified name is its own cluster, not a shared one.** Folding every
unknown industry into a single bucket would make ten unrelated names look like
one concentrated sector bet -- and the limit would then block a perfectly
diversified book while letting a real concentration through under a label the
classification happened to be missing.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from core.config import settings
from core.instruments import InstrumentId

if TYPE_CHECKING:  # pragma: no cover - types only
    from data.store.sectors import SectorView

#: check compared against nothing.
UNCLASSIFIED = "industry:unclassified"

#: other in a breach message.
INDUSTRY_PREFIX = "industry:"


__all__ = ["INDUSTRY_PREFIX", "UNCLASSIFIED", "cluster_for", "sector_exposure"]


def sector_exposure(
    positions: dict[InstrumentId, Decimal],
) -> tuple[dict[str, Decimal], SectorView]:
    """Signed notional per industry, and the classification used.

    **This is what makes the concentration limit mean anything on a manual
    order.** `ProposedOrder.cluster` defaulted to the empty string, so
    `_cluster_check` compared the order against a group that was always empty
    and passed every time — a limit that cannot fail is not a limit. Correlation
    clustering is the better answer where there is history to cluster over
    (`quant.analytics.clusters` argues why, and it is right), but a hand-entered
    order arrives without one and an industry is a real group rather than no
    group at all.

    Present-tense, so the classification carries no look-ahead: the book is
    valued as it stands and the labels were observed at or before now.
    """
    from data.store.sectors import SectorStore  # noqa: PLC0415 - optional at import

    view = SectorStore(settings.lake).view()  # lint: allow-unbounded-read
    groups: dict[str, Decimal] = {}
    for instrument_id, notional in positions.items():
        found = view.industry_of(str(instrument_id))
        industry = f"{INDUSTRY_PREFIX}{found}" if found else UNCLASSIFIED
        groups[industry] = groups.get(industry, Decimal(0)) + notional
    return groups, view


def cluster_for(instrument_id: InstrumentId) -> str:
    """The group a hand-entered order belongs to."""
    from data.store.sectors import SectorStore  # noqa: PLC0415

    # A hand-entered order is being placed now, against today's labels.
    view = SectorStore(settings.lake).view()  # lint: allow-unbounded-read
    found = view.industry_of(str(instrument_id))
    return f"{INDUSTRY_PREFIX}{found}" if found else UNCLASSIFIED
