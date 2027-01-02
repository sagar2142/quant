"""One company, one line of prices -- MASTER_PLAN §9.

Two things break a share's history without anything happening to its holder.

**A split, bonus or demerger** moves the price and the number of shares
together. Read raw, a 1:1 bonus is a fifty percent loss.

**A change of face value gives the share a new identifier.** Of the shares
trading over ten crore a day, 133 were re-identified between 2019 and the end
of 2026, every one from one session to the next. Followed by identifier, the
old share stops trading and a stranger with no past appears: the holding can
never be sold, and the company cannot be ranked for three months.

So a panel is prepared once and read two ways. `traded` is what an order pays
and `adjusted` is what a signal reads. Every rule that decides on the ratio of
two prices is given the second, and every rupee is counted on the first with
the share counts changed by `splits`.

**Nothing later is learned from `adjusted`.** A split scales all of a company's
earlier prices by one number, which cancels in any ratio of two of them. A rule
that compares a price with a fixed number of rupees has to read `traded`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

import polars as pl

from core.instruments import InstrumentId
from data.corpactions.actions import ActionType, CorporateAction, CorporateActionBook
from data.corpactions.inferred import inferred_split_factors

__all__ = ["Continuity", "follow_companies"]

#: Decimal places kept in a ratio of new shares to old. One third of a third
#: does not survive a round trip through binary, and a holding of 300 shares
#: must become 900 and not 899.9999.
RATIO_PLACES = 6

#: Below this the factor either side of a row is the same factor.
UNCHANGED = 1e-9

PRICES = ("open", "high", "low", "close")


@dataclass(frozen=True)
class Continuity:
    """A panel in which a company stays itself."""

    #: Prices and volumes as they were, under the identifier in use now.
    #: `listed_as` keeps the one in use then, which company filings are under.
    traded: pl.DataFrame
    #: The same rows with splits taken out.
    adjusted: pl.DataFrame
    #: New shares per old, dated to the first session at the new price.
    splits: CorporateActionBook
    #: Earlier identifier to the one in use now. Only those that changed.
    now_called: dict[InstrumentId, InstrumentId]


def follow_companies(panel: pl.DataFrame, keep_factor: bool = False) -> Continuity:
    """Join each company's history across splits and changes of identifier.

    Args:
        panel: Prices as traded, with `symbol` and `instrument_id`.
        keep_factor: Leave `split_factor` on `adjusted`. Anything per share that
            is joined on afterwards needs it to be put on the same basis.
    """
    if panel.is_empty():
        return Continuity(panel, panel, CorporateActionBook([]), {})

    names = _identifiers_in_use(panel)
    # Kept if it is there: a panel prepared twice must not forget the first.
    known = "listed_as" if "listed_as" in panel.columns else "instrument_id"
    traded = panel.with_columns(
        pl.col("instrument_id").replace(names), pl.col(known).alias("listed_as")
    ).sort(["instrument_id", "event_time"])

    # The detector follows whatever `symbol` holds. A company that renames
    # itself keeps its identifier, so that is the better thing to follow.
    framed = inferred_split_factors(
        traded.with_columns(pl.col("instrument_id").alias("symbol")), already_sorted=True
    )
    factor = framed["split_factor"]
    adjusted = traded.with_columns(
        *[(pl.col(c) * factor).alias(c) for c in PRICES if c in traded.columns],
        (pl.col("volume") / factor).alias("volume"),
        *([factor] if keep_factor else []),
    )
    return Continuity(
        traded=traded,
        adjusted=adjusted,
        splits=_splits(framed),
        now_called={InstrumentId(old): InstrumentId(new) for old, new in names.items()},
    )


def _splits(framed: pl.DataFrame) -> CorporateActionBook:
    """The sessions on which the factor moves, as share-count changes."""
    step = pl.col("split_factor").shift(1).over("instrument_id") / pl.col("split_factor")
    moved = (
        framed.select("event_time", "instrument_id", step.alias("step"))
        .filter((pl.col("step") - 1).abs() > UNCHANGED)
        .sort(["event_time", "instrument_id"])
    )
    found: list[CorporateAction] = []
    for day, name, price_step in moved.iter_rows():
        assert isinstance(day, datetime)
        found.append(
            CorporateAction(
                instrument_id=InstrumentId(name),
                action_type=ActionType.SPLIT,
                ex_date=day,
                ratio=Decimal(str(round(1 / price_step, RATIO_PLACES))),
                note="read from the opening price",
            )
        )
    return CorporateActionBook(found)


def _identifiers_in_use(panel: pl.DataFrame) -> dict[str, str]:
    """Every superseded identifier, and the one its company trades under now.

    A symbol that passes from one identifier to another joins the two. The name
    kept is the one traded most recently, which tells a rule nothing: names are
    compared with each other only to break ties.
    """
    handed_over = (
        panel.select("symbol", "event_time", "instrument_id")
        .sort(["symbol", "event_time"])
        .with_columns(pl.col("instrument_id").shift(1).over("symbol").alias("before"))
        .filter(pl.col("before") != pl.col("instrument_id"))
        .select("before", "instrument_id")
        .unique()
    )
    if handed_over.is_empty():
        return {}

    group: dict[str, set[str]] = {}
    for before, after in handed_over.sort(["before", "instrument_id"]).iter_rows():
        together = group.get(before, {before}) | group.get(after, {after})
        for name in together:
            group[name] = together

    rows = panel.select("event_time", "instrument_id").filter(
        pl.col("instrument_id").is_in(list(group))
    )
    last = dict(rows.group_by("instrument_id").agg(pl.col("event_time").max()).iter_rows())
    names = {name: max(both, key=lambda n: (last[n], n)) for name, both in group.items()}

    # Two of them trading on one day are two companies, whatever the symbol says.
    joined = rows.with_columns(pl.col("instrument_id").replace(names))
    apart = set(joined.filter(joined.is_duplicated())["instrument_id"])
    return {old: new for old, new in names.items() if old != new and new not in apart}
