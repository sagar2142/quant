"""Does the evening algorithm's ranking pick better shares? -- MASTER_PLAN §5.4, §6.

The algorithm ranks a list of the most-traded shares by past return, holds the
top part of it in equal amounts and decides again every evening. Two things are
measured, because either alone can mislead:

    the ranking   do shares placed higher go on to do better than those below?
    the holding   does the part actually held beat simply owning the whole
                  list, after paying for the changes?

**The list is given, one per session.** Choosing it here, once, from the last
session would hand every earlier year the shares that later became popular.

**A share that disappears is not dropped.** One that is delisted or suspended
has no price three weeks on, and leaving it out would quietly remove some of
the worst outcomes. It is carried at the last price it had, and counted.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import polars as pl

from data.corpactions.inferred import adjust_for_inferred_splits
from quant.math.stats.overlap import overlapping_t_stat
from quant.research.ic import TRADING_DAYS

__all__ = ["HeldBook", "RankingRule", "held_book", "mark_held", "score_ranking"]


@dataclass(frozen=True)
class RankingRule:
    """What the algorithm ranks on, and how much of the ranking it holds."""

    lookback: int
    skip: int
    top_fraction: float

    def __post_init__(self) -> None:
        if not 0 <= self.skip < self.lookback:
            raise ValueError("the days left out must be fewer than the days looked back")
        if not 0 < self.top_fraction <= 1:
            raise ValueError("the part held must be above 0 and at most 1")


@dataclass(frozen=True)
class HeldBook:
    """The part held against the whole list, one session at a time."""

    sessions: int
    #: Average number of shares held.
    names: float
    #: Yearly return above the list's own average, before and after costs.
    gross_excess: float
    net_excess: float
    #: Of the net figure.
    t_stat: float
    #: Share of the holding swapped for something else each session.
    replaced: float
    #: Holdings that had no later price to be sold at.
    vanished: int


def score_ranking(
    history: pl.DataFrame, members: pl.DataFrame, rule: RankingRule, horizons: tuple[int, ...]
) -> pl.DataFrame:
    """Each member's ranking score per session, and what it went on to return.

    Returns:
        `event_time`, `instrument_id`, `symbol`, `signal`, `fwd_<h>` and
        `next_day`, the return from the next session's open to the one after,
        which is what a share chosen this evening earns before the next choice.
        Returns the sample is too short to know are null.
    """
    sessions = history["event_time"].n_unique()
    frame = adjust_for_inferred_splits(
        history.sort(["symbol", "event_time"]), already_sorted=True
    ).with_columns((pl.col("event_time").rank("dense") - 1).alias("t"))

    # By symbol: a share whose face value is split gets a new identifier and
    # keeps its symbol, and its holder keeps the company.
    close, opened = pl.col("close"), pl.col("open")
    last = close.last().over("symbol")
    entry = opened.shift(-1).over("symbol")
    leave = opened.shift(-2).over("symbol")
    frame = frame.with_columns(
        *[
            pl.when(pl.col("t") < sessions - h)
            .then(pl.coalesce(close.shift(-h).over("symbol"), last) / close - 1)
            .alias(f"fwd_{h}")
            for h in horizons
        ],
        pl.when(pl.col("t") < sessions - 2)
        .then((leave / entry - 1).fill_null(0.0))
        .alias("next_day"),
        (leave.is_null() & (pl.col("t") < sessions - 2)).alias("vanished"),
    )

    # By identifier: that is what the algorithm looks a share up by, so a new
    # one has no past to be ranked on until it has traded long enough.
    frame = frame.sort(["instrument_id", "event_time"]).with_columns(
        (
            close.shift(rule.skip).over("instrument_id")
            / close.shift(rule.lookback - 1).over("instrument_id")
            - 1
        ).alias("signal")
    )
    return (
        frame.join(members, on=["event_time", "instrument_id"], how="semi")
        .filter(pl.col("signal").is_finite())
        .select(
            "event_time",
            "instrument_id",
            "symbol",
            "signal",
            *[f"fwd_{h}" for h in horizons],
            "next_day",
            "vanished",
        )
        .sort(["event_time", "instrument_id"])
    )


def mark_held(scored: pl.DataFrame, rule: RankingRule) -> pl.DataFrame:
    """`scored` with a `held` column: whether the algorithm would hold the share.

    The newest sessions are left out, where what happened next is not known.
    """
    return (
        scored.drop_nulls("next_day")
        .sort(["event_time", "signal", "instrument_id"], descending=[False, True, False])
        .with_columns(
            pl.int_range(pl.len()).over("event_time").alias("place"),
            (pl.len().over("event_time") * rule.top_fraction)
            .floor()
            .clip(lower_bound=1)
            .alias("places"),
        )
        .with_columns((pl.col("place") < pl.col("places")).alias("held"))
    )


def held_book(scored: pl.DataFrame, rule: RankingRule, round_trip: float) -> HeldBook | None:
    """What holding the top of the ranking earned over holding the list.

    Every share swapped out and in pays one round trip on its part of the
    account. The list pays nothing, which favours it.

    Returns:
        None when there are too few sessions to compare.
    """
    placed = mark_held(scored, rule)
    held = placed.filter("held")
    if held["event_time"].n_unique() <= 1:
        return None

    chosen = held.group_by("event_time", maintain_order=True).agg("instrument_id")
    kept = [set(names) for names in chosen["instrument_id"].to_list()]
    new = [len(now - before) / len(now) for before, now in pairwise(kept)]
    # The first purchase is one every holder makes, the list's included.
    swapped = np.array([0.0, *new])

    daily = placed.group_by("event_time", maintain_order=True).agg(
        pl.col("next_day").filter("held").mean().alias("top"),
        pl.col("next_day").mean().alias("all"),
    )
    gross = (daily["top"] - daily["all"]).to_numpy()
    net = gross - swapped * round_trip
    return HeldBook(
        sessions=daily.height,
        names=held.height / daily.height,
        gross_excess=float(gross.mean()) * TRADING_DAYS,
        net_excess=float(net.mean()) * TRADING_DAYS,
        t_stat=overlapping_t_stat(net, 1),
        replaced=float(swapped.mean()),
        vanished=int(held["vanished"].sum()),
    )
