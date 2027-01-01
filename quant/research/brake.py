"""Shares that have just crashed, and what they did next -- MASTER_PLAN §5.4, §12.7.

The evening algorithm ranks on past return with the last few sessions left out.
A share that crashes inside them keeps its place, and because its holding is
now worth less than it should be, more of it is bought. A crash brake stops the
buying for as long as the ranking cannot see the fall.

Whether that helps is not obvious. Selling that takes days to finish would make
the brake worth having. A fall that was only a rush to the door is followed by a
bounce, and then the brake is what keeps the account out of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from quant.math.stats.overlap import overlapping_t_stat

__all__ = ["AfterFalls", "BrakeRule", "after_falls", "braked"]

#: A fall from 100 to 90 is a tenth, and is not quite one in binary.
ROUNDING = 1e-9


@dataclass(frozen=True)
class BrakeRule:
    """When a share is not to be bought."""

    #: The one-day fall that sets it, as a fraction of the price.
    fall: float
    #: How many of the share's sessions it lasts, the day of the fall included.
    sessions: int

    def __post_init__(self) -> None:
        if not 0 < self.fall < 1:
            raise ValueError("the fall must be between 0 and 1")
        if self.sessions < 1:
            raise ValueError("the brake must last at least one session")


@dataclass(frozen=True)
class AfterFalls:
    """Chosen shares with the brake on, against the other chosen shares."""

    #: Sessions with at least one of each, which are the only ones compared.
    sessions: int
    #: Braked shares on those sessions, added up.
    share_days: int
    #: Average return over the next day, less that of the others.
    excess: float
    t_stat: float


def braked(adjusted: pl.DataFrame, rule: BrakeRule) -> pl.DataFrame:
    """Every share and session with the brake on, as known that evening.

    Args:
        adjusted: Closing prices with splits taken out. A bonus issue read from
            raw prices would set the brake on a share that lost nothing.

    Returns:
        The rows of `adjusted` on which a share is not to be bought.
    """
    close = pl.col("close")
    fell = (close / close.shift(1).over("instrument_id") - 1) <= ROUNDING - rule.fall
    return (
        adjusted.sort(["instrument_id", "event_time"])
        .with_columns(fell.fill_null(False).cast(pl.Int8).alias("fell"))
        .filter(
            pl.col("fell")
            .rolling_max(window_size=rule.sessions, min_samples=1)
            .over("instrument_id")
            == 1
        )
        .drop("fell")
    )


def after_falls(chosen: pl.DataFrame, on: pl.DataFrame, rule: BrakeRule) -> AfterFalls | None:
    """What braked shares earned the next day, over the rest of the holding.

    Each session counts once, however many shares fell in it. Counting shares
    would let a few days on which the whole market fell decide the answer.

    Args:
        chosen: What the algorithm would hold each session, with `next_day`.
        on: `event_time` and `instrument_id` where the brake is on.

    Returns:
        None when there are too few sessions to compare.
    """
    keys = ["event_time", "instrument_id"]
    marked = (
        chosen.drop_nulls("next_day")
        .join(on.select(*keys, pl.lit(True).alias("on")), on=keys, how="left")
        .with_columns(pl.col("on").fill_null(False))
    )
    earned = pl.col("next_day")
    daily = (
        marked.group_by("event_time")
        .agg(
            earned.filter(pl.col("on")).mean().alias("fell"),
            earned.filter(~pl.col("on")).mean().alias("others"),
            pl.col("on").sum().alias("count"),
        )
        .drop_nulls(["fell", "others"])
        .sort("event_time")
    )
    if daily.height <= 1:
        return None
    excess = (daily["fell"] - daily["others"]).to_numpy()
    return AfterFalls(
        sessions=daily.height,
        share_days=int(daily["count"].sum()),
        excess=float(excess.mean()),
        # The same share is counted on each session its brake lasts.
        t_stat=overlapping_t_stat(excess, rule.sessions),
    )
