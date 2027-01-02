"""The account the final test of an idea is run on -- MASTER_PLAN §5.4, §12.7.

Ten lakh rupees, the 200 most traded shares as the list stood each evening, the
best-scored fifth of them in equal amounts, chosen again every 21 sessions.
What it earns is counted against the average of the same list.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal

import numpy as np
import numpy.typing as npt
import polars as pl

from apps.cli.panels import Panel
from apps.cli.runs import build_market, factor_scores
from data.universe.moving import MovingList
from engine.backtest import BacktestConfig, BacktestEngine, Shown
from quant.math.metrics.performance import returns_from_equity
from quant.research.factors import Factor
from quant.research.relative import average_of_list
from quant.strategies.top_scores import TopScores

__all__ = ["CASH", "CHOICES", "EVERY", "TOP", "Stretch", "first_evening", "run_top_scores"]
__all__ += ["scores_by_share", "stretch"]

#: The question was registered with these. Changing one asks another question.
CHOICES = 200
TOP = Decimal("0.2")
EVERY = 21
CASH = Decimal(1_000_000)

#: The account starts once this much of the list has a score. Before the first
#: year-ago figures were filed there was nothing to choose by.
ENOUGH_SCORED = 0.5

#: Session 0 is there for the engine, the decision is on the evening of 1 and the
#: shares are bought on the morning of 2. The first whole day held ends on 3.
FIRST_FULL_DAY = 2

FloatArray = npt.NDArray[np.float64]


def scores_by_share(panel: Panel, factor: Factor) -> pl.DataFrame:
    """`event_time`, `instrument_id`, `signal`, with each share's own identity.

    Filings are matched under the identifier a share had at the time, and the
    market is run under the one it has now.
    """
    names = panel.history.select("event_time", "symbol", "instrument_id")
    return (
        factor_scores(panel, factor, 0)
        .join(names, on=["event_time", "symbol"], how="inner")
        .select("event_time", "instrument_id", "signal")
        .sort("event_time", "instrument_id")
    )


def first_evening(panel: Panel, scores: pl.DataFrame) -> datetime:
    """The first evening on which at least half the list has a score."""
    members = panel.shown.members
    assert members is not None, "the list moves"
    by_day = scores.group_by("event_time", maintain_order=True).agg("instrument_id")
    evening: datetime
    for evening, names in by_day.sort("event_time").iter_rows():
        offered = members.at(evening)
        if offered and len(set(offered) & set(names)) >= ENOUGH_SCORED * len(offered):
            return evening
    raise ValueError("never were half the shares on the list scored")


@dataclass(frozen=True)
class Stretch:
    """One unbroken run of sessions, and the average to beat in it."""

    #: Starts one session before the first decision, which the engine needs.
    panel: Panel
    prices: pl.DataFrame
    sessions: tuple[datetime, ...]

    def average(self, members: MovingList | None = None) -> FloatArray:
        """The list's daily return, from the first day the account was in shares.

        The account decides in the evening and buys the next morning. Counting
        the average from that evening would credit it with a night nobody could
        have held: the market opened 3% up on the first morning this was tried.
        """
        listed = members or self.panel.shown.members
        assert listed is not None, "the list moves"
        return average_of_list(self.prices, listed, self.sessions[FIRST_FULL_DAY:])

    def gain(self, returns: Sequence[float] | FloatArray, average: FloatArray) -> FloatArray:
        """What an account earned above the average, day by day."""
        earned = np.asarray(returns, dtype=np.float64)[FIRST_FULL_DAY:]
        if earned.size != average.size:
            raise ValueError(f"{earned.size} returns against {average.size} days")
        return earned - average


def stretch(panel: Panel, evening: datetime, until: date | None = None) -> Stretch:
    """The market from the first decision on `evening`, to the end or `until`."""
    day = pl.col("event_time").dt.date()
    history = panel.history if until is None else panel.history.filter(day <= until)
    every = history["event_time"].unique().sort()
    sessions = every.filter(every >= every.filter(every < evening).max())
    return Stretch(
        panel=replace(
            panel,
            history=history.filter(pl.col("event_time") >= sessions[0]),
            # The strategy reads scores and the list, so the second set of
            # prices would only be carried to every worker and not looked at.
            shown=Shown(prices=None, members=panel.shown.members),
        ),
        prices=panel.signals.select("event_time", "instrument_id", "close"),
        sessions=tuple(sessions.to_list()),
    )


def run_top_scores(
    panel: Panel, scores: pl.DataFrame, top: Decimal = TOP, cost: Decimal = Decimal(1)
) -> FloatArray:
    """The account's daily returns, after costs."""
    engine = BacktestEngine(
        strategy=TopScores(scores, top_fraction=top),
        market=build_market(panel, cost),
        config=BacktestConfig(initial_cash=CASH, rebalance_every=EVERY),
    )
    result = engine.run(panel.history, universe=panel.universe, shown=panel.shown)
    return returns_from_equity(result.equity_curve["equity"].to_list())
