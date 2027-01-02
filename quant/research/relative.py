"""Measuring an account against the shares it chose from -- MASTER_PLAN §5.4.

An account that is always in shares falls when shares fall. Judged on its own
it is judged mostly on the market: nine accounts picked at random from the 200
most traded shares, over the years these questions use, all failed a check that
no fall may pass 30%. What the choosing added is the account's return less the
average of the list it chose from.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import numpy.typing as npt
import polars as pl

from data.universe.moving import MovingList

__all__ = ["average_of_list", "dealt"]


def average_of_list(
    prices: pl.DataFrame, members: MovingList, sessions: Sequence[datetime]
) -> npt.NDArray[np.float64]:
    """Daily return of owning every share on the list in equal amounts.

    Args:
        prices: `event_time`, `instrument_id`, `close`, with splits taken out.
        members: The list as it stood at any moment.
        sessions: Ascending. The result has one value fewer.

    Each day's return is that of the list known the evening before, which is the
    one an account deciding then had to choose from. It pays no costs, so an
    account has to earn its own back before it counts as ahead. A share that did
    not trade counts as unchanged.
    """
    names = pl.Series("instrument_id", sorted(members.everyone), dtype=pl.String)
    days = pl.Series("event_time", list(sessions), dtype=prices["event_time"].dtype)
    rows = prices.filter(
        pl.col("instrument_id").is_in(names.implode()) & pl.col("event_time").is_in(days.implode())
    )
    close = np.full((days.len(), names.len()), np.nan)
    close[
        days.search_sorted(rows["event_time"]).to_numpy(),
        names.search_sorted(rows["instrument_id"]).to_numpy(),
    ] = rows["close"].to_numpy()
    for t in range(1, days.len()):
        gone = np.isnan(close[t])
        close[t][gone] = close[t - 1][gone]
    moves = close[1:] / close[:-1] - 1

    place = {name: i for i, name in enumerate(names.to_list())}
    average = np.zeros(moves.shape[0])
    for t, evening in enumerate(sessions[:-1]):
        held = moves[t][[place[name] for name in members.at(evening)]]
        held = held[np.isfinite(held)]
        average[t] = held.mean() if held.size else 0.0
    return average


def dealt(scores: pl.DataFrame, seed: int) -> pl.DataFrame:
    """The same scores handed out at random among the same filings.

    A fair comparison trades as rarely as the real thing. Each filing keeps the
    days on which it counted and gets another filing's score, so the same shares
    are scored on the same days and only the skill is gone.
    """
    cards = scores.select("instrument_id", "signal").unique().sort("instrument_id", "signal")
    shuffled = np.random.default_rng(seed).permutation(cards["signal"].to_numpy())
    return (
        scores.join(
            cards.with_columns(pl.Series("_dealt", shuffled)),
            on=["instrument_id", "signal"],
            how="left",
        )
        .with_columns(pl.col("_dealt").alias("signal"))
        .drop("_dealt")
    )
