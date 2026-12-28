"""Membership on every session at once -- MASTER_PLAN §M2 gate.

`UniverseBuilder` answers "who was in the list on this day" by reading the
store. A study needs that answer for sixteen hundred days, and the shortcut of
asking once, at the end, and using it throughout is the survivorship bias the
builder exists to prevent: it trades 2019 with the shares that 2025 went on to
like.

The rules are the builder's own, applied to a panel already in memory. A test
holds the two to the same answer.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import polars as pl

from data.universe.pit import UniverseSpec

__all__ = ["members_by_session"]


def members_by_session(panel: pl.DataFrame, spec: UniverseSpec) -> pl.DataFrame:
    """The members of each session that also traded in it.

    Uses rows up to and including the session itself, so this is the list as it
    stands in the evening, once that day's file is published. Membership is
    measured over a trailing window, so a share that stopped trading yesterday
    still qualifies today; it is left out here because nobody can buy it.

    Args:
        panel: Prices and volumes as traded. Prices adjusted for later splits
            would move old shares under the price floor using later knowledge.

    Returns:
        `event_time` and `instrument_id`, one row per member per session.
    """
    if panel.is_empty():
        return panel.select("event_time", "instrument_id")
    sessions = panel["event_time"].unique().sort()
    names = panel["instrument_id"].unique().sort()
    rows = panel.select(
        (pl.col("event_time").rank("dense") - 1).alias("t"),
        (pl.col("instrument_id").rank("dense") - 1).alias("n"),
        pl.col("close"),
        (pl.col("close") * pl.col("volume")).alias("value"),
    )
    at = (rows["t"].to_numpy(), rows["n"].to_numpy())
    # Absent is infinite, so that sorting a window puts the gaps last.
    value = np.full((sessions.len(), names.len()), np.inf)
    close = np.full_like(value, np.nan)
    value[at] = rows["value"].to_numpy()
    close[at] = rows["close"].to_numpy()

    last_close = np.zeros(names.len())
    days: list[npt.NDArray[np.intp]] = []
    members: list[npt.NDArray[np.intp]] = []
    for t in range(sessions.len()):
        traded = np.isfinite(value[t])
        last_close[traded] = close[t][traded]
        window = value[max(0, t - spec.lookback_days + 1) : t + 1]
        chosen = _most_traded(window, last_close, spec)
        chosen = chosen[traded[chosen]]
        days.append(np.full(chosen.size, t))
        members.append(chosen)
    return pl.DataFrame(
        {
            "event_time": sessions.gather(np.concatenate(days)),
            "instrument_id": names.gather(np.concatenate(members)),
        }
    )


def _most_traded(
    window: npt.NDArray[np.float64], last_close: npt.NDArray[np.float64], spec: UniverseSpec
) -> npt.NDArray[np.intp]:
    """Columns that pass the filters, most traded first, ties in name order."""
    seen = np.isfinite(window).sum(axis=0)
    able = np.flatnonzero((seen >= spec.min_sessions) & (last_close >= spec.min_price))
    ordered = np.sort(window[:, able], axis=0)
    column = np.arange(able.size)
    middle = (ordered[(seen[able] - 1) // 2, column] + ordered[seen[able] // 2, column]) / 2
    large = middle >= spec.min_median_value
    ranked: npt.NDArray[np.intp] = able[large][np.argsort(-middle[large], kind="stable")]
    return ranked[: spec.top_n]
