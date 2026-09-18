"""Cutting the panel into the slices a backtest walks — MASTER_PLAN §4.

Shape, not semantics. These take one long frame and produce the per-session
views the engine steps through, and they exist apart from the engine because
they are the part with no notion of a portfolio, a fill or a cost: given the
same frame they return the same slices, which makes them testable without
building an engine at all.

**`_visible_prefix` is where look-ahead would enter.** A strategy is handed the
history up to and including the bar it decides on, never past it, and that
boundary is drawn once here rather than at each of the places that might
otherwise slice a frame by hand.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

import numpy as np
import polars as pl

from core.clock import as_decision_time
from core.instruments import InstrumentId

__all__ = ["rows_by_instrument", "session_bounds", "to_decimal", "visible_prefix"]


def to_decimal(value: float) -> Decimal:
    """float64 price -> Decimal, without inheriting binary representation error.

    Via str, deliberately: Decimal(0.1) is 0.1000000000000000055511151231257827,
    while Decimal(str(0.1)) is exactly 0.1 (§14.1.2).
    """
    return Decimal(str(value))


def session_bounds(history: pl.DataFrame, timestamps: list[datetime]) -> list[pl.DataFrame]:
    """One frame per session, cut by binary search rather than by filtering.

    The history is sorted by `event_time`, so every session is a contiguous
    block of rows and its bounds are two searches. Filtering for each of them
    instead scanned the whole panel once per bar.
    """
    if history.is_empty():
        return [history for _ in timestamps]
    column = history["event_time"].to_numpy()
    wanted = np.array([np.datetime64(t.replace(tzinfo=None)) for t in timestamps])
    starts = np.searchsorted(column, wanted, side="left")
    ends = np.searchsorted(column, wanted, side="right")
    return [history.slice(int(a), int(b - a)) for a, b in zip(starts, ends, strict=True)]


def rows_by_instrument(rows: pl.DataFrame) -> dict[InstrumentId, dict[str, Any]]:
    """One session's bars, keyed by instrument.

    The execution path fills several orders from the same session, and looking
    each one up with a `filter` built a Polars plan per fill. First row wins,
    matching the `row(0)` the filter path took when a session carried more than
    one bar for a name.
    """
    found: dict[InstrumentId, dict[str, Any]] = {}
    for row in rows.to_dicts():
        found.setdefault(row["instrument_id"], row)
    return found


def visible_prefix(history: pl.DataFrame, timestamps: list[datetime]) -> list[pl.DataFrame]:
    """What is observable at each decision time, as a slice per bar.

    Only valid when `receive_time` is non-decreasing across the frame — then
    "everything received by T" is a prefix. When it is not, this returns empty
    frames and the caller falls back to filtering, because a prefix would
    silently be the wrong rows: a late-arriving bar would be visible before it
    arrived, which is the one failure this engine exists to prevent (§7.6).
    """
    if history.is_empty():
        return [history for _ in timestamps]
    received = history["receive_time"].to_numpy()
    if received.size > 1 and bool(np.any(received[1:] < received[:-1])):
        return []
    # Cut at the decision time, not the bar stamp: `_build_view` filters on
    # `as_decision_time(...)`, and cutting anywhere else would show a strategy
    # a different set of rows than the filter did.
    wanted = np.array([np.datetime64(as_decision_time(t).replace(tzinfo=None)) for t in timestamps])
    cuts = np.searchsorted(received, wanted, side="right")
    return [history.slice(0, int(c)) for c in cuts]
