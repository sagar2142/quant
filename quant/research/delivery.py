"""Attaching delivered quantities to the panel -- MASTER_PLAN §3.3, §6."""

from __future__ import annotations

from pathlib import Path

import polars as pl

__all__ = ["attach_delivery"]


def attach_delivery(panel: pl.DataFrame, lake: Path) -> pl.DataFrame:
    """Panel with `traded_quantity` and `delivered_quantity` for each session.

    Null where NSE reported none, including everything before the report began.
    Both come from the same file and are used only as a ratio, so neither needs
    adjusting for a split that the panel's own volume has been adjusted for.
    """
    from core.clock import DecisionTime, utc_now  # noqa: PLC0415 - only for the cutoff
    from data.store.delivery import DeliveryStore  # noqa: PLC0415 - data layer

    delivered = (
        DeliveryStore(lake)
        .view(as_of=DecisionTime(utc_now()))
        .select(
            "symbol",
            pl.col("event_time").dt.date().alias("_day"),
            "traded_quantity",
            "delivered_quantity",
        )
    )
    return (
        panel.with_columns(pl.col("event_time").dt.date().alias("_day"))
        .join(delivered, on=["symbol", "_day"], how="left", maintain_order="left")
        .drop("_day")
    )
