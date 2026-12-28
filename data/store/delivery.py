"""Delivered quantities, one file per session -- MASTER_PLAN §13.4.

Laid out like `IndexStore`: a whole file is replaced at a time, and every read
stops at what had been published.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from core.clock import DecisionTime, require_utc

__all__ = ["DELIVERY_SCHEMA", "DeliveryStore"]

DELIVERY_SCHEMA: dict[str, pl.DataType] = {
    "event_time": pl.Datetime(time_unit="us", time_zone="UTC"),
    "receive_time": pl.Datetime(time_unit="us", time_zone="UTC"),
    "symbol": pl.String(),
    "traded_quantity": pl.Float64(),
    "delivered_quantity": pl.Float64(),
}


class DeliveryStore:
    """``<root>/delivery/NSE/<year>/<date>.parquet``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root) / "delivery" / "NSE"

    def _path(self, session_date: date) -> Path:
        return self.root / str(session_date.year) / f"{session_date.isoformat()}.parquet"

    def write_session(self, session_date: date, frame: pl.DataFrame) -> int:
        """Write one session, replacing any file already there for it."""
        ordered = frame.select(list(DELIVERY_SCHEMA)).cast(dict(DELIVERY_SCHEMA))  # type: ignore[arg-type]
        path = self._path(session_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered.write_parquet(path, compression="zstd")
        return ordered.height

    def sessions(self) -> list[date]:
        """Every session held, ascending."""
        return sorted(date.fromisoformat(p.stem) for p in self.root.glob("*/*.parquet"))

    def view(self, *, as_of: DecisionTime) -> pl.DataFrame:
        """Everything published by `as_of`. Empty when nothing has been ingested."""
        cutoff = require_utc(as_of)
        held = [self._path(d) for d in self.sessions() if d <= cutoff.date()]
        if not held:
            return pl.DataFrame(schema=DELIVERY_SCHEMA)
        return pl.scan_parquet(held).filter(pl.col("receive_time") <= cutoff).collect()
