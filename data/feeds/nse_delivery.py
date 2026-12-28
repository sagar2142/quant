"""How much of a day's trading was taken home -- MASTER_PLAN §6, §13.4.

Most shares traded on the exchange are bought and sold again before the close.
NSE publishes, for each company, how many were not: the delivered quantity. It
is the one thing in the daily files that separates somebody building a holding
from somebody passing through, and the bhavcopy this lake is built from leaves
it out.

**Keyed on symbol, because the file is.** It carries no ISIN. The join to the
panel is on symbol *and* session, which is unambiguous: a symbol names one
company on any given day, whatever it has named over the years.
"""

from __future__ import annotations

import io
from datetime import date, datetime

import polars as pl

from core.clock import UTC

__all__ = ["DeliveryFormatError", "nse_delivery_url", "parse_delivery"]

#: Trade-for-trade series are left out: every share in them must be delivered,
#: so the figure says what the series is and nothing about who is buying.
ORDINARY_SERIES = "EQ"

REQUIRED_COLUMNS = ("SYMBOL", "SERIES", "DATE1", "TTL_TRD_QNTY", "DELIV_QTY")


class DeliveryFormatError(ValueError):
    """The file was not an NSE delivery report. Never guessed at."""


def nse_delivery_url(session_date: date) -> str:
    return (
        "https://nsearchives.nseindia.com/products/content/"
        f"sec_bhavdata_full_{session_date.strftime('%d%m%Y')}.csv"
    )


def parse_delivery(payload: bytes, session_date: date) -> pl.DataFrame:
    """Traded and delivered quantity per ordinary equity.

    Raises:
        DeliveryFormatError: for a web page, an unexpected layout, or a file
            that describes a different session from the one asked for.
    """
    if payload[:512].lstrip().lower().startswith((b"<!doctype", b"<html")):
        raise DeliveryFormatError(f"NSE returned a web page rather than data for {session_date}")
    try:
        # As text: a dash stands for "none reported" in otherwise numeric columns.
        frame = pl.read_csv(io.BytesIO(payload), infer_schema=False)
    except Exception as exc:
        raise DeliveryFormatError(f"could not read {session_date} as CSV: {exc}") from exc
    # The header has a space after every comma, and so do the values.
    frame = frame.rename({c: c.strip() for c in frame.columns})
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise DeliveryFormatError(f"{session_date} is missing columns {missing}")
    frame = frame.select(pl.col(c).str.strip_chars() for c in REQUIRED_COLUMNS)

    dated = set(frame["DATE1"].drop_nulls().unique())
    if dated != {session_date.strftime("%d-%b-%Y")}:
        raise DeliveryFormatError(f"asked for {session_date}, the file is for {sorted(dated)}")

    stamp = datetime(session_date.year, session_date.month, session_date.day, tzinfo=UTC)
    return (
        frame.filter(pl.col("SERIES") == ORDINARY_SERIES)
        .select(
            pl.lit(stamp.replace(hour=10)).alias("event_time"),
            # 19:30 in India. The report follows the bhavcopy.
            pl.lit(stamp.replace(hour=14)).alias("receive_time"),
            pl.col("SYMBOL").alias("symbol"),
            pl.col("TTL_TRD_QNTY").cast(pl.Float64, strict=False).alias("traded_quantity"),
            pl.col("DELIV_QTY").cast(pl.Float64, strict=False).alias("delivered_quantity"),
        )
        .drop_nulls()
        .filter(pl.col("traded_quantity") > 0)
        .sort("symbol")
    )
