"""Valuing the book between fills — MASTER_PLAN §4, §14.1.

Three readings of the same portfolio, separated from the engine because they
are what a *result* is made of rather than part of deciding or executing
anything. Each takes a portfolio and a set of marks and returns a number.

**They tolerate a missing mark where `Portfolio.equity` refuses to.** That
refusal is right for live accounting — a position you cannot price is a
position you do not know the value of. Inside a backtest the fallback to
average price survives only as a guard for an instrument that never printed a
bar, which cannot happen to a position this engine acquired, because the fill
came from a bar.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import polars as pl

from core.instruments import InstrumentId
from engine.accounting import Portfolio
from engine.backtest.slices import to_decimal

__all__ = ["equity_row", "marks_from", "safe_equity"]


def marks_from(rows: pl.DataFrame) -> dict[InstrumentId, Decimal]:
    """Closes for one session, from rows already isolated.

    Two column reads and a zip, not `to_dicts()`. The dict-per-row form
    allocated one dictionary per bar per name — three million of them on a
    seven-year panel — to read two fields from each.
    """
    return {
        instrument_id: to_decimal(close)
        for instrument_id, close in zip(
            rows["instrument_id"].to_list(), rows["close"].to_list(), strict=True
        )
    }


def safe_equity(portfolio: Portfolio, marks: dict[InstrumentId, Decimal]) -> Decimal:
    """Equity from cumulative last-seen marks.

    `Portfolio.equity` deliberately raises on a missing mark; this
    tolerates one. The average-price fallback survives only as a guard for
    a position whose instrument never printed a bar — which cannot happen
    to a position acquired through this engine, since the fill itself came
    from a bar.
    """
    total = portfolio.cash
    for instrument_id, position in portfolio.open_positions().items():
        price = marks.get(instrument_id, position.average_price)
        total += position.market_value(price)
    return total


def equity_row(
    timestamp: datetime, portfolio: Portfolio, marks: dict[InstrumentId, Decimal]
) -> dict[str, object]:
    """One curve row, valued off cumulative last-seen marks."""
    position_value = Decimal(0)
    for instrument_id, position in portfolio.open_positions().items():
        price = marks.get(instrument_id, position.average_price)
        position_value += position.market_value(price)
    return {
        "event_time": timestamp,
        "equity": float(portfolio.cash + position_value),
        "cash": float(portfolio.cash),
        "positions": len(portfolio.open_positions()),
        "fees_paid": float(portfolio.fees_paid),
    }
