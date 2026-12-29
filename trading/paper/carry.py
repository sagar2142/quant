"""Carrying a holding through what its company did overnight -- MASTER_PLAN §9, §20.

A real account wakes up after a 1:1 bonus with twice the shares, and after a
change of face value with a holding under a new identifier. The paper account
did neither: it kept the old count at the new price, a loss that never
happened, or an identifier that no longer trades, a holding that could never
be sold.

Read from the same prices the algorithm ranks on, so the two cannot disagree
about whether a share split. A demerger is carried as more shares of what is
left. The holder really gets shares in another company, and this keeps the
value without pretending to follow it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, time
from decimal import ROUND_DOWN, Decimal

from core.clock import UTC
from core.instruments import InstrumentId
from data.corpactions.continuity import Continuity
from engine.accounting import Portfolio
from engine.costs.model import quantize_money

__all__ = ["Carried", "carry_over"]


@dataclass(frozen=True)
class Carried:
    """One holding, before and after."""

    session: date
    before: InstrumentId
    after: InstrumentId
    old_quantity: Decimal
    quantity: Decimal
    #: Paid for the part of a share left over. No exchange delivers half of one.
    cash: Decimal

    def format(self) -> str:
        paid = f", {self.cash:,.2f} paid for the part left over" if self.cash else ""
        name = str(self.before)
        if self.after != self.before:
            name = f"{self.before}, now {self.after}"
        return f"  SPLIT {name}: {self.old_quantity} shares became {self.quantity}{paid}"


def carry_over(
    portfolio: Portfolio,
    companies: Continuity,
    marks: dict[InstrumentId, Decimal],
    since: date | None,
    until: date,
) -> list[Carried]:
    """Bring every holding to what it is on `until`. Moves `portfolio`.

    Args:
        marks: Closes on `until`, to pay for a fraction at.
        since: The session the account was last brought up to. None for an
            account that has not traded, which holds nothing.
    """
    if since is None:
        return []
    start, end = (datetime.combine(day, time.max, tzinfo=UTC) for day in (since, until))
    carried: list[Carried] = []
    for before, held in sorted(portfolio.open_positions().items()):
        after = companies.now_called.get(before, before)
        ratio = companies.splits.cumulative_quantity_factor(after, start, end)
        if after == before and ratio == 1:
            continue
        if after != before and not portfolio.position(after).is_flat:
            # Bought under the new identifier with the old one still held. No
            # path leads here, and which of the two already split is a guess.
            # Left alone, the old one is reported as unpriced every evening.
            continue
        exact = held.apply_split(ratio)
        price = marks.get(after)
        whole = exact.quantity if price is None else _whole(exact.quantity)
        left = exact.quantity - whole
        cash = quantize_money(left * price) if price is not None else Decimal(0)

        del portfolio.positions[before]
        portfolio.positions[after] = replace(exact, instrument_id=after, quantity=whole)
        portfolio.cash = quantize_money(portfolio.cash + cash)
        portfolio.realised_pnl = quantize_money(
            portfolio.realised_pnl + cash - left * exact.average_price
        )
        carried.append(Carried(until, before, after, held.quantity, whole, cash))
    return carried


def _whole(quantity: Decimal) -> Decimal:
    return quantity.to_integral_value(rounding=ROUND_DOWN)
