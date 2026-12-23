"""Which shares were sold, and how long they had been held -- MASTER_PLAN §32.

Indian capital gains on listed shares turn on two facts the ledger does not
keep: which purchase a sale came out of, and the time between them. The
position in `engine.accounting` holds one average price, which is right for P&L
and unusable for tax, where shares leave a demat account first in, first out.

**This is an estimate to plan with, not a return to file.** It knows nothing of
gains made elsewhere, losses brought forward, surcharge, cess, dividends, or
shares bought before 2018. Whether trading at this frequency is capital gains
at all, or business income, is a question for an adviser.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal

from core.instruments import InstrumentId
from core.orders import Side
from engine.costs.model import quantize_money

__all__ = [
    "Disposal",
    "Lot",
    "TaxRates",
    "TaxYear",
    "Trade",
    "match_lots",
    "summarise_years",
    "tax_year_of",
]


@dataclass(frozen=True)
class TaxRates:
    """Rates on listed shares where securities transaction tax was paid.

    As set by the Finance (No. 2) Act, 2024 for sales from 23 July 2024. Check
    them against the current year before relying on the total.
    """

    short_term: Decimal = Decimal("0.20")
    long_term: Decimal = Decimal("0.125")
    #: Long-term gains in a year that are not taxed.
    long_term_exempt: Decimal = Decimal(125_000)


@dataclass(frozen=True)
class Trade:
    """A purchase or sale, as the tax calculation needs it."""

    instrument_id: InstrumentId
    side: Side
    quantity: Decimal
    price: Decimal
    day: date


@dataclass(frozen=True)
class Lot:
    """Shares bought together and not yet sold."""

    instrument_id: InstrumentId
    quantity: Decimal
    price: Decimal
    bought: date

    @property
    def long_term_from(self) -> date:
        """The first day a sale of these shares is long-term."""
        return _a_year_after(self.bought) + timedelta(days=1)


@dataclass(frozen=True)
class Disposal:
    """Shares sold out of one lot. `bought` is None when no purchase is on record."""

    instrument_id: InstrumentId
    quantity: Decimal
    sold_price: Decimal
    sold: date
    bought: date | None
    bought_price: Decimal | None

    @property
    def gain(self) -> Decimal | None:
        """None without a purchase price: the proceeds are not the gain."""
        if self.bought_price is None:
            return None
        return quantize_money((self.sold_price - self.bought_price) * self.quantity)

    @property
    def is_long_term(self) -> bool:
        """Held for more than twelve months, counted by the calendar."""
        return self.bought is not None and self.sold > _a_year_after(self.bought)


@dataclass(frozen=True)
class TaxYear:
    """One financial year's sales. Starts on 1 April of `start`."""

    start: int
    short_term: Decimal
    long_term: Decimal
    #: Sales left out because nothing here says what the shares cost.
    unmatched: int

    @property
    def label(self) -> str:
        return f"{self.start}-{(self.start + 1) % 100:02d}"

    def tax(self, rates: TaxRates) -> Decimal:
        """Estimated tax on the year alone.

        A short-term loss comes off a long-term gain. A long-term loss does not
        come off a short-term gain; it is carried forward instead.
        """
        long_term = self.long_term + min(Decimal(0), self.short_term)
        owed = max(Decimal(0), self.short_term) * rates.short_term
        owed += max(Decimal(0), long_term - rates.long_term_exempt) * rates.long_term
        return quantize_money(owed)


def _a_year_after(day: date) -> date:
    try:
        return day.replace(year=day.year + 1)
    except ValueError:  # 29 February
        return day.replace(year=day.year + 1, day=28)


def tax_year_of(day: date) -> int:
    """The calendar year in which this day's financial year began."""
    return day.year if (day.month, day.day) >= (4, 1) else day.year - 1


def match_lots(trades: Iterable[Trade]) -> tuple[list[Disposal], list[Lot]]:
    """Pair every sale with the oldest shares still held.

    Args:
        trades: In any order. Within a day purchases are taken first, so shares
            bought and sold on one day are matched and not reported missing.

    Returns:
        Each sale split by the lot it came from, and the lots left over.
    """
    ordered = sorted(trades, key=lambda t: (t.day, t.side is not Side.BUY))
    held: dict[InstrumentId, deque[Lot]] = {}
    sales: list[Disposal] = []
    for trade in ordered:
        lots = held.setdefault(trade.instrument_id, deque())
        if trade.side is Side.BUY:
            lots.append(Lot(trade.instrument_id, trade.quantity, trade.price, trade.day))
            continue
        left = trade.quantity
        while left > 0:
            oldest = lots.popleft() if lots else None
            sold = min(left, oldest.quantity) if oldest else left
            sales.append(
                Disposal(
                    instrument_id=trade.instrument_id,
                    quantity=sold,
                    sold_price=trade.price,
                    sold=trade.day,
                    bought=oldest.bought if oldest else None,
                    bought_price=oldest.price if oldest else None,
                )
            )
            if oldest and oldest.quantity > sold:
                lots.appendleft(replace(oldest, quantity=oldest.quantity - sold))
            left -= sold
    return sales, [lot for lots in held.values() for lot in lots]


def summarise_years(sales: Iterable[Disposal]) -> list[TaxYear]:
    """Gains by financial year, oldest first."""
    years: dict[int, list[Disposal]] = {}
    for sale in sales:
        years.setdefault(tax_year_of(sale.sold), []).append(sale)
    out = []
    for start, sold in sorted(years.items()):
        totals = {True: Decimal(0), False: Decimal(0)}
        for sale in sold:
            totals[sale.is_long_term] += sale.gain or Decimal(0)
        out.append(TaxYear(start, totals[False], totals[True], sum(s.gain is None for s in sold)))
    return out
