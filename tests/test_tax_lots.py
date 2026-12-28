"""Which shares were sold, how long were they held, and what is owed? (§32)"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from apps.cli.tax import turning_long_term
from core.instruments import InstrumentId
from core.orders import Side
from engine.tax_lots import (
    Lot,
    TaxRates,
    TaxYear,
    Trade,
    match_lots,
    summarise_years,
    tax_year_of,
)

A = InstrumentId("NSE:A")
B = InstrumentId("NSE:B")


def trade(side: str, quantity: int, price: int, day: str, name: InstrumentId = A) -> Trade:
    return Trade(name, Side(side), Decimal(quantity), Decimal(price), date.fromisoformat(day))


def year(short: int = 0, long: int = 0) -> TaxYear:
    return TaxYear(2026, Decimal(short), Decimal(long), 0)


class TestMatching:
    def test_the_oldest_shares_go_first(self):
        """An average price would call this one gain. The law calls it two."""
        sales, left = match_lots(
            [
                trade("BUY", 10, 100, "2025-01-01"),
                trade("BUY", 10, 200, "2026-06-01"),
                trade("SELL", 15, 300, "2026-07-01"),
            ]
        )
        assert [(s.quantity, s.gain, s.is_long_term) for s in sales] == [
            (Decimal(10), Decimal(2000), True),
            (Decimal(5), Decimal(500), False),
        ]
        assert [(lot.quantity, lot.price) for lot in left] == [(Decimal(5), Decimal(200))]

    def test_one_name_does_not_settle_another(self):
        _, left = match_lots(
            [trade("BUY", 10, 100, "2026-01-01"), trade("SELL", 10, 100, "2026-02-01", B)]
        )
        assert [lot.instrument_id for lot in left] == [A]

    def test_shares_with_no_purchase_have_no_gain(self):
        """Calling the whole proceeds a gain would overstate it, and calling it
        zero would hide it."""
        sales, _ = match_lots([trade("SELL", 10, 100, "2026-01-01")])
        assert sales[0].gain is None
        assert not sales[0].is_long_term
        assert summarise_years(sales)[0].unmatched == 1

    def test_bought_and_sold_on_one_day(self):
        sales, left = match_lots(
            [trade("SELL", 10, 110, "2026-01-01"), trade("BUY", 10, 100, "2026-01-01")]
        )
        assert sales[0].gain == Decimal(100)
        assert left == []


class TestTwelveMonths:
    @pytest.mark.parametrize(
        ("bought", "sold", "long"),
        [
            ("2025-03-10", "2026-03-10", False),
            ("2025-03-10", "2026-03-11", True),
            ("2024-02-29", "2025-02-28", False),
            ("2024-02-29", "2025-03-01", True),
        ],
    )
    def test_the_boundary(self, bought, sold, long):
        sales, _ = match_lots([trade("BUY", 1, 1, bought), trade("SELL", 1, 1, sold)])
        assert sales[0].is_long_term is long

    def test_a_lot_nearly_there_is_pointed_out(self):
        near = Lot(A, Decimal(1), Decimal(1), date(2025, 3, 10))
        far = Lot(A, Decimal(1), Decimal(1), date(2025, 9, 10))
        done = Lot(A, Decimal(1), Decimal(1), date(2024, 3, 10))
        assert turning_long_term([far, near, done], date(2026, 3, 1)) == [(near, 10)]


class TestYears:
    @pytest.mark.parametrize(("day", "start"), [("2026-03-31", 2025), ("2026-04-01", 2026)])
    def test_the_year_turns_in_april(self, day, start):
        assert tax_year_of(date.fromisoformat(day)) == start

    def test_sales_fall_in_the_year_they_were_made(self):
        sales, _ = match_lots(
            [
                trade("BUY", 20, 100, "2026-01-01"),
                trade("SELL", 10, 110, "2026-03-31"),
                trade("SELL", 10, 90, "2026-04-01"),
            ]
        )
        assert [(y.label, y.short_term) for y in summarise_years(sales)] == [
            ("2025-26", Decimal(100)),
            ("2026-27", Decimal(-100)),
        ]


class TestWhatIsOwed:
    @pytest.mark.parametrize(
        ("short", "long", "owed"),
        [
            (100_000, 0, 20_000),
            (0, 125_000, 0),
            (0, 225_000, 12_500),
            # A short-term loss comes off a long-term gain.
            (-100_000, 325_000, 12_500),
            # The other way round it does not.
            (100_000, -100_000, 20_000),
            (-100_000, -100_000, 0),
        ],
    )
    def test_set_off_runs_one_way(self, short, long, owed):
        assert year(short, long).tax(TaxRates()) == Decimal(owed)
