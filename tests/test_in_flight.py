"""An account with nothing to spare must still be able to finish its evening.

Found on a replay of September 2022: fully invested, the last purchase was
sized to the cash left before the costs of the earlier ones came out of it, and
the cycle ended in `InsufficientCashError` with nothing saved.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from core.instruments import AssetClass, Currency, Exchange, Instrument, InstrumentId
from engine.accounting import Portfolio
from engine.costs.india import NseEquityCostModel
from trading.execution.broker import BrokerPosition, PaperBroker
from trading.paper.in_flight import cluster_exposure
from trading.paper.session import CycleInputs, CycleReport, PaperSession
from trading.risk.engine import RiskEngine

CASH = Decimal(1_000_000)


def shares(count: int) -> dict[InstrumentId, Instrument]:
    names = [InstrumentId(f"NSE:S{i:02d}") for i in range(count)]
    return {
        name: Instrument(
            instrument_id=name,
            symbol=str(name)[4:],
            asset_class=AssetClass.EQUITY,
            exchange=Exchange.NSE,
            currency=Currency.INR,
            tick_size=Decimal("0.05"),
        )
        for name in names
    }


def cycle(portfolio: Portfolio, wanted: dict[InstrumentId, Decimal], **changes) -> CycleReport:
    book = shares(60)
    broker = PaperBroker(instruments=book)
    for name, position in portfolio.positions.items():
        broker.inject_position(BrokerPosition(name, position.quantity, position.average_price))
    session = PaperSession(book, NseEquityCostModel(), RiskEngine(), broker)
    price = changes.pop("price", Decimal(100))
    traded = changes.pop("traded", Decimal(10**10))
    return session.run_cycle(
        portfolio,
        CASH,
        CycleInputs(
            session=date(2027, 1, 4),
            weights=wanted,
            marks=dict.fromkeys(book, price),
            adv=dict.fromkeys(book, traded),
            **changes,
        ),
    )


def equal(first: int, last: int) -> dict[InstrumentId, Decimal]:
    names = list(shares(60))[first:last]
    return {name: Decimal(1) / len(names) for name in names}


class TestCashThatRunsOut:
    @pytest.mark.parametrize("price", [Decimal("20.05"), Decimal(100), Decimal("4321.10")])
    def test_a_fully_invested_account_pays_its_costs(self, price):
        portfolio = Portfolio(cash=CASH)
        report = cycle(portfolio, equal(0, 20), price=price)
        assert report.fills_applied == report.submitted >= 19
        assert 0 <= portfolio.cash < CASH / 20

    def test_and_again_when_everything_changes(self):
        portfolio = Portfolio(cash=CASH)
        cycle(portfolio, equal(0, 20))
        report = cycle(portfolio, equal(20, 40), minutes=2)
        assert report.blocked == []
        assert portfolio.cash >= 0
        assert not set(portfolio.open_positions()) & set(equal(0, 20))

    def test_a_purchase_there_is_no_money_for_is_named(self):
        """Thinly traded shares cost more to buy, and the last one pays for it."""
        last = InstrumentId("NSE:S59")
        wanted = {name: weight * Decimal("0.994") for name, weight in equal(0, 19).items()}
        portfolio = Portfolio(cash=CASH)
        wanted[last] = Decimal("0.006")
        report = cycle(portfolio, wanted, price=Decimal("20.05"), traded=Decimal(1_050_000))
        assert report.unaffordable == [last]
        assert "NOT BOUGHT NSE:S59: no cash left after costs" in report.format()
        assert portfolio.cash >= 0

    def test_an_account_with_money_over_is_sized_as_before(self):
        portfolio = Portfolio(cash=CASH)
        report = cycle(portfolio, {name: Decimal("0.09") for name in equal(0, 10)})
        assert {fill.quantity for fill in report.filled} == {Decimal(900)}


class TestTheOrderRate:
    def test_one_minute_allows_what_it_did(self):
        report = cycle(Portfolio(cash=CASH), equal(0, 30))
        assert (report.submitted, len(report.blocked)) == (20, 10)

    def test_more_minutes_allow_more(self):
        report = cycle(Portfolio(cash=CASH), equal(0, 30), minutes=2)
        assert report.submitted == 30

    def test_a_runaway_is_still_stopped(self):
        report = cycle(Portfolio(cash=CASH), equal(0, 50), minutes=2)
        assert (report.submitted, len(report.blocked)) == (40, 10)


def test_a_share_in_no_group_counts_towards_none():
    a, b, c = list(shares(3))
    held = {a: Decimal(10), b: Decimal(-4), c: Decimal(7)}
    assert cluster_exposure(held, {a: "corr:0", b: "corr:0"}) == {"corr:0": Decimal(6)}
