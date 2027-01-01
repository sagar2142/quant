"""The paper account wakes up after a split holding what a real one would (§9, §20)."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import polars as pl
import pytest

from apps.cli.paper import parse_args
from apps.cli.paper_cycle import Market, run_cycle_for
from apps.cli.paper_market import most_traded
from apps.cli.tax import paper_trades
from core.clock import utc_now
from core.instruments import InstrumentId
from core.orders import Side
from data.corpactions.continuity import follow_companies
from engine.accounting import Fill, Portfolio, Position
from engine.costs.model import CostBreakdown
from engine.tax_lots import match_lots
from tests.test_continuity import NEW, OLD, STEADY, T0, bars
from trading.paper.carry import carry_over
from trading.paper.logs import read_rows
from trading.paper.state import PaperState, PaperStateStore

DAY = [(T0 + timedelta(days=n)).date() for n in range(120)]


def holding(name: InstrumentId, quantity: int, price: int) -> Portfolio:
    account = Portfolio(cash=Decimal(1_000_000))
    account.apply_fill(
        Fill(
            instrument_id=name,
            side=Side.BUY,
            quantity=Decimal(quantity),
            price=Decimal(price),
            costs=CostBreakdown(),
            event_time=utc_now(),
        )
    )
    return account


@pytest.fixture
def renumbered() -> pl.DataFrame:
    """A 3:2 split on day 80 that also changes the identifier."""
    return pl.concat(
        [
            bars(OLD, "SPLIT", [300.0] * 80),
            bars(NEW, "SPLIT", [200.0] * 20, start=80),
            bars(STEADY, "STEADY", [50.0] * 100),
        ]
    )


class TestCarryOver:
    def test_the_holding_moves_to_the_new_identifier_and_count(self, renumbered) -> None:
        account = holding(OLD, 101, 300)
        before = account.equity({OLD: Decimal(300)})
        marks = {NEW: Decimal(200)}
        (change,) = carry_over(account, follow_companies(renumbered), marks, DAY[79], DAY[80])
        assert set(account.open_positions()) == {NEW}
        assert account.position(NEW).quantity == 151
        assert change.cash == 100
        assert account.equity(marks) == before
        assert "now NSE:INE001A01029" in change.format()
        assert "101 shares became 151, 100.00 paid" in change.format()

    def test_it_happens_once(self, renumbered) -> None:
        account = holding(OLD, 100, 300)
        companies, marks = follow_companies(renumbered), {NEW: Decimal(200)}
        assert carry_over(account, companies, marks, DAY[79], DAY[80])
        assert not carry_over(account, companies, marks, DAY[80], DAY[90])
        assert account.position(NEW).quantity == 150

    def test_a_missed_evening_is_caught_up(self, renumbered) -> None:
        account = holding(OLD, 100, 300)
        carry_over(account, follow_companies(renumbered), {NEW: Decimal(200)}, DAY[70], DAY[95])
        assert account.position(NEW).quantity == 150

    def test_an_account_that_never_traded_has_nothing_to_carry(self, renumbered) -> None:
        account = holding(OLD, 100, 300)
        assert not carry_over(account, follow_companies(renumbered), {}, None, DAY[95])

    def test_with_no_price_the_fraction_is_kept_rather_than_guessed(self, renumbered) -> None:
        account = holding(OLD, 101, 300)
        (change,) = carry_over(account, follow_companies(renumbered), {}, DAY[79], DAY[80])
        assert change.quantity == Decimal("151.500000")
        assert change.cash == 0

    def test_two_holdings_of_one_company_are_never_guessed_into_one(self, renumbered) -> None:
        account = holding(OLD, 100, 300)
        account.positions[NEW] = Position(NEW, Decimal(50), Decimal(240))
        marks = {NEW: Decimal(200)}
        assert not carry_over(account, follow_companies(renumbered), marks, DAY[80], DAY[90])
        assert account.position(OLD).quantity == 100
        assert account.position(NEW).quantity == 50


class TestTheEveningRun:
    def test_the_account_is_worth_the_same_the_evening_of_the_split(
        self, renumbered, tmp_path
    ) -> None:
        """It was marked at the old identifier's last price for ever, or at the
        new price with the old count."""
        state = PaperState("t", holding(OLD, 101, 300), Decimal(1_000_000), last_session=DAY[79])
        market = Market(renumbered, most_traded(renumbered, 2), pl.DataFrame())
        report = run_cycle_for(state, market, parse_args(["--rebalance-every", "20"]))
        assert report.opening_equity == 1_000_000
        assert [change.after for change in report.carried] == [NEW]
        assert report.reconciliation is not None
        assert report.reconciliation.is_clean
        assert "SPLIT" in report.format()

        store = PaperStateStore(tmp_path)
        store.append_change(report.carried[0])
        assert store.change_history()[0]["quantity"] == "151"

    def test_a_split_does_not_get_a_share_sold(self) -> None:
        """Up one percent every day, and a 1:1 bonus thirty sessions ago."""
        rising = [100.0 * 1.01**n for n in range(100)]
        split = [p if n < 70 else p / 2 for n, p in enumerate(rising)]
        other = InstrumentId("NSE:INE003A01011")
        history = pl.concat(
            [
                bars(OLD, "BONUS", split),
                bars(STEADY, "STEADY", [50.0] * 100, volume=1e7),
                bars(other, "OTHER", [80.0 * 1.001**n for n in range(100)], volume=1e7),
            ]
        )
        market = Market(history, most_traded(history, 3), pl.DataFrame())
        state = PaperState("t", Portfolio(cash=Decimal(1_000_000)), Decimal(1_000_000))
        report = run_cycle_for(state, market, parse_args([]))
        assert {fill.instrument_id for fill in report.filled} == {OLD}

    def test_a_company_with_a_new_identifier_stays_on_the_list(self, renumbered) -> None:
        early = renumbered.filter(pl.col("event_time") <= T0 + timedelta(days=81))
        assert set(most_traded(early, 5)) == {NEW, STEADY}

    def test_an_empty_panel_has_no_list(self, renumbered) -> None:
        assert most_traded(renumbered.clear(), 5) == ()

    def test_looking_back_further_than_is_read_is_refused(self) -> None:
        """Nothing could be ranked, and holding nothing sells everything."""
        with pytest.raises(SystemExit):
            parse_args(["--lookback", "300"])


class TestTheTaxEstimate:
    def test_a_sale_after_a_split_is_matched_to_what_the_shares_cost(
        self, renumbered, tmp_path
    ) -> None:
        store = PaperStateStore(tmp_path)
        account = holding(OLD, 100, 300)

        def fill(name: InstrumentId, side: Side, quantity: int, price: int) -> Fill:
            costs = CostBreakdown()
            when = utc_now()
            return Fill(name, side, Decimal(quantity), Decimal(price), costs, when)

        store.append_fill(DAY[70], fill(OLD, Side.BUY, 100, 300))
        for change in carry_over(
            account, follow_companies(renumbered), {NEW: Decimal(200)}, DAY[79], DAY[80]
        ):
            store.append_change(change)
        store.append_fill(DAY[90], fill(NEW, Side.SELL, 150, 220))

        (sale,), left = match_lots(paper_trades(tmp_path))
        assert sale.gain == 3000
        assert not left

    def test_a_broken_line_costs_one_row(self, tmp_path) -> None:
        path = tmp_path / "log.ndjson"
        path.write_text('{"a": "1"}\n{broken\n\n{"a": "2"}\n', encoding="utf-8")
        assert [row["a"] for row in read_rows(path)] == ["1", "2"]
        assert read_rows(tmp_path / "absent.ndjson") == []
