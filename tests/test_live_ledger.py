"""The live order record (§9, §19, §21).

What matters is what survives a crash, a timeout and a double click, because
each of those is how an account ends up holding something nobody decided on.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from decimal import Decimal

import pytest

from core.clock import utc_now
from core.orders import OrderState, OrderType, Side
from tests.live_helpers import RELIANCE, TCS, an_order, venue_order
from trading.execution.live_ledger import DuplicateOrderError, LiveLedger
from trading.execution.live_reconcile import close_unknown, reconcile, resolve_unknown, sync
from trading.reconcile.positions import BreakKind
from trading.risk.engine import RiskEngine
from trading.risk.kill_store import read_kill, write_engaged, write_released
from trading.risk.limits import PortfolioState, ProposedOrder

pytestmark = pytest.mark.integration
PRICE = Decimal(1000)


@pytest.fixture
def ledger(db) -> LiveLedger:
    book = LiveLedger(db)
    # The suite may share a database with a real record; judge only its own rows.
    book.rows("DELETE FROM reconciliation_breaks")
    book.rows("DELETE FROM reconciliation_runs")
    book.rows("DELETE FROM risk_events")
    book.rows("DELETE FROM fills")
    book.rows("DELETE FROM order_transitions")
    book.rows("DELETE FROM orders")
    book.rows("DELETE FROM account_marks")
    return book


def sent(ledger: LiveLedger, venue_id: str | None = "GRW-1", **kw):
    order = an_order(**kw)
    ledger.record_submitting(order, "RELIANCE", PRICE)
    if venue_id:
        assert ledger.advance(order.order_id, OrderState.ACKNOWLEDGED, "ok", venue_id)
    return order


def state_of(ledger: LiveLedger, order) -> str:
    return ledger.rows(
        "SELECT state::text FROM orders WHERE order_id = %(i)s", {"i": order.order_id}
    )[0][0]


def backdate(ledger: LiveLedger, order, **delta) -> None:
    ledger.rows(
        "UPDATE orders SET submitted_at = %(at)s WHERE order_id = %(i)s",
        {"at": utc_now() - timedelta(**delta), "i": order.order_id},
    )


class TestTheRecordExistsBeforeTheOrderIsSent:
    def test_a_crash_after_writing_leaves_a_question_not_a_blank(self, ledger):
        order = sent(ledger, venue_id=None)
        assert state_of(ledger, order) == "SUBMITTED"
        assert ledger.usage(utc_now()).unresolved == 1

    def test_the_whole_history_is_kept(self, ledger):
        order = sent(ledger)
        steps = ledger.rows(
            "SELECT to_state::text FROM order_transitions WHERE order_id = %(i)s "
            "ORDER BY transition_id",
            {"i": order.order_id},
        )
        assert [s[0] for s in steps] == ["CREATED", "RISK_CHECKED", "SUBMITTED", "ACKNOWLEDGED"]

    def test_the_same_client_key_cannot_be_written_twice(self, ledger):
        sent(ledger, idempotency_key="double-click")
        with pytest.raises(DuplicateOrderError, match="already used"):
            ledger.record_submitting(an_order(idempotency_key="double-click"), "RELIANCE", PRICE)


class TestTheBudgetOutlivesTheRequest:
    """It lived on an adapter rebuilt per request, so every order got all of it."""

    def test_orders_add_up(self, ledger):
        ledger.lock()
        sent(ledger, "A")
        sent(ledger, "B")
        used = ledger.usage(utc_now())
        assert used.notional == Decimal(20_000)
        assert used.last_minute == 2

    def test_a_rejected_order_spends_nothing(self, ledger):
        order = sent(ledger, venue_id=None)
        ledger.advance(order.order_id, OrderState.REJECTED, "no")
        assert ledger.usage(utc_now()).notional == 0

    def test_yesterday_is_not_counted(self, ledger):
        backdate(ledger, sent(ledger), days=2)
        assert ledger.usage(utc_now()).notional == 0


class TestTheLossLimitsHaveSomethingToCompareWith:
    def test_the_first_reading_is_its_own_baseline(self, ledger):
        marks = ledger.mark_equity(Decimal(100), utc_now())
        assert (marks.opening_equity, marks.peak_equity) == (100, 100)

    def test_today_opens_at_yesterdays_last_balance(self, ledger):
        now = utc_now()
        ledger.mark_equity(Decimal(100), now - timedelta(days=1))
        ledger.mark_equity(Decimal(120), now - timedelta(days=1))
        marks = ledger.mark_equity(Decimal(90), now)
        assert (marks.opening_equity, marks.peak_equity) == (120, 120)

    def test_the_peak_rises_within_a_session_and_never_falls(self, ledger):
        now = utc_now()
        for balance in (100, 150, 80):
            marks = ledger.mark_equity(Decimal(balance), now)
        assert (marks.opening_equity, marks.peak_equity) == (100, 150)

    def test_a_balance_from_long_ago_is_not_yesterday(self, ledger):
        now = utc_now()
        ledger.mark_equity(Decimal(200), now - timedelta(days=30))
        marks = ledger.mark_equity(Decimal(100), now)
        assert (marks.opening_equity, marks.peak_equity) == (100, 200)

    def test_a_person_can_say_it_was_a_withdrawal(self, ledger):
        now = utc_now()
        ledger.mark_equity(Decimal(200), now - timedelta(days=1))
        ledger.mark_equity(Decimal(100), now)
        assert ledger.rebase("moved to savings", "op") == 1
        marks = ledger.mark_equity(Decimal(100), now)
        assert (marks.opening_equity, marks.peak_equity) == (100, 100)
        audited = ledger.rows(
            "SELECT payload->>'reason' FROM audit_events WHERE action = 'rebase_live_peak' "
            "ORDER BY event_id DESC LIMIT 1"
        )
        assert audited[0][0] == "moved to savings"

    def test_a_rebase_is_never_anonymous(self, ledger):
        with pytest.raises(ValueError, match="reason and an operator"):
            ledger.rebase("because", " ")


class TestVerdictsAreKept:
    def verdict(self, quantity):
        state = PortfolioState(
            equity=Decimal(100_000),
            cash=Decimal(100_000),
            peak_equity=Decimal(100_000),
            day_start_equity=Decimal(100_000),
            last_prices={RELIANCE: PRICE},
            adv={RELIANCE: Decimal(10**9)},
        )
        proposed = ProposedOrder("manual", RELIANCE, Decimal(quantity), PRICE)
        return RiskEngine().check(proposed, state)

    def test_a_refusal_records_each_limit_it_broke(self, ledger):
        ledger.record_verdict(self.verdict(1000), "manual", None)
        names = {r[0] for r in ledger.rows("SELECT limit_name FROM risk_events")}
        assert {"order_notional", "position_size"} <= names

    def test_an_approval_is_recorded_against_its_order(self, ledger):
        order = sent(ledger)
        ledger.record_verdict(self.verdict(1), "manual", order)
        rows = ledger.rows("SELECT decision::text, limit_name, order_id FROM risk_events")
        assert rows == [("ALLOW", None, order.order_id)]


class TestFillsComeFromTheVenue:
    def fills(self, ledger):
        return ledger.rows("SELECT quantity, price FROM fills ORDER BY quantity")

    def test_a_running_average_becomes_two_priced_fills(self, ledger):
        order = sent(ledger)
        first = venue_order(filled_quantity=Decimal(4), average_price=Decimal(100))
        both = venue_order(
            filled_quantity=Decimal(10), average_price=Decimal(106), status="EXECUTED"
        )
        assert sync(ledger, [first], utc_now()).fills == 1
        assert state_of(ledger, order) == "PARTIALLY_FILLED"
        assert sync(ledger, [both], utc_now()).fills == 1
        assert state_of(ledger, order) == "FILLED"
        # 4 at 100 and 6 at 110 average 106.
        assert self.fills(ledger) == [(4, 100), (6, 110)]

    def test_looking_twice_records_once(self, ledger):
        sent(ledger)
        part = venue_order(filled_quantity=Decimal(4), average_price=Decimal(100))
        sync(ledger, [part], utc_now())
        assert sync(ledger, [part], utc_now()).fills == 0
        assert len(self.fills(ledger)) == 1

    def test_a_fill_without_a_price_waits_for_one(self, ledger):
        order = sent(ledger)
        result = sync(
            ledger, [venue_order(filled_quantity=Decimal(10), status="EXECUTED")], utc_now()
        )
        assert (result.fills, result.unpriced) == (0, 1)
        assert state_of(ledger, order) == "ACKNOWLEDGED"

    def test_an_average_that_cannot_be_split_is_used_whole(self, ledger):
        """A venue restating its average downwards would price the slice at or
        below zero, which the ledger cannot hold and the market did not do."""
        sent(ledger)
        first = venue_order(filled_quantity=Decimal(9), average_price=Decimal(100))
        later = venue_order(filled_quantity=Decimal(10), average_price=Decimal(80))
        sync(ledger, [first], utc_now())
        sync(ledger, [later], utc_now())
        assert self.fills(ledger) == [(1, 80), (9, 100)]

    @pytest.mark.parametrize(
        ("status", "state"),
        [("CANCELLED", "CANCELLED"), ("FAILED", "REJECTED"), ("COMPLETED", "ACKNOWLEDGED")],
    )
    def test_venue_words_are_translated(self, ledger, status, state):
        order = sent(ledger)
        sync(ledger, [venue_order(status=status)], utc_now())
        assert state_of(ledger, order) == state

    def test_an_order_the_venue_does_not_list_is_left_alone(self, ledger):
        order = sent(ledger)
        sync(ledger, [venue_order("SOMEONE-ELSE")], utc_now())
        assert state_of(ledger, order) == "ACKNOWLEDGED"

    def test_a_finished_order_does_not_come_back(self, ledger):
        order = sent(ledger)
        ledger.advance(order.order_id, OrderState.CANCELLED, "done")
        assert not ledger.advance(order.order_id, OrderState.FILLED, "late")
        assert not ledger.advance(uuid.uuid4(), OrderState.FILLED, "never existed")


class TestUnansweredOrdersAreSettledByTheVenue:
    def unanswered(self, ledger, **delta):
        order = sent(ledger, venue_id=None)
        ledger.advance(order.order_id, OrderState.UNKNOWN, "timed out")
        backdate(ledger, order, **(delta or {"seconds": 90}))
        return order

    def test_one_match_is_the_order(self, ledger):
        order = self.unanswered(ledger)
        assert resolve_unknown(ledger, [venue_order("FOUND")], utc_now()) == 1
        assert state_of(ledger, order) == "ACKNOWLEDGED"
        assert ledger.usage(utc_now()).unresolved == 0

    def test_no_match_means_it_was_never_taken(self, ledger):
        order = self.unanswered(ledger)
        other = venue_order("OTHER", side=Side.SELL)
        assert resolve_unknown(ledger, [other], utc_now()) == 1
        assert state_of(ledger, order) == "REJECTED"

    def test_two_matches_are_not_guessed_between(self, ledger):
        order = self.unanswered(ledger)
        assert resolve_unknown(ledger, [venue_order("A"), venue_order("B")], utc_now()) == 0
        assert state_of(ledger, order) == "UNKNOWN"

    def test_an_order_already_accounted_for_is_not_claimed_again(self, ledger):
        sent(ledger, "MINE")
        order = self.unanswered(ledger)
        resolve_unknown(ledger, [venue_order("MINE")], utc_now())
        assert state_of(ledger, order) == "REJECTED"

    def test_one_still_in_flight_is_given_time(self, ledger):
        order = self.unanswered(ledger, seconds=5)
        assert resolve_unknown(ledger, [], utc_now()) == 0
        assert state_of(ledger, order) == "UNKNOWN"

    def test_an_old_one_needs_a_person(self, ledger):
        """Today's order book says nothing about last week's order."""
        order = self.unanswered(ledger, days=3)
        assert resolve_unknown(ledger, [], utc_now()) == 0
        with pytest.raises(ValueError, match="reason and an operator"):
            close_unknown(ledger, order.order_id, "", "op")
        assert close_unknown(ledger, order.order_id, "not in Groww", "op")
        assert state_of(ledger, order) == "REJECTED"
        assert not close_unknown(ledger, order.order_id, "again", "op")


class TestSharesAreWhereTheyShouldBe:
    def bought(self, ledger):
        sent(ledger)
        done = venue_order(
            filled_quantity=Decimal(10), average_price=Decimal(100), status="EXECUTED"
        )
        sync(ledger, [done], utc_now())

    @pytest.mark.parametrize(
        ("held", "kind"),
        [({RELIANCE: Decimal(4)}, BreakKind.QUANTITY), ({}, BreakKind.PHANTOM)],
    )
    def test_a_shortfall_is_a_break(self, ledger, held, kind):
        self.bought(ledger)
        found = reconcile(ledger, held, utc_now())
        assert [b.kind for b in found] == [kind]
        assert ledger.rows("SELECT COUNT(*) FROM reconciliation_breaks")[0][0] == 1

    def test_shares_bought_elsewhere_are_not(self, ledger):
        """The same account is used by hand."""
        self.bought(ledger)
        held = {RELIANCE: Decimal(50), TCS: Decimal(3)}
        assert reconcile(ledger, held, utc_now()) == []

    def test_a_limit_order_keeps_its_limit_as_the_intent(self, ledger):
        sent(ledger, order_type=OrderType.LIMIT, limit_price=Decimal(990))
        done = venue_order(filled_quantity=Decimal(10), average_price=Decimal(985))
        sync(ledger, [done], utc_now())
        assert ledger.rows("SELECT intended_price FROM fills")[0][0] == 990


class TestTheHaltIsWrittenDown:
    def test_it_is_read_back_with_its_reason(self, db):
        write_engaged(db, "feed gap", "op")
        assert read_kill(db) == type(read_kill(db))(True, "feed gap", "op")
        write_released(db, "op")
        assert not read_kill(db).engaged

    def test_a_missing_row_reads_as_halted(self, db):
        with db.cursor() as cur:
            cur.execute("DELETE FROM kill_switch")
        assert read_kill(db).engaged
