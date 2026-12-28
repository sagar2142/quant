"""Can an order that breaks a limit reach the broker? (§8, §21)

Submit used to check that trading was armed and send whatever arrived; the
limits ran only in the preview. Every refusal here asserts on `sent`, because
the status code is what the operator sees and `sent` is what the exchange sees.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal

import pytest
from fastapi import HTTPException

from apps.api import live_account, trade, trade_risk, trade_submit
from apps.api.live_account import read_account
from apps.api.trade_models import GateStatus, OrderRequest
from core.clock import utc_now
from core.orders import Side
from tests.live_helpers import RELIANCE, TCS, FakeBroker, Uncommitted, holding, venue_order
from trading.execution.broker import BrokerError, BrokerOutcomeUnknownError
from trading.execution.live_ledger import LiveLedger
from trading.risk.engine import RiskEngine
from trading.risk.kill_store import write_engaged

pytestmark = pytest.mark.integration


@pytest.fixture
def desk(db, monkeypatch):
    """An armed desk with a fake venue, a priced panel and a real database."""
    conn = Uncommitted(db)
    with db.cursor() as cur:
        for table in ("risk_events", "fills", "order_transitions", "orders", "account_marks"):
            cur.execute(f"DELETE FROM {table}")
        cur.execute("UPDATE kill_switch SET engaged = FALSE")
    broker = FakeBroker()

    @contextmanager
    def connection():
        yield conn

    def quote(symbol, venue="NSE"):
        known = {"RELIANCE": RELIANCE, "TCS": TCS}
        if symbol.upper() not in known:
            return None
        return {
            "instrument_id": str(known[symbol.upper()]),
            "last_close": 1000.0,
            "adv": 1e10,
            "as_of": utc_now().date().isoformat(),
        }

    for module in (trade_submit, live_account):
        monkeypatch.setattr(module, "latest_quote", quote)
    monkeypatch.setattr(live_account, "_latest_marks", lambda _: {RELIANCE: Decimal(1000)})
    monkeypatch.setattr(trade_submit, "optional_connection", connection)
    monkeypatch.setattr(trade_submit, "require_armed", lambda risk, _s=None: risk.raise_if_killed())
    monkeypatch.setattr(trade_submit, "require_connected", lambda _s=None: None)
    monkeypatch.setattr(trade_risk, "results_ahead", lambda _lake: {})
    for module in (trade_submit, trade):
        monkeypatch.setattr(module, "broker_for", lambda _s=None: broker)
    broker.ledger = LiveLedger(conn)
    return broker


def request(**overrides) -> OrderRequest:
    fields = {
        "symbol": "RELIANCE",
        "side": "BUY",
        "quantity": "10",
        "reference_price": "1000",
        "equity": "999999999",
        **overrides,
    }
    return OrderRequest(**fields)


def send(**overrides):
    return trade_submit.submit_order(request(**overrides), RiskEngine())


def refused(desk, status=409, **overrides) -> set[str]:
    with pytest.raises(HTTPException) as caught:
        send(**overrides)
    assert caught.value.status_code == status
    assert desk.sent == []
    detail = caught.value.detail
    return {b["gate"] for b in detail["blocked_by"]} if isinstance(detail, dict) else set()


def states(desk) -> list[str]:
    return [r[0] for r in desk.ledger.rows("SELECT state::text FROM orders ORDER BY submitted_at")]


class TestAnAcceptableOrderGoesThroughAndIsRecorded:
    def test_it_is_sent_once_and_written_down(self, desk):
        done = send()
        assert len(desk.sent) == 1
        assert done.broker_order_id == "GRW-1"
        assert done.recorded
        assert states(desk) == ["ACKNOWLEDGED"]

    def test_holdings_can_be_sold(self, desk):
        desk.held = [holding(50)]
        send(side="SELL")
        assert desk.sent[0].side is Side.SELL


class TestEveryLimitIsEnforcedHere:
    def test_the_capital_typed_into_the_ticket_is_ignored(self, desk):
        """The request claims a hundred crore. The broker says ten lakh."""
        assert "position_size" in refused(desk, quantity="101")

    def test_what_is_already_held_counts(self, desk):
        desk.held = [holding(150)]
        assert "position_size" in refused(desk, quantity="10")

    def test_a_working_buy_counts_before_it_fills(self, desk):
        desk.book = [venue_order(quantity=Decimal(95))]
        assert "position_size" in refused(desk)

    def test_a_large_sell_is_as_large_as_a_large_buy(self, desk):
        """A negative notional was under every maximum there is."""
        desk.held = [holding(5000)]
        assert "order_notional" in refused(desk, side="SELL", quantity="600")

    def test_shares_not_held_cannot_be_sold(self, desk):
        desk.held = [holding(5)]
        assert "shares_held" in refused(desk, side="SELL")

    def test_shares_cannot_be_promised_twice(self, desk):
        desk.held = [holding(15)]
        desk.book = [venue_order(side=Side.SELL)]
        assert "shares_held" in refused(desk, side="SELL")

    def test_a_purchase_needs_cash_not_just_equity(self, desk):
        desk.cash = Decimal(5000)
        desk.held = [holding(1000)]
        assert "cash" in refused(desk, symbol="TCS")

    def test_a_limit_order_is_judged_at_its_limit(self, desk):
        """The reference looks sane; the limit is what goes to the exchange."""
        assert "price_band" in refused(desk, order_type="LIMIT", limit_price="2000")

    def test_a_loss_today_stops_new_orders(self, desk):
        desk.ledger.mark_equity(Decimal(1_100_000), utc_now() - timedelta(days=1))
        assert "daily_loss" in refused(desk)

    def test_the_budget_holds_across_requests(self, desk):
        """It reset with every order, because the counter died with the adapter."""
        for n in range(5):
            desk.answer = f"GRW-{n}"
            send(quantity="99")
        desk.sent.clear()
        assert "session_budget" in refused(desk)

    def test_a_stale_price_is_not_a_price(self, desk, monkeypatch):
        monkeypatch.setattr(trade_risk, "_sessions_missed", lambda *_: 2)
        assert "price_fresh" in refused(desk)

    def test_the_refusal_is_recorded(self, desk):
        refused(desk, quantity="101")
        rows = desk.ledger.rows("SELECT limit_name FROM risk_events WHERE decision = 'BLOCK'")
        assert ("position_size",) in rows
        assert states(desk) == []


class TestWhatCannotBeCheckedIsNotSent:
    def test_an_option_is_not_a_share(self, desk):
        """This path builds a cash order in `symbol`. An option ticket sent
        through it bought the underlying."""
        refused(desk, 422, kind="OPTION", expiry="2026-12-31", strike="1000", right="CE")

    @pytest.mark.parametrize("bad", ["10.5", "0", "-5", "ten"])
    def test_a_quantity_is_whole_and_positive(self, desk, bad):
        """10.5 used to be sent as 10."""
        refused(desk, 422, quantity=bad)

    def test_a_limit_order_names_its_limit(self, desk):
        refused(desk, 422, order_type="LIMIT")

    def test_an_unknown_name_is_not_guessed(self, desk):
        refused(desk, 404, symbol="NOTREAL")

    def test_an_unreadable_account_stops_it(self, desk):
        desk.broken = BrokerError("timeout")
        refused(desk, 502)

    def test_no_database_no_order(self, desk, monkeypatch):
        @contextmanager
        def nothing():
            yield None

        monkeypatch.setattr(trade_submit, "optional_connection", nothing)
        refused(desk, 503)

    def test_an_old_schema_says_what_to_run(self, desk, monkeypatch):
        monkeypatch.setattr(trade_submit, "pending", lambda _conn: ["007"])
        refused(desk, 503)

    def test_a_halt_recorded_elsewhere_stops_it(self, desk):
        write_engaged(desk.ledger.conn, "feed gap", "op")
        assert refused(desk) == {"kill_switch"}


class TestWhatHappensWhenTheVenueDoesNotAnswer:
    def test_a_timeout_is_a_question_and_blocks_the_next_order(self, desk):
        desk.answer = BrokerOutcomeUnknownError("timed out")
        with pytest.raises(HTTPException) as caught:
            send()
        assert caught.value.status_code == 504
        assert "Do not send it again" in caught.value.detail
        assert states(desk) == ["UNKNOWN"]
        desk.sent.clear()
        assert "unresolved_orders" in refused(desk)

    def test_an_error_nobody_expected_is_not_a_rejection(self, desk):
        """It may have been raised while reading the venue's acceptance."""
        desk.answer = KeyError("data")
        with pytest.raises(HTTPException) as caught:
            send()
        assert caught.value.status_code == 504
        assert states(desk) == ["UNKNOWN"]

    def test_a_rejection_is_an_answer(self, desk):
        desk.answer = BrokerError("margin")
        with pytest.raises(HTTPException) as caught:
            send()
        assert caught.value.status_code == 502
        assert states(desk) == ["REJECTED"]

    def test_a_double_click_sends_one_order(self, desk):
        send(client_order_id="click-0001")
        desk.sent.clear()
        refused(desk, client_order_id="click-0001")

    def test_a_placed_order_is_reported_even_if_recording_fails(self, desk, monkeypatch):
        """The exchange has it. An error page would invite a second one."""

        def lost(*_args, **_kwargs):
            raise RuntimeError("connection lost")

        monkeypatch.setattr(LiveLedger, "advance", lost)
        done = send()
        assert done.broker_order_id == "GRW-1"
        assert done.recorded is False

    def test_reconciling_settles_it_and_records_the_fill(self, desk):
        send()
        desk.held = [holding(10)]
        desk.book = [
            venue_order(filled_quantity=Decimal(10), average_price=Decimal(1001), status="EXECUTED")
        ]
        found = trade_submit.reconcile_live()
        assert (found.fills, found.unresolved, found.breaks) == (1, 0, [])
        assert states(desk) == ["FILLED"]

    def test_reconciling_an_unreadable_account_is_an_error(self, desk):
        desk.broken = BrokerError("timeout")
        with pytest.raises(HTTPException) as caught:
            trade_submit.reconcile_live()
        assert caught.value.status_code == 502

    def test_showing_the_order_book_records_fills_and_never_fails(self, desk, monkeypatch):
        send()
        filled = venue_order(filled_quantity=Decimal(10), average_price=Decimal(1001))
        trade_submit.sync_quietly([filled])
        assert states(desk) == ["FILLED"]
        monkeypatch.setattr(trade_submit, "pending", lambda _conn: ["007"])
        trade_submit.sync_quietly([filled])
        monkeypatch.setattr(trade_submit, "pending", lambda _conn: 1 / 0)
        trade_submit.sync_quietly([filled])


class TestCancel:
    def test_it_reaches_the_venue(self, desk):
        assert trade_submit.cancel_order("GRW-1", RiskEngine()) == {"cancelled": "GRW-1"}
        assert desk.cancelled == ["GRW-1"]

    def test_a_refused_cancel_is_reported(self, desk, monkeypatch):
        def no(_id):
            raise BrokerError("already filled")

        monkeypatch.setattr(desk, "cancel", no)
        with pytest.raises(HTTPException) as caught:
            trade_submit.cancel_order("GRW-1", RiskEngine())
        assert caught.value.status_code == 502


class TestThePreviewAgreesWithTheSubmit:
    @pytest.fixture
    def connected(self, desk, monkeypatch):
        ready = GateStatus(name="Broker credentials", ready=True, detail="")
        monkeypatch.setattr(trade, "credential_gate", lambda _s=None: ready)
        return desk

    def test_it_uses_the_account_when_there_is_one(self, connected):
        body = trade._preview(request(quantity="101"), RiskEngine())
        assert body.basis == "account"
        assert not body.allowed
        assert body.budget_remaining == "500000.00"

    def test_it_says_when_it_could_not(self, connected):
        connected.broken = BrokerError("timeout")
        body = trade._preview(request(), RiskEngine())
        assert body.basis == "typed"
        assert "would be refused" in body.note

    def test_it_says_when_the_database_would_refuse(self, connected, monkeypatch):
        monkeypatch.setattr(trade_submit, "pending", lambda _conn: ["007"])
        assert "migrate" in trade._preview(request(), RiskEngine()).note

    def test_a_sale_brings_cash_in(self, connected):
        connected.held = [holding(50)]
        body = trade._preview(request(side="SELL"), RiskEngine())
        assert body.notional == "10000.00"
        assert Decimal(body.cash_impact) < 0


class TestTheAccountIsReadWhole:
    def test_settled_shares_are_part_of_equity(self, desk):
        """A purchase left the balance on settlement and nothing replaced it."""
        desk.held = [holding(100, price=900)]
        account = read_account(desk)
        assert account.equity == Decimal(1_100_000)
        assert account.held == {RELIANCE: Decimal(100_000)}

    def test_an_unpriced_holding_adds_exposure_and_not_equity(self, desk):
        desk.held = [holding(10, price=500, instrument_id="NSE:UNLISTED")]
        account = read_account(desk)
        assert account.equity == Decimal(1_000_000)
        assert account.held == {"NSE:UNLISTED": Decimal(5000)}

    def test_one_company_under_two_names_is_one_position(self, desk):
        desk.held = [holding(10), holding(5, instrument_id="NSE:RELIANCE")]
        assert read_account(desk).quantities == {RELIANCE: Decimal(15)}

    def test_a_delivery_account_is_never_short(self, desk):
        desk.held = [holding(-5)]
        assert read_account(desk).quantities == {}

    def test_an_unfamiliar_status_is_treated_as_working(self, desk):
        desk.book = [venue_order(status="SOMETHING_NEW"), venue_order("B", status="REJECTED")]
        assert read_account(desk).open_orders == 1

    def test_the_display_reading_is_reused_briefly(self, desk, monkeypatch):
        monkeypatch.setattr(live_account, "broker_for", lambda _s=None: desk)
        live_account.forget_accounts()
        assert live_account.display_account("s")[1] is True
        assert live_account.display_account("s")[1] is False
        live_account.forget_accounts()


class TestSessionsMissed:
    def test_a_holiday_is_tolerated_and_a_dead_ingest_is_not(self):
        from datetime import datetime

        from core.calendars import IST

        monday = datetime(2026, 12, 28, 11, 0, tzinfo=IST)
        assert trade_risk._sessions_missed("2026-12-24", monday) == 1
        assert trade_risk._sessions_missed("2026-12-18", monday) > 1
        assert trade_risk._sessions_missed("2026-12-25", monday) == 0


class TestWhatTheBarShows:
    """Peak, drawdown and the day's result were always blank for a live account."""

    @pytest.fixture
    def connected(self, desk, monkeypatch):
        from apps.api import account_book

        ready = GateStatus(name="Broker credentials", ready=True, detail="")
        monkeypatch.setattr("apps.api.trade_gates.credential_gate", lambda _s=None: ready)
        monkeypatch.setattr(live_account, "broker_for", lambda _s=None: desk)
        monkeypatch.setattr("ops.db.optional_connection", trade_submit.optional_connection)
        monkeypatch.setattr(account_book, "_last_marks", {})
        live_account.forget_accounts()
        yield desk
        live_account.forget_accounts()

    def test_a_fall_since_yesterday_is_a_drawdown_and_a_loss(self, connected):
        from apps.api.account_book import live_snapshot

        connected.ledger.mark_equity(Decimal(1_250_000), utc_now() - timedelta(days=1))
        shown = live_snapshot()
        assert shown.equity == Decimal(1_000_000)
        assert shown.drawdown == Decimal("-0.2")
        assert shown.day_pnl == Decimal(-250_000)
        # Served from the cache a second later, and still not a blank.
        assert live_snapshot().drawdown == Decimal("-0.2")

    @pytest.mark.parametrize(
        "act", [send, lambda: trade_submit.cancel_order("GRW-1", RiskEngine())]
    )
    def test_the_bar_does_not_keep_showing_the_account_from_before(self, connected, act):
        live_account.display_account(None)
        act()
        assert live_account.display_account(None)[1] is True

    def test_a_database_failure_costs_the_drawdown_and_not_the_balance(
        self, connected, monkeypatch
    ):
        from apps.api.account_book import live_snapshot

        monkeypatch.setattr("ops.db.optional_connection", lambda: 1 / 0)
        shown = live_snapshot()
        assert shown.equity == Decimal(1_000_000)
        assert shown.drawdown is None
