"""The two commands an operator runs when the order record needs a decision."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal

import pytest

from apps.cli import live_account as cli
from apps.cli import migrate
from core.clock import utc_now
from core.orders import OrderState
from ops.migrations import pending
from tests.live_helpers import RELIANCE, Uncommitted, an_order
from trading.execution.live_ledger import LiveLedger

pytestmark = pytest.mark.integration


@pytest.fixture
def ledger(db, monkeypatch):
    conn = Uncommitted(db)
    with db.cursor() as cur:
        for table in ("risk_events", "fills", "order_transitions", "orders", "account_marks"):
            cur.execute(f"DELETE FROM {table}")

    @contextmanager
    def connection():
        yield conn

    for module in (cli, migrate):
        monkeypatch.setattr(module, "optional_connection", connection)
    return LiveLedger(conn)


def test_status_lists_what_is_unresolved(ledger, capsys):
    order = an_order()
    ledger.record_submitting(order, "RELIANCE", Decimal(1000))
    ledger.advance(order.order_id, OrderState.UNKNOWN, "timed out")
    assert cli.run([]) == 0
    assert str(order.order_id) in capsys.readouterr().out
    assert order.instrument_id == RELIANCE


def test_closing_an_unknown_order_frees_the_next_one(ledger):
    order = an_order()
    ledger.record_submitting(order, "RELIANCE", Decimal(1000))
    ledger.advance(order.order_id, OrderState.UNKNOWN, "timed out")
    code = cli.run(
        ["--close-unknown", str(order.order_id), "--reason", "not in the app", "--operator", "op"]
    )
    assert code == 0
    assert ledger.usage(utc_now()).unresolved == 0


def test_a_withdrawal_can_be_told_apart_from_a_loss(ledger):
    ledger.mark_equity(Decimal(1_000_000), utc_now())
    ledger.mark_equity(Decimal(800_000), utc_now())
    assert cli.run(["--rebase", "moved to savings", "--operator", "op"]) == 0
    assert ledger.mark_equity(Decimal(800_000), utc_now()).peak_equity == Decimal(800_000)


def test_a_decision_without_a_name_is_refused(ledger):
    ledger.mark_equity(Decimal(1_000_000), utc_now())
    assert cli.run(["--rebase", "moved to savings"]) == 1


@pytest.mark.parametrize("command", [cli, migrate])
def test_an_old_schema_is_named_and_not_worked_around(ledger, monkeypatch, capsys, command):
    from ops.migrations import MIGRATIONS

    monkeypatch.setattr(command, "pending", lambda _c: [MIGRATIONS / "007_live_orders.sql"])
    assert command.run([]) == 1
    assert "migrate --apply" in capsys.readouterr().out


def test_the_schema_is_reported_current(ledger, capsys):
    assert pending(ledger.conn) == []
    assert migrate.run([]) == 0
    assert "current" in capsys.readouterr().out
