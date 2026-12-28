"""The durable record of live orders — MASTER_PLAN §9, §19, §21.

`orders`, `fills`, `risk_events` and `account_marks`, written as live orders
happen. Until this existed nothing wrote them: a real order left no local trace,
the journal that reads these tables could never show one, and the notional
budget lived on an adapter that is rebuilt for every request, so it reset with
every order it was meant to be counting.

**The row is written before the order is sent.** A crash or a timeout in between
leaves a SUBMITTED row with no venue id, which is a question someone can answer.
Written afterwards, the same crash leaves nothing at all.

**An unanswered question blocks the next order.** `usage` counts orders whose
fate is unknown, and the caller refuses to send another until reconciliation has
settled them (`live_reconcile`), because resending is how an account ends up holding double.

SQL and arithmetic only. The caller owns the connection, the transaction and
the decision; nothing here commits.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from decimal import Decimal
from typing import Any

from core.calendars import IST
from core.clock import require_utc
from core.orders import LEGAL_TRANSITIONS, OrderState
from trading.execution.orders import Order
from trading.risk.engine import RiskVerdict

__all__ = [
    "UNRESOLVED",
    "AccountMarks",
    "DuplicateOrderError",
    "LiveLedger",
    "SessionUsage",
    "session_start",
]

#: One key for every live submit, so two requests cannot both read the budget
#: before either has spent from it.
SUBMIT_LOCK = 7_301_944

#: How far back the previous balance still counts as "yesterday's close".
#: Longer than any weekend and holiday, shorter than a month away, after which
#: the difference is not one session's loss.
OPENING_REACH = timedelta(days=5)

#: Orders nobody can account for.
UNRESOLVED = "(state = 'UNKNOWN' OR (state = 'SUBMITTED' AND broker_order_id IS NULL))"


class DuplicateOrderError(RuntimeError):
    """This client key has already been used. The first order stands."""


@dataclass(frozen=True)
class SessionUsage:
    """What today's live orders have already consumed."""

    notional: Decimal
    last_minute: int
    unresolved: int


@dataclass(frozen=True)
class AccountMarks:
    """The two past balances the loss limits compare against."""

    opening_equity: Decimal
    peak_equity: Decimal


def session_start(now: datetime) -> datetime:
    """Midnight in Mumbai, which is what "today" means to the exchange."""
    local = require_utc(now).astimezone(IST)
    return datetime.combine(local.date(), time(0), tzinfo=IST)


class LiveLedger:
    """Live orders on one open connection."""

    def __init__(self, conn: Any) -> None:
        self.conn = conn

    def rows(self, sql: str, params: dict[str, object] | None = None) -> list[Any]:
        with self.conn.cursor() as cur:
            cur.execute(sql, params or {})
            return list(cur.fetchall()) if cur.description else []

    def lock(self) -> None:
        """Serialise submits until the surrounding transaction ends."""
        self.rows("SELECT pg_advisory_xact_lock(%(key)s)", {"key": SUBMIT_LOCK})

    # ── before sending ──────────────────────────────────────────────────────

    def usage(self, now: datetime) -> SessionUsage:
        """Budget, rate and unanswered orders, from every process that traded.

        A rejected order spends nothing. A cancelled one spends in full: the
        budget caps what may reach the market, and it did reach the market.
        """
        spent = self.rows(
            """
            SELECT COALESCE(SUM(quantity * decision_price) FILTER (WHERE state <> 'REJECTED'), 0),
                   COUNT(*) FILTER (WHERE submitted_at > %(minute)s)
            FROM orders WHERE mode = 'LIVE' AND submitted_at >= %(start)s
            """,
            {"minute": require_utc(now) - timedelta(minutes=1), "start": session_start(now)},
        )[0]
        open_questions = self.rows(
            f"SELECT COUNT(*) FROM orders WHERE mode = 'LIVE' AND {UNRESOLVED}"  # noqa: S608 - constant
        )[0][0]
        return SessionUsage(Decimal(spent[0]), int(spent[1]), int(open_questions))

    def mark_equity(self, equity: Decimal, now: datetime) -> AccountMarks:
        """Record today's balance and return the ones to compare it with.

        The session opens at the last balance seen before today, not at the
        first seen today: a loss taken before anyone opened the console is
        still today's loss.

        A withdrawal looks exactly like a loss from here. It halts rather than
        passes, and `rebase` is how a person says which it was.
        """
        today = require_utc(now).astimezone(IST).date()
        previous = self.rows(
            """
            SELECT last_equity, peak_equity, session_date FROM account_marks
            WHERE mode = 'LIVE' AND session_date < %(today)s
            ORDER BY session_date DESC LIMIT 1
            """,
            {"today": today},
        )
        opening, peak = equity, equity
        if previous:
            last, earlier_peak, day = previous[0]
            peak = max(equity, earlier_peak)
            if today - day <= OPENING_REACH:
                opening = last
        row = self.rows(
            """
            INSERT INTO account_marks
                (mode, session_date, opening_equity, last_equity, peak_equity, observed_at)
            VALUES ('LIVE', %(today)s, %(opening)s, %(equity)s, %(peak)s, %(now)s)
            ON CONFLICT (mode, session_date) DO UPDATE
            SET last_equity = EXCLUDED.last_equity, observed_at = EXCLUDED.observed_at,
                peak_equity = GREATEST(account_marks.peak_equity, EXCLUDED.last_equity)
            RETURNING opening_equity, peak_equity
            """,
            {"today": today, "opening": opening, "equity": equity, "peak": peak, "now": now},
        )[0]
        return AccountMarks(opening_equity=Decimal(row[0]), peak_equity=Decimal(row[1]))

    def rebase(self, reason: str, operator: str) -> int:
        """Restart the loss comparisons from the latest balance.

        For money moved out of the account. Audited, because the same command
        also clears a drawdown halt that was earned.
        """
        if not reason.strip() or not operator.strip():
            raise ValueError("a rebase requires a reason and an operator")
        changed = self.rows(
            """
            UPDATE account_marks SET opening_equity = last_equity, peak_equity = last_equity
            WHERE mode = 'LIVE' AND session_date =
                (SELECT MAX(session_date) FROM account_marks WHERE mode = 'LIVE')
            RETURNING session_date
            """
        )
        self.audit("rebase_live_peak", "account", operator, reason)
        return len(changed)

    def audit(self, action: str, entity: str, operator: str, reason: str) -> None:
        self.rows(
            """
            INSERT INTO audit_events (actor, action, entity_type, entity_id, payload)
            VALUES (%(actor)s, %(action)s, 'live_ledger', %(entity)s, %(payload)s::jsonb)
            """,
            {
                "actor": operator,
                "action": action,
                "entity": entity,
                "payload": json.dumps({"reason": reason}),
            },
        )

    def record_verdict(self, verdict: RiskVerdict, strategy_id: str, order: Order | None) -> None:
        """One row per limit that failed, or one saying none did."""
        self._ensure_strategy(strategy_id)
        failed = verdict.breaches or (None,)
        for check in failed:
            self.rows(
                """
                INSERT INTO risk_events (mode, order_id, strategy_id, decision, limit_name,
                                         observed, threshold, reasons)
                VALUES ('LIVE', %(order)s, %(strategy)s, %(decision)s, %(limit)s,
                        %(observed)s, %(threshold)s, %(reasons)s::jsonb)
                """,
                {
                    "order": order.order_id if order else None,
                    "strategy": strategy_id,
                    "decision": verdict.decision.value,
                    "limit": check.name if check else None,
                    "observed": check.observed if check else None,
                    "threshold": check.threshold if check else None,
                    "reasons": json.dumps(verdict.reasons),
                },
            )

    def _ensure_strategy(self, strategy_id: str) -> None:
        self.rows(
            """
            INSERT INTO strategies (strategy_id, name, family)
            VALUES (%(id)s, %(id)s, 'manual') ON CONFLICT DO NOTHING
            """,
            {"id": strategy_id},
        )

    def record_submitting(self, order: Order, symbol: str, decision_price: Decimal) -> None:
        """Write the order down before it is sent.

        Raises:
            DuplicateOrderError: when this client key was used before, which is
                a double-clicked button or a retry rather than a second order.
        """
        self._ensure_strategy(order.strategy_id)
        self.rows(
            """
            INSERT INTO instruments (instrument_id, symbol, asset_class, exchange, currency,
                                     tick_size)
            VALUES (%(id)s, %(symbol)s, 'EQUITY', 'NSE', 'INR', 0.05)
            ON CONFLICT DO NOTHING
            """,
            {"id": str(order.instrument_id), "symbol": symbol},
        )
        inserted = self.rows(
            """
            INSERT INTO orders (order_id, idempotency_key, mode, strategy_id, instrument_id, side,
                                order_type, quantity, limit_price, state, decision_time,
                                submitted_at, decision_price)
            VALUES (%(order_id)s, %(key)s, %(mode)s, %(strategy)s, %(instrument)s, %(side)s,
                    %(type)s, %(quantity)s, %(limit)s, %(state)s, %(decided)s, %(submitted)s,
                    %(price)s)
            ON CONFLICT (idempotency_key) DO NOTHING RETURNING order_id
            """,
            {
                "order_id": order.order_id,
                "key": order.idempotency_key,
                "mode": order.mode.value,
                "strategy": order.strategy_id,
                "instrument": str(order.instrument_id),
                "side": order.side.value,
                "type": order.order_type.value,
                "quantity": order.quantity,
                "limit": order.limit_price,
                "state": order.state.value,
                "decided": order.decision_time,
                "submitted": order.history[-1].occurred_at,
                "price": decision_price,
            },
        )
        if not inserted:
            raise DuplicateOrderError(f"client order key {order.idempotency_key} was already used")
        for step in order.history:
            self._transition(order.order_id, step.from_state, step.to_state, step.detail)

    # ── after sending ───────────────────────────────────────────────────────

    def _transition(
        self, order_id: uuid.UUID, origin: OrderState | None, target: OrderState, detail: str
    ) -> None:
        self.rows(
            """
            INSERT INTO order_transitions (order_id, from_state, to_state, detail)
            VALUES (%(order)s, %(origin)s, %(target)s, %(detail)s::jsonb)
            """,
            {
                "order": order_id,
                "origin": origin.value if origin else None,
                "target": target.value,
                "detail": json.dumps({"detail": detail}),
            },
        )

    def advance(
        self,
        order_id: uuid.UUID,
        target: OrderState,
        detail: str,
        broker_order_id: str | None = None,
    ) -> bool:
        """Move an order if the state machine allows it (§19).

        Returns whether it moved. A venue reporting something the machine does
        not permit -- a fill on an order already cancelled -- leaves the row as
        it was rather than rewriting its history to fit.
        """
        found = self.rows(
            "SELECT state::text FROM orders WHERE order_id = %(id)s FOR UPDATE", {"id": order_id}
        )
        if not found:
            return False
        origin = OrderState(found[0][0])
        if target not in LEGAL_TRANSITIONS[origin]:
            return False
        self.rows(
            """
            UPDATE orders
            SET state = %(state)s,
                broker_order_id = COALESCE(%(broker)s::text, broker_order_id),
                acknowledged_at = CASE WHEN %(state)s::order_state = 'ACKNOWLEDGED'
                                       THEN now() ELSE acknowledged_at END,
                terminal_at = CASE WHEN %(terminal)s THEN now() ELSE terminal_at END
            WHERE order_id = %(id)s
            """,
            {
                "state": target.value,
                "broker": broker_order_id,
                "terminal": target.is_terminal,
                "id": order_id,
            },
        )
        self._transition(order_id, origin, target, detail)
        return True
