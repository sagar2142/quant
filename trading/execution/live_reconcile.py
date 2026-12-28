"""What the venue says happened to our orders — MASTER_PLAN §9, §19.

`live_ledger` writes down what was asked for. This reads the answer back: fills
as they land, orders whose submit was never acknowledged, and whether the shares
bought are still where they should be.

**The venue is the authority, and only for what it actually says.** A fill with
no reported price is left open rather than booked at a guess, and an order is
declared dead only when a full reading of today's order book does not contain
it.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from core.clock import require_utc
from core.instruments import InstrumentId
from core.orders import OrderState
from trading.execution.broker import BrokerOrder
from trading.execution.live_ledger import UNRESOLVED, LiveLedger, session_start
from trading.reconcile.positions import BreakKind, ReconciliationBreak

__all__ = [
    "CLOSED_STATUSES",
    "SyncResult",
    "close_unknown",
    "reconcile",
    "resolve_unknown",
    "sync",
]

#: An order this recent may simply still be in flight.
IN_FLIGHT = timedelta(seconds=60)

_CANCELLED = frozenset({"CANCELLED", "CANCELED"})
_REJECTED = frozenset({"REJECTED", "FAILED"})
_FILLED = frozenset({"EXECUTED", "COMPLETED", "COMPLETE", "DELIVERY_AWAITED"})

#: Venue statuses that mean an order can no longer trade. Anything outside this
#: set is treated as working: an unfamiliar word must not hide a live order.
CLOSED_STATUSES = _CANCELLED | _REJECTED | _FILLED

_OPEN_STATES = ("ACKNOWLEDGED", "PARTIALLY_FILLED", "CANCEL_REQUESTED", "UNKNOWN")


@dataclass(frozen=True)
class SyncResult:
    """What one pass over the venue's order book changed."""

    fills: int = 0
    #: Filled at the venue with no price reported. Left open rather than
    #: recorded at an invented one.
    unpriced: int = 0


def _target_state(order: BrokerOrder) -> OrderState | None:
    """The venue's word for an order, in this system's vocabulary, or None."""
    status = order.status.upper()
    if status in _REJECTED:
        return OrderState.REJECTED
    if status in _CANCELLED:
        return OrderState.CANCELLED
    if order.filled_quantity >= order.quantity:
        return OrderState.FILLED
    if order.filled_quantity > 0:
        return OrderState.PARTIALLY_FILLED
    # Said to be complete with nothing filled: contradictory, so not acted on.
    return None if status in _FILLED else OrderState.ACKNOWLEDGED


def sync(ledger: LiveLedger, venue: list[BrokerOrder], now: datetime) -> SyncResult:
    """Bring open orders into line with the venue's own order book."""
    by_id = {o.broker_order_id: o for o in venue if o.broker_order_id}
    fills = unpriced = 0
    rows = ledger.rows(
        """
        SELECT order_id, broker_order_id, filled_quantity FROM orders
        WHERE mode = 'LIVE' AND broker_order_id IS NOT NULL
          AND state::text = ANY(%(open)s) FOR UPDATE
        """,
        {"open": list(_OPEN_STATES)},
    )
    for order_id, broker_order_id, known in rows:
        theirs = by_id.get(broker_order_id)
        if theirs is None:
            continue
        if theirs.filled_quantity > known:
            if theirs.average_price is None:
                unpriced += 1
                continue
            _record_fill(ledger, order_id, theirs, Decimal(known), now)
            fills += 1
        target = _target_state(theirs)
        if target is not None:
            ledger.advance(order_id, target, f"venue reports {theirs.status}")
    return SyncResult(fills=fills, unpriced=unpriced)


def _record_fill(
    ledger: LiveLedger, order_id: uuid.UUID, theirs: BrokerOrder, known: Decimal, now: datetime
) -> None:
    """Record what filled since the last look.

    The venue gives a running total and a running average, so this slice is
    the difference of the two. The time is when it was observed: Groww
    publishes no trade times, and the id is the running total so a repeated
    poll cannot record the same shares twice.

    Charges are left at zero because the venue does not report them. They
    arrive on the contract note, and a modelled figure here would be the
    cost model agreeing with itself.
    """
    assert theirs.average_price is not None  # the caller has checked
    cumulative = theirs.filled_quantity
    paid = ledger.rows(
        "SELECT COALESCE(SUM(quantity * price), 0) FROM fills WHERE order_id = %(id)s",
        {"id": order_id},
    )[0][0]
    quantity = cumulative - known
    price = (theirs.average_price * cumulative - Decimal(paid)) / quantity
    if price <= 0:
        price = theirs.average_price
    ledger.rows(
        """
        INSERT INTO fills (order_id, broker_fill_id, quantity, price, intended_price,
                           event_time, receive_time)
        SELECT order_id, %(fill)s, %(quantity)s, %(price)s,
               COALESCE(limit_price, decision_price), %(now)s, %(now)s
        FROM orders WHERE order_id = %(id)s
        ON CONFLICT (broker_fill_id) DO NOTHING
        """,
        {
            "fill": f"{theirs.broker_order_id}:{cumulative.normalize():f}",
            "quantity": quantity,
            "price": price,
            "now": now,
            "id": order_id,
        },
    )
    ledger.rows(
        "UPDATE orders SET filled_quantity = %(filled)s WHERE order_id = %(id)s",
        {"filled": cumulative, "id": order_id},
    )


def resolve_unknown(ledger: LiveLedger, venue: list[BrokerOrder], now: datetime) -> int:
    """Settle orders whose submit was never answered, from the venue's book.

    Exactly one unclaimed match is the order. No match at all means it was
    never taken. Two matches cannot be told apart, and an order from an
    earlier day is not in today's book either way, so both stay open for a
    person to settle.
    """
    claimed = {
        r[0]
        for r in ledger.rows("SELECT broker_order_id FROM orders WHERE broker_order_id IS NOT NULL")
    }
    settled = 0
    rows = ledger.rows(
        f"""
        SELECT order_id, instrument_id, side::text, quantity FROM orders
        WHERE mode = 'LIVE' AND {UNRESOLVED}
          AND submitted_at >= %(start)s AND submitted_at < %(settled)s
        ORDER BY submitted_at
        """,  # noqa: S608 - constant
        {"start": session_start(now), "settled": require_utc(now) - IN_FLIGHT},
    )
    for order_id, instrument_id, side, quantity in rows:
        matches = [
            o
            for o in venue
            if o.broker_order_id not in claimed
            and str(o.instrument_id) == instrument_id
            and o.side.value == side
            and o.quantity == quantity
        ]
        if len(matches) > 1:
            continue
        if matches:
            found = matches[0].broker_order_id
            claimed.add(found)
            ledger.advance(order_id, OrderState.ACKNOWLEDGED, "found at the venue", found)
        else:
            ledger.advance(order_id, OrderState.REJECTED, "absent from the venue's order book")
        settled += 1
    return settled


def close_unknown(ledger: LiveLedger, order_id: uuid.UUID, reason: str, operator: str) -> bool:
    """A person states that an unanswered order never existed."""
    if not reason.strip() or not operator.strip():
        raise ValueError("closing an order requires a reason and an operator")
    open_question = ledger.rows(
        f"SELECT 1 FROM orders WHERE order_id = %(id)s AND {UNRESOLVED}",  # noqa: S608 - constant
        {"id": order_id},
    )
    if not open_question:
        return False
    ledger.advance(order_id, OrderState.REJECTED, f"closed by {operator}: {reason}")
    ledger.audit("close_unknown_order", str(order_id), operator, reason)
    return True


def reconcile(
    ledger: LiveLedger, held: dict[InstrumentId, Decimal], now: datetime
) -> list[ReconciliationBreak]:
    """Compare what these orders bought with what the venue holds (§9).

    Only a shortfall is a break. The account is also used by hand, so
    holding more than this system bought is ordinary, while holding less
    means something was sold that it does not know about.
    """
    breaks: list[ReconciliationBreak] = []
    rows = ledger.rows(
        """
        SELECT o.instrument_id,
               SUM(CASE WHEN o.side = 'BUY' THEN f.quantity ELSE -f.quantity END)
        FROM fills f JOIN orders o USING (order_id)
        WHERE o.mode = 'LIVE' GROUP BY o.instrument_id ORDER BY o.instrument_id
        """
    )
    for raw, net in rows:
        instrument_id = InstrumentId(raw)
        theirs = held.get(instrument_id, Decimal(0))
        if net > theirs:
            kind = BreakKind.QUANTITY if theirs else BreakKind.PHANTOM
            breaks.append(ReconciliationBreak(instrument_id, kind, Decimal(net), theirs))
    run_id = ledger.rows(
        """
        INSERT INTO reconciliation_runs (mode, as_of, breaks_found)
        VALUES ('LIVE', %(now)s, %(count)s) RETURNING run_id
        """,
        {"now": now, "count": len(breaks)},
    )[0][0]
    for found in breaks:
        ledger.rows(
            """
            INSERT INTO reconciliation_breaks (run_id, instrument_id, field, internal, broker,
                                               explanation)
            VALUES (%(run)s, %(instrument)s, 'quantity', %(ours)s, %(theirs)s, %(kind)s)
            """,
            {
                "run": run_id,
                "instrument": str(found.instrument_id),
                "ours": found.internal,
                "theirs": found.broker,
                "kind": found.kind.value,
            },
        )
    return breaks
