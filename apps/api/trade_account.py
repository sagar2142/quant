"""Reading the live account — MASTER_PLAN §9, §21.

Working orders, held positions, available funds and executed fills, as the
broker reports them. These are reads, and they are separated from order entry
because they answer "what does the venue think is true" rather than "may this
order be sent" -- the reconciliation side of §9 rather than the risk side of §8.

**Nothing here invents a zero.** A broker that cannot answer raises, and the
adapters refuse rather than returning an empty list: "no positions" and "I
could not ask" are different facts, and reconciliation would believe the first
one. That distinction is why `BrokerFunds` exists at all instead of a plain
number defaulting to zero -- a limit sized against an invented balance either
blocks everything or trades real money on a guess.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Protocol

from fastapi import HTTPException

from apps.api.trade_gates import account_credentials, require_connected
from apps.api.trade_models import (
    ExecutedFill,
    FundsResponse,
    HeldPosition,
    WorkingOrder,
)
from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - types only; the runtime import is local
    from trading.execution.broker import (
        BrokerFill,
        BrokerFunds,
        BrokerOrder,
        BrokerPosition,
    )
    from trading.execution.orders import Order

__all__ = [
    "LiveBroker",
    "account_funds",
    "broker_for",
    "executed_fills",
    "held_positions",
    "working_orders",
]


class LiveBroker(Protocol):
    """The surface the live routes need from a broker.

    A protocol rather than the concrete class because `KiteBroker` cannot be
    imported at module scope: its constructor calls `require_live_permission`,
    which raises in every environment that is not live. Typing against the
    shape keeps the checker honest without making this file unimportable in
    development.
    """

    def orders(self) -> list[BrokerOrder]: ...

    def positions(self) -> list[BrokerPosition]: ...

    def holdings(self) -> list[BrokerPosition]: ...

    def submit(self, order: Order, reference_price: Decimal) -> str: ...

    def cancel(self, broker_order_id: str) -> None: ...

    def fills_since(self, marker: str | None) -> list[BrokerFill]: ...

    def funds(self) -> BrokerFunds: ...


def broker_for(session: str | None = None) -> LiveBroker:
    """A live broker, or an HTTP error explaining why there is not one.

    Constructed per request rather than held: `KiteBroker` carries a session
    notional budget that is deliberately exhausted rather than reset, and a
    long-lived instance behind a web process would spend that budget across
    unrelated sessions.
    """
    from core.secrets import load_broker_credentials  # noqa: PLC0415

    name = settings.broker.lower()
    # The account's own keys first, then the environment — the same order the
    # gate reports, so what the screen says is connected is what actually
    # places the order.
    credentials = account_credentials(session, name) or load_broker_credentials(name)
    if name == "groww":
        from trading.execution.groww import GrowwBroker  # noqa: PLC0415

        return GrowwBroker(credentials=credentials, instruments={})

    from trading.execution.kite import KiteBroker  # noqa: PLC0415

    return KiteBroker(credentials=credentials, instruments={})


def working_orders(session: str | None = None) -> list[WorkingOrder]:
    """Today's order book, read from the venue.

    Empty is a valid answer only when the broker actually said so. Without
    credentials this refuses rather than returning `[]`, because an empty list
    and "I could not ask" look identical on a screen and only one of them means
    you have nothing resting.
    """
    require_connected(session)
    from trading.execution.broker import BrokerError  # noqa: PLC0415

    try:
        found = broker_for(session).orders()
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    # Groww has no fills feed, so its order book is where a fill is first seen.
    from apps.api.trade_submit import sync_quietly  # noqa: PLC0415 - cycle

    sync_quietly(found)
    return [
        WorkingOrder(
            broker_order_id=o.broker_order_id,
            instrument_id=str(o.instrument_id),
            side=o.side.value,
            quantity=str(o.quantity),
            filled_quantity=str(o.filled_quantity),
            pending_quantity=str(o.pending_quantity),
            price=None if o.price is None else f"{o.price:.2f}",
            status=o.status,
            placed_at=o.placed_at,
        )
        for o in found
    ]


def held_positions(session: str | None = None) -> list[HeldPosition]:
    """What the broker believes is held — the reconciliation baseline (§9)."""
    require_connected(session)
    from trading.execution.broker import BrokerError  # noqa: PLC0415

    try:
        held = broker_for(session).positions()
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return [
        HeldPosition(
            instrument_id=str(p.instrument_id),
            quantity=str(p.quantity),
            average_price=f"{p.average_price:.2f}",
        )
        for p in held
    ]


def account_funds(session: str | None = None) -> FundsResponse:
    """The venue's own balance. Never defaulted when it cannot be read."""
    require_connected(session)
    from trading.execution.broker import BrokerError  # noqa: PLC0415

    try:
        found = broker_for(session).funds()
    except BrokerError as exc:
        # 502, not a zero. A limit computed against zero equity blocks every
        # order while looking like an ordinary flat account, and one computed
        # against a guess sizes real positions on a number nobody supplied.
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return FundsResponse(
        available=f"{found.available:.2f}",
        used=f"{found.used:.2f}",
        total=f"{found.total:.2f}",
        source=found.source,
    )


def executed_fills(session: str | None = None) -> list[ExecutedFill]:
    """Today's executions, as the venue reports them."""
    require_connected(session)
    from trading.execution.broker import BrokerCapabilityError, BrokerError  # noqa: PLC0415

    try:
        executed = broker_for(session).fills_since(None)
    except BrokerCapabilityError as exc:
        # 501, not 502. Groww publishes no trades endpoint, so this is not the
        # venue failing -- there was never a call to make. As a 502 it read as
        # an outage on every poll, which sends an operator hunting for a fault
        # that does not exist and buries the 502 that would one day be real.
        #
        # Still not an empty list: "nothing filled" is a claim this adapter
        # cannot establish, and reconciliation would believe it (§9).
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return [
        ExecutedFill(
            broker_fill_id=f.broker_fill_id,
            broker_order_id=f.broker_order_id,
            instrument_id=str(f.instrument_id),
            side=f.side.value,
            quantity=str(f.quantity),
            price=f"{f.price:.2f}",
        )
        for f in executed
    ]
