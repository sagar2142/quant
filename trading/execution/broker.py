"""Broker adapter interface and the paper implementation — MASTER_PLAN §18, §20.

**Paper trading uses the identical code path as live.** Strategy, sizing, risk,
order state machine, reconciliation — all the same objects. The single
substitution is at the last possible moment: `PaperBroker` simulates the fill
instead of sending it to a venue. Anything less than that and paper results
stop being evidence about the live system, which defeats the entire point of
running paper for six weeks (§M9 gate).

That constraint is what makes paper-versus-backtest drift meaningful, and drift
is the single most informative metric the system produces (§35).

**The live adapter refuses to exist unless explicitly enabled.** Both
`env=live` and `live_enabled=true` are required, and the check lives in the
constructor rather than in the send path, so a misconfigured process fails at
startup instead of on its first order.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol, runtime_checkable

from core.clock import utc_now
from core.instruments import Instrument, InstrumentId
from core.orders import OrderState, Side
from trading.execution.orders import Order, TradingMode

__all__ = [
    "SESSION_NOTIONAL_BUDGET",
    "BrokerAdapter",
    "BrokerCapabilityError",
    "BrokerError",
    "BrokerFill",
    "BrokerFunds",
    "BrokerOrder",
    "BrokerOutcomeUnknownError",
    "BrokerPosition",
    "PaperBroker",
    "is_refusal",
]

#: Most a live session may transact before refusing everything. A circuit
#: breaker against a loop that passes every per-order check individually.
SESSION_NOTIONAL_BUDGET = Decimal(500_000)


class BrokerError(RuntimeError):
    """The venue rejected or failed to process a request.

    Never swallowed (§14.1.5): a silently dropped order leaves the system
    believing it holds a position it does not.
    """


class BrokerCapabilityError(BrokerError):
    """The venue does not offer this at all — distinct from failing at it.

    A `BrokerError` means the request was made and did not work: a rejection,
    a timeout, a bad response. This means there was never anything to call.
    Groww publishes no trades endpoint, so fills cannot be read from it in any
    circumstance, and reporting that as a venue failure sends an operator
    looking for an outage that is not there. It also buries a real failure:
    once every poll logs the same error, the one that matters looks like the
    rest of them.

    Still an error rather than an empty answer. "Nothing filled" is a claim,
    and reconciliation would believe it (§9, §14.1.5).
    """


def is_refusal(status_code: int) -> bool:
    """Whether an HTTP status means the venue declined and did nothing.

    408 is the exception among the 4xx: the server gave up waiting, which says
    nothing about whether it had already acted.
    """
    return 400 <= status_code < 500 and status_code != 408  # noqa: PLR2004


class BrokerOutcomeUnknownError(BrokerError):
    """An order was sent and nobody can say whether the venue took it.

    A timeout, a server error, or an acceptance carrying no id. Distinct from a
    rejection because the two call for opposite responses: a rejected order may
    be sent again, and resending one of these is how an account ends up holding
    double (§19). Only the venue's own order book settles it.
    """


@dataclass(frozen=True)
class BrokerFill:
    """A fill as the venue reports it."""

    broker_fill_id: str
    broker_order_id: str
    instrument_id: InstrumentId
    side: Side
    quantity: Decimal
    price: Decimal
    fees: Decimal
    event_time: object


@dataclass(frozen=True)
class BrokerOrder:
    """A working order as the venue reports it.

    **The venue is the authority on what is live, not this process.** An order
    can be rejected, partially filled or cancelled by the exchange between
    submission and the next time anyone looks, so a local list of "what I sent"
    is a record of intent and not of state. Reading it back is the only way to
    know what is actually resting.

    `status` is passed through verbatim rather than mapped onto `OrderState`.
    A venue vocabulary that does not fit the local state machine should be
    visible as itself, not silently coerced into the nearest match (§14.1.5).
    """

    broker_order_id: str
    instrument_id: InstrumentId
    side: Side
    quantity: Decimal
    filled_quantity: Decimal
    price: Decimal | None
    status: str
    placed_at: str
    #: Average price of the filled part. None when the venue did not say, which
    #: is not zero: a fill recorded at a price nobody reported is an invention.
    average_price: Decimal | None = None

    @property
    def pending_quantity(self) -> Decimal:
        """What is still resting at the venue."""
        return self.quantity - self.filled_quantity


@dataclass(frozen=True)
class BrokerPosition:
    """A position as the venue reports it. The truth reconciliation compares to."""

    instrument_id: InstrumentId
    quantity: Decimal
    average_price: Decimal


@dataclass(frozen=True)
class BrokerFunds:
    """What the venue says is available, and what it says is committed.

    **Every percentage limit in `RiskLimits` is a fraction of equity**, so this
    is the number those limits are actually made of. Sized against a figure
    somebody typed instead, `max_position_pct` and the drawdown ladder are
    arithmetic on an invented denominator — they will pass or fail for reasons
    unconnected to the account being traded.

    `available` is what a new order may consume; `used` is margin already
    committed. Their sum is not necessarily equity: unrealised profit on an
    open position moves one venue's numbers and not another's, and this is
    reported as each venue reports it rather than reconciled into a definition
    no broker uses.
    """

    available: Decimal
    used: Decimal
    #: The venue's own word for this figure, kept so a screen can say where the
    #: number came from rather than presenting every broker's arithmetic as one.
    source: str = ""

    @property
    def total(self) -> Decimal:
        return self.available + self.used


@runtime_checkable
class BrokerAdapter(Protocol):
    """What every venue must provide.

    Deliberately small. A wide interface tempts strategies into venue-specific
    behaviour, and the whole point of §1.4 is that adding a market should be a
    plugin rather than a rewrite.
    """

    @property
    def mode(self) -> TradingMode: ...

    def submit(self, order: Order, reference_price: Decimal) -> str:
        """Send an order. Returns the venue's order id.

        Raises:
            BrokerError: if the venue rejected it.
        """

    def cancel(self, broker_order_id: str) -> None: ...

    def positions(self) -> list[BrokerPosition]:
        """What the venue believes is held. The reconciliation baseline."""

    def fills_since(self, marker: str | None) -> list[BrokerFill]: ...

    def funds(self) -> BrokerFunds:
        """Cash the venue will let this account trade with.

        Raises:
            BrokerError: if the venue cannot say. Never a zero — a limit
                computed against zero equity blocks every order, and a limit
                computed against a guess is worse.
        """


@dataclass
class PaperBroker:
    """Simulated venue against live prices.

    Fills at the reference price plus a configurable slippage, immediately and
    in full. That is optimistic on both counts — real venues partial-fill and
    real fills arrive late — and the optimism is deliberate: paper is meant to
    exercise the *plumbing*, and drift against backtest expectations is what
    reveals whether the fill assumptions were sound.

    Args:
        slippage_bps: Adverse price movement applied to every fill.
        reject_rate: Fraction of orders to reject, for exercising the rejection
            path. Zero by default; set it to make sure the error handling is
            real rather than theoretical.
    """

    instruments: dict[InstrumentId, Instrument]
    slippage_bps: Decimal = Decimal(2)
    _fills: list[BrokerFill] = field(default_factory=list)
    _positions: dict[InstrumentId, BrokerPosition] = field(default_factory=dict)
    _submitted: dict[str, Order] = field(default_factory=dict)

    @property
    def mode(self) -> TradingMode:
        return TradingMode.PAPER

    def submit(self, order: Order, reference_price: Decimal) -> str:
        if order.mode is not TradingMode.PAPER:
            raise BrokerError(
                f"PaperBroker refuses a {order.mode.value} order — "
                "mode mismatches are how a live order reaches a simulator"
            )
        if reference_price <= 0:
            raise BrokerError(f"reference price must be positive, got {reference_price}")

        instrument = self.instruments.get(order.instrument_id)
        if instrument is None:
            raise BrokerError(f"unknown instrument {order.instrument_id}")

        broker_order_id = f"paper-{uuid.uuid4().hex[:12]}"
        self._submitted[broker_order_id] = order
        order.broker_order_id = broker_order_id

        # Drive the real state machine (§19). A simulator that fills an order
        # while leaving it in CREATED means six weeks of paper never exercise
        # the lifecycle that live trading depends on — and `cancel` below
        # becomes unreachable, since CREATED has no legal path to CANCELLED.
        self._advance(order)

        fill_price = instrument.round_to_tick(self._apply_slippage(order, reference_price))
        self._fills.append(
            BrokerFill(
                broker_fill_id=f"pf-{uuid.uuid4().hex[:12]}",
                broker_order_id=broker_order_id,
                instrument_id=order.instrument_id,
                side=order.side,
                quantity=order.quantity,
                price=fill_price,
                fees=Decimal(0),
                event_time=utc_now(),
            )
        )
        self._apply_to_positions(order, fill_price)
        return broker_order_id

    @staticmethod
    def _advance(order: Order) -> None:
        """Walk CREATED -> RISK_CHECKED -> SUBMITTED -> ACKNOWLEDGED.

        Stops at ACKNOWLEDGED rather than filling the order object here: the
        fill is reported through `fills_since`, and the caller applies it. That
        is the same split a live venue imposes, and it is what lets `cancel`
        exist at all — an acknowledged order is the only kind a venue can
        cancel.

        Only a CREATED order is walked. Anything further along has already been
        submitted, and re-walking it would raise on an illegal transition,
        turning a harmless duplicate submit into a crash mid-rebalance.
        """
        if order.state is not OrderState.CREATED:
            return
        for state in (OrderState.RISK_CHECKED, OrderState.SUBMITTED, OrderState.ACKNOWLEDGED):
            order.transition(state, "paper venue")

    def _apply_slippage(self, order: Order, reference: Decimal) -> Decimal:
        """Move the price against the trader, always."""
        drift = reference * self.slippage_bps / Decimal(10_000)
        return reference + drift * order.side.sign

    def _apply_to_positions(self, order: Order, price: Decimal) -> None:
        existing = self._positions.get(order.instrument_id)
        delta = order.quantity * order.side.sign

        if existing is None:
            self._positions[order.instrument_id] = BrokerPosition(order.instrument_id, delta, price)
            return

        combined = existing.quantity + delta
        if combined == 0:
            self._positions.pop(order.instrument_id)
            return
        # Weighted average only when adding in the same direction; a reduction
        # leaves the entry price alone.
        if (existing.quantity > 0) == (delta > 0):
            average = (existing.average_price * abs(existing.quantity) + price * abs(delta)) / abs(
                combined
            )
        else:
            average = existing.average_price
        self._positions[order.instrument_id] = BrokerPosition(
            order.instrument_id, combined, average
        )

    def cancel(self, broker_order_id: str) -> None:
        order = self._submitted.get(broker_order_id)
        if order is None:
            raise BrokerError(f"unknown order {broker_order_id}")
        if order.state.is_terminal:
            raise BrokerError(f"order {broker_order_id} is already {order.state.value}")
        order.transition(OrderState.CANCELLED, "cancelled at paper venue")

    def positions(self) -> list[BrokerPosition]:
        return sorted(self._positions.values(), key=lambda p: p.instrument_id)

    def fills_since(self, marker: str | None) -> list[BrokerFill]:
        """Fills after `marker`, or all of them when it is None."""
        if marker is None:
            return list(self._fills)
        ids = [f.broker_fill_id for f in self._fills]
        if marker not in ids:
            return list(self._fills)
        return self._fills[ids.index(marker) + 1 :]

    def funds(self) -> BrokerFunds:
        """Refuses, because this broker does not hold the cash.

        Raises:
            BrokerError: always.

        The simulated account's cash lives in `Portfolio`, which the cycle owns
        and the console already reads. This class stands in for a *venue* — it
        knows what it thinks is held and nothing about the balance behind it.
        Returning zero here would be the worst option available: every
        percentage limit is a fraction of equity, so a zero denominator blocks
        every order while looking like an ordinary flat account.
        """
        raise BrokerError(
            "the simulated broker holds no cash; the paper account's balance is in "
            "Portfolio, not the venue"
        )

    def inject_position(self, position: BrokerPosition) -> None:
        """Force a position, bypassing the order path.

        Exists to simulate the discrepancies reconciliation is meant to catch.
        Nothing in normal operation calls it.
        """
        self._positions[position.instrument_id] = position
