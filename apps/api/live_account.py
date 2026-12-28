"""The whole live account, in one reading -- MASTER_PLAN §8, §9.

Every percentage limit is a fraction of equity, so a wrong reading here makes
every one of them wrong together.

**Settled shares are part of the account.** Groww's positions are today's
trades; what was bought before that is a holding, and its cost has already left
the cash balance. Counting cash and positions alone made a purchase vanish
overnight: equity fell by its whole value, and the concentration limits saw an
empty book.

**Errors lean towards refusing.** A holding with no known price adds nothing to
equity and its full cost to exposure. An order with a status this module does
not recognise counts as working.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from decimal import Decimal

from apps.api.marks import _latest_marks
from apps.api.panel_source import latest_quote
from apps.api.trade_account import LiveBroker, broker_for
from core.instruments import InstrumentId
from core.orders import Side
from trading.execution.broker import BrokerOrder
from trading.execution.live_reconcile import CLOSED_STATUSES

__all__ = ["LiveAccount", "display_account", "forget_accounts", "identify", "read_account"]

#: How long a reading serves the console. The vitals bar polls every second and
#: a reading is four calls to the broker. Never used for an order.
DISPLAY_TTL_SECONDS = 15.0


@dataclass(frozen=True)
class LiveAccount:
    """Balances, shares and working orders at one moment."""

    cash: Decimal
    equity: Decimal
    #: Shares held, settled or not. Never negative: delivery cannot be short.
    quantities: dict[InstrumentId, Decimal]
    #: What those shares are worth.
    held: dict[InstrumentId, Decimal]
    #: Working buys, valued as though they fill.
    pending_buys: dict[InstrumentId, Decimal] = field(default_factory=dict)
    #: Shares already promised to working sells.
    pending_sells: dict[InstrumentId, Decimal] = field(default_factory=dict)
    #: The venue's order book for today, keyed on this system's identity.
    orders: tuple[BrokerOrder, ...] = ()
    open_orders: int = 0

    @property
    def exposure(self) -> dict[InstrumentId, Decimal]:
        """Held plus what working buys would add."""
        total = dict(self.held)
        for instrument_id, value in self.pending_buys.items():
            total[instrument_id] = total.get(instrument_id, Decimal(0)) + value
        return total

    def sellable(self, instrument_id: InstrumentId) -> Decimal:
        """Shares not already promised to another sell."""
        held = self.quantities.get(instrument_id, Decimal(0))
        return max(Decimal(0), held - self.pending_sells.get(instrument_id, Decimal(0)))


def identify(raw: InstrumentId, marks: dict[InstrumentId, Decimal]) -> InstrumentId:
    """This system's id for whatever the broker called it.

    Brokers key some rows on ISIN and some on the ticker. Left alone, one
    company would be two instruments, each under the limit.
    """
    if raw in marks:
        return raw
    quote = latest_quote(str(raw).split(":", 1)[-1])
    return raw if quote is None else InstrumentId(str(quote["instrument_id"]))


def _add(into: dict[InstrumentId, Decimal], key: InstrumentId, value: Decimal) -> None:
    into[key] = into.get(key, Decimal(0)) + value


def read_account(broker: LiveBroker) -> LiveAccount:
    """Ask the broker for everything a limit needs.

    Raises:
        BrokerError: when any part cannot be read. A partial account is not
            returned, because the missing part would read as zero.
    """
    funds = broker.funds()
    marks = _latest_marks(None)
    settled = [(identify(p.instrument_id, marks), p) for p in broker.holdings()]
    today = [(identify(p.instrument_id, marks), p) for p in broker.positions()]

    totals: dict[InstrumentId, Decimal] = {}
    costs: dict[InstrumentId, Decimal] = {}
    for key, row in (*settled, *today):
        _add(totals, key, row.quantity)
        costs[key] = max(costs.get(key, Decimal(0)), row.average_price)
    quantities = {key: total for key, total in totals.items() if total > 0}
    held = {key: total * marks.get(key, costs[key]) for key, total in quantities.items()}

    # Today's purchases are still inside `used`, so only settled shares are
    # added. Adding both would count one purchase twice and loosen every limit.
    settled_value = sum(
        (row.quantity * marks[key] for key, row in settled if key in marks), Decimal(0)
    )

    orders = tuple(
        replace(o, instrument_id=identify(o.instrument_id, marks)) for o in broker.orders()
    )
    working = [
        o for o in orders if o.pending_quantity > 0 and o.status.upper() not in CLOSED_STATUSES
    ]
    buys: dict[InstrumentId, Decimal] = {}
    sells: dict[InstrumentId, Decimal] = {}
    for order in working:
        if order.side is Side.SELL:
            _add(sells, order.instrument_id, order.pending_quantity)
            continue
        price = order.price or marks.get(order.instrument_id, Decimal(0))
        _add(buys, order.instrument_id, order.pending_quantity * price)

    return LiveAccount(
        cash=funds.available,
        equity=funds.total + settled_value,
        quantities=quantities,
        held=held,
        pending_buys=buys,
        pending_sells=sells,
        orders=orders,
        open_orders=len(working),
    )


_displayed: dict[str | None, tuple[float, LiveAccount]] = {}  # lint: allow-money-float


def display_account(session: str | None) -> tuple[LiveAccount, bool]:
    """A recent reading for the screen, and whether it was taken just now."""
    now = time.monotonic()
    cached = _displayed.get(session)
    if cached is not None and now - cached[0] < DISPLAY_TTL_SECONDS:
        return cached[1], False
    account = read_account(broker_for(session))
    _displayed[session] = (now, account)
    return account, True


def forget_accounts() -> None:
    """Drop cached readings, after an order has changed the account."""
    _displayed.clear()
