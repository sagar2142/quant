"""What an order looks like on the wire — MASTER_PLAN §8, §14.1.2.

Request and response shapes for the trading routes, with their validation.
Separated from the handlers because the constraints here *are* the contract:
which side values exist, what a quantity may be, which fields a preview
promises to fill in.

**Money crosses the wire as a string.** Quantity, price and notional are
declared as `str` and parsed to `Decimal` at the edge, never bound to `float`.
A JSON number is a double by the time Pydantic sees it, and 1234.55 is not
1234.55 once it has been one -- which is exactly the rounding that shows up
later as a one-paisa reconciliation break (§14.1.2).

**A preview is not a promise.** `PreviewResponse` reports what the risk engine
said about an order that has not been sent; the same order sent a second later
is checked again against a book that may have moved.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal, InvalidOperation

from fastapi import HTTPException
from pydantic import BaseModel, Field

#: Costs charged against a preview, as a fraction of notional. Buy and sell
#: differ because STT falls on the sell side in the delivery segment.
#: record that says which ideas were actually traded.
MANUAL_STRATEGY = "manual"

BUY_COST_RATE = Decimal("0.0012")
SELL_COST_RATE = Decimal("0.0022")

__all__ = [
    "BUY_COST_RATE",
    "MANUAL_STRATEGY",
    "SELL_COST_RATE",
    "ExecutedFill",
    "FundsResponse",
    "GateStatus",
    "HeldPosition",
    "OrderRequest",
    "PreviewResponse",
    "ReconcileResponse",
    "SubmitResponse",
    "TradeStatusResponse",
    "WorkingOrder",
    "parse_decimal",
]


class OrderRequest(BaseModel):
    """One order, as the ticket sends it."""

    symbol: str = Field(min_length=1, max_length=32)
    side: str = Field(pattern="^(BUY|SELL)$")
    quantity: str = Field(description="Decimal string. Never a float (§14.1.2).")
    order_type: str = Field(default="MARKET", pattern="^(MARKET|LIMIT)$")
    limit_price: str | None = None
    #: Last traded price the ticket showed. Risk checks against it, so an order
    #: priced off a stale screen is caught rather than sent.
    reference_price: str
    #: Capital this order is sized against.
    #:
    #: Supplied by the caller rather than read from a book, because there is no
    #: book: paper trading was removed deliberately, and every percentage limit
    #: in `RiskLimits` is a fraction of equity. Defaulting it to a made-up
    #: number would make each check pass or fail for a reason unconnected to
    #: the account being traded.
    equity: str
    #: Which market this order is in. An equity order is priced on notional and
    #: an option order on premium, and they are not the same number: 10 lots of
    #: a 20-rupee option on a 500-share lot is 100,000 of premium against
    #: 6,435,000 of underlying exposure. Charging one as though it were the
    #: other is not a rounding error.
    kind: str = Field(default="EQUITY", pattern="^(EQUITY|OPTION)$")
    #: Option contract, required when `kind` is OPTION. The strike is a string
    #: for the same reason every other price here is (§14.1.2).
    expiry: str | None = None
    strike: str | None = None
    right: str | None = Field(default=None, pattern="^(CE|PE)$")
    #: Chosen by the ticket, once per order it means to place. A double click or
    #: a retried request repeats the key, and the second one is refused.
    client_order_id: str | None = Field(default=None, pattern="^[A-Za-z0-9-]{8,64}$")


class GateStatus(BaseModel):
    """One precondition for live trading, and whether it is met."""

    name: str
    ready: bool
    detail: str


class TradeStatusResponse(BaseModel):
    can_trade: bool
    mode: str
    gates: list[GateStatus]


class PreviewResponse(BaseModel):
    symbol: str
    instrument_id: str
    last_close: str
    kind: str
    #: Contracts, for an option. One lot is `lot_size` units, and NSE trades
    #: options in whole lots only.
    lot_size: str | None = None
    #: What the underlying exposure actually is, which for an option is the
    #: premium times nothing like the notional. Stated because an option that
    #: costs 100,000 in premium can carry 6,435,000 of delta-one exposure, and
    #: a ticket showing only the premium invites sizing against the wrong
    #: number.
    underlying_exposure: str | None = None
    side: str
    quantity: str
    notional: str
    estimated_costs: str
    cash_impact: str
    allowed: bool
    breaches: list[str]
    checks: list[dict[str, object]]
    #: "account" when judged against the connected broker, which is what a
    #: submit uses. "typed" when judged against the capital in the request, and
    #: then nothing about concentration or loss has been checked.
    basis: str = "typed"
    #: Why the basis is what it is, or what would stop a submit.
    note: str = ""
    budget_remaining: str | None = None


class WorkingOrder(BaseModel):
    broker_order_id: str
    instrument_id: str
    side: str
    quantity: str
    filled_quantity: str
    pending_quantity: str
    price: str | None
    status: str
    placed_at: str


class FundsResponse(BaseModel):
    """What the venue says this account can trade with.

    Every percentage limit in `RiskLimits` is a fraction of equity, so this is
    the denominator those limits are made of. Reported with its `source` so a
    reader can tell a real balance from the simulated book's cash — presenting
    both as one number is how a limit ends up sized against an invented
    account.
    """

    available: str
    used: str
    total: str
    source: str


class HeldPosition(BaseModel):
    instrument_id: str
    quantity: str
    average_price: str


class ExecutedFill(BaseModel):
    broker_fill_id: str
    broker_order_id: str
    instrument_id: str
    side: str
    quantity: str
    price: str


class SubmitResponse(BaseModel):
    order_id: str
    broker_order_id: str
    symbol: str
    side: str
    quantity: str
    submitted_at: datetime
    #: False when the exchange has the order and the local record does not.
    recorded: bool = True


class ReconcileResponse(BaseModel):
    """What comparing against the venue settled, and what it could not."""

    settled: int
    fills: int
    #: Filled at the venue with no price reported, so not yet recorded.
    unpriced: int
    unresolved: int
    #: Shares this system bought that the venue does not hold.
    breaks: list[str]


def parse_decimal(raw: str, field: str) -> Decimal:
    """Parse a Decimal, or say which field was wrong.

    Money never arrives as a float (§14.1.2), and a quantity that silently
    became zero because it failed to parse is an order nobody meant to place.
    """
    try:
        value = Decimal(raw)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"{field} is not a number: {raw!r}") from exc
    if not value.is_finite():
        raise HTTPException(status_code=422, detail=f"{field} must be finite, got {raw!r}")
    return value
