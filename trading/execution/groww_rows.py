"""Groww's JSON, turned into this system's types — MASTER_PLAN §1.1, §14.1.2.

Parsing kept apart from transport. The broker above owns the session, the
token and the retry; everything here is a pure function from a decoded
response to a list of dataclasses, which is what makes the shapes testable
without a network or a credential.

**Identity comes from the ISIN, never the symbol, wherever Groww supplies one**
(§1.1). A row without one falls back to the trading symbol, which is visibly
different rather than silently wrong.

**Money is `Decimal` and statistics are `float`** (§14.1.2). Prices and
quantities that settle go through `as_decimal`; historical OHLCV does not,
because nothing in a candle is ever paid or reconciled.
"""

from __future__ import annotations

from decimal import Decimal

from core.instruments import InstrumentId
from core.orders import OrderType, Side
from trading.execution.broker import BrokerError, BrokerFunds, BrokerOrder, BrokerPosition
from trading.execution.orders import Order

#: A Groww candle is a six-element array. A row of another shape is skipped
#: rather than padded: a candle with an invented close is worse than no candle.
CANDLE_FIELDS = 6

#: Groww's vocabulary. Mapped explicitly so a rename upstream is a failure here
#: rather than a silently wrong order type.
_ORDER_TYPES: dict[OrderType, str] = {
    OrderType.MARKET: "MARKET",
    OrderType.LIMIT: "LIMIT",
    OrderType.STOP: "SL_M",
    OrderType.STOP_LIMIT: "SL",
}

_SIDES: dict[Side, str] = {Side.BUY: "BUY", Side.SELL: "SELL"}

#: Cash equities. `CNC` is delivery; `MIS` would be intraday and is not offered
#: here, because an intraday product squares off automatically at the close and
#: nothing in this system is modelling that.
SEGMENT_CASH = "CASH"
PRODUCT_DELIVERY = "CNC"
VALIDITY_DAY = "DAY"

__all__ = [
    "CANDLE_FIELDS",
    "SEGMENT_CASH",
    "as_decimal",
    "order_payload",
    "parse_candles",
    "parse_funds",
    "parse_holdings",
    "parse_orders",
    "parse_positions",
    "rows_of",
]


def rows_of(body: dict[str, object], *keys: str) -> list[dict[str, object]]:
    """Pull a list of rows out of a response, whichever key holds it.

    Groww nests payloads under `payload`, and the inner key differs per
    endpoint. Tried in order rather than assumed, and an unrecognised shape
    returns nothing rather than raising: a portfolio screen that cannot parse
    one endpoint should still render the rest.
    """
    payload = body.get("payload")
    source = payload if isinstance(payload, dict) else body
    for key in keys:
        found = source.get(key)
        if isinstance(found, list):
            return [row for row in found if isinstance(row, dict)]
    return []


def as_decimal(value: object) -> Decimal:
    """A JSON number as a Decimal (§14.1.2). Missing reads as zero."""
    if value is None:
        return Decimal(0)
    try:
        return Decimal(str(value))
    except (ArithmeticError, TypeError, ValueError):
        return Decimal(0)


def order_payload(order: Order, symbol: str, exchange: str) -> dict[str, object]:
    """An order in the shape `/order/create` takes."""
    # The one float cast on a money value in this module, and it sits at the
    # JSON boundary where a Decimal cannot go. Lossless for the prices that
    # exist: json.dumps emits repr(float), the shortest string that
    # round-trips, so 2400.05 reaches the broker as "2400.05". Verified across
    # paise-precision INR prices — none altered. The value is Decimal
    # everywhere up to this line.
    wire_price = float(order.limit_price) if order.limit_price else 0  # lint: allow-money-float
    return {
        "trading_symbol": symbol,
        "quantity": int(order.quantity),
        "validity": VALIDITY_DAY,
        "exchange": exchange,
        "segment": SEGMENT_CASH,
        "product": PRODUCT_DELIVERY,
        "order_type": _ORDER_TYPES[order.order_type],
        "transaction_type": _SIDES[order.side],
        # Groww wants a price field even for a market order, where it is
        # ignored. Sent as 0 rather than omitted, which the API rejects.
        "price": wire_price,
    }


def parse_positions(rows: list[dict[str, object]], exchange: str) -> list[BrokerPosition]:
    """Net exposure Groww believes the account holds. The reconciliation baseline (§9)."""
    held: list[BrokerPosition] = []
    for row in rows:
        quantity = as_decimal(row.get("quantity"))
        if quantity == 0:
            continue
        isin = str(row.get("symbol_isin") or "").strip()
        symbol = str(row.get("trading_symbol") or "").strip()
        held.append(
            BrokerPosition(
                instrument_id=InstrumentId(f"{exchange}:{isin or symbol}"),
                quantity=quantity,
                # `net_price` is Groww's average for the net position.
                average_price=as_decimal(row.get("net_price") or row.get("credit_price")),
            )
        )
    return held


def parse_holdings(rows: list[dict[str, object]], exchange: str) -> list[BrokerPosition]:
    """Demat holdings, which are not the same thing as positions.

    A position is today's net exposure; a holding is what is in the demat
    account. They differ for anything bought today and not yet settled, and
    conflating them would show a T+1 purchase as already delivered.
    """
    return [
        BrokerPosition(
            instrument_id=InstrumentId(
                f"{exchange}:{row.get('isin') or row.get('trading_symbol')}"
            ),
            quantity=as_decimal(row.get("quantity")),
            average_price=as_decimal(row.get("average_price")),
        )
        for row in rows
        if as_decimal(row.get("quantity")) != 0
    ]


def parse_candles(  # lint: allow-money-float
    body: dict[str, object],
) -> list[tuple[int, float, float, float, float, float]]:
    """Historical OHLCV, as float64 by §14.1.2.

    Nothing in this list is ever paid or reconciled -- it feeds charts and
    indicators -- so the statistic type is the right one here.
    """
    payload = body.get("payload")
    source = payload if isinstance(payload, dict) else body
    rows = source.get("candles") if isinstance(source, dict) else None
    if not isinstance(rows, list):
        return []
    out: list[tuple[int, float, float, float, float, float]] = []  # lint: allow-money-float
    for row in rows:
        if not isinstance(row, list) or len(row) < CANDLE_FIELDS:
            continue
        try:
            out.append(
                (
                    int(row[0]),
                    float(row[1]),  # lint: allow-money-float
                    float(row[2]),  # lint: allow-money-float
                    float(row[3]),  # lint: allow-money-float
                    float(row[4]),  # lint: allow-money-float
                    float(row[5]),  # lint: allow-money-float
                )
            )
        except (TypeError, ValueError):
            continue
    return out


def _average_price(row: dict[str, object]) -> Decimal | None:
    """What the filled part traded at. Unfilled orders report zero, not a price."""
    price = as_decimal(row.get("average_fill_price"))
    return price if price > 0 else None


def parse_orders(rows: list[dict[str, object]], exchange: str) -> list[BrokerOrder]:
    """Today's order book, as Groww reports it."""
    return [
        BrokerOrder(
            broker_order_id=str(row.get("groww_order_id") or row.get("order_id") or ""),
            instrument_id=InstrumentId(f"{exchange}:{row.get('trading_symbol', '')}"),
            side=Side.BUY if str(row.get("transaction_type")) == "BUY" else Side.SELL,
            quantity=as_decimal(row.get("quantity")),
            filled_quantity=as_decimal(row.get("filled_quantity")),
            # A market order has no price of its own; None says so rather than
            # reporting a zero that reads as "free".
            price=as_decimal(row.get("price")) if row.get("price") else None,
            # Passed through verbatim. A venue vocabulary that does not fit the
            # local state machine should be visible as itself, not coerced into
            # the nearest match.
            status=str(row.get("order_status") or row.get("status") or "UNKNOWN"),
            placed_at=str(row.get("created_at") or ""),
            average_price=_average_price(row),
        )
        for row in rows
    ]


def _first(block: dict[str, object], *names: str) -> object | None:
    """The first name present with a value. Absent and null are both a miss."""
    for name in names:
        found = block.get(name)
        if found is not None:
            return found
    return None


def parse_funds(body: dict[str, object]) -> BrokerFunds:
    """Available margin out of `/margins/detail/user`.

    Groww nests the equity figures under their own keys and the shape has moved
    before, so every one is read defensively and a missing available balance is
    an error rather than a zero -- a limit sized against zero blocks
    everything, and one sized against a guess trades real money on an invented
    denominator.
    """
    inner = body.get("payload")
    payload = inner if isinstance(inner, dict) else body
    equity = payload.get("equity_margin_details")
    block = equity if isinstance(equity, dict) else payload
    # `cnc_balance_available` and `cnc_margin_used` are what Groww actually
    # returns, and CNC is what this system trades -- delivery, never MIS, which
    # squares off at the close and nothing here models that (§8). The older
    # names are kept as fallbacks because the shape has moved before and a
    # rename upstream should degrade to the next candidate rather than to zero.
    #
    # Read against a live response: the equity block holds net_equity_margin_used,
    # cnc_margin_used, mis_margin_used, cnc_balance_available and
    # mis_balance_available. None of the names this looked for were among them,
    # so every funds read raised and the console reported no account at all.
    available = _first(block, "cnc_balance_available", "net_available_margin", "available_margin")
    used = _first(block, "cnc_margin_used", "net_equity_margin_used", "used_margin")
    if available is None:
        raise BrokerError(f"Groww returned no available margin: {sorted(block)}")
    return BrokerFunds(
        available=Decimal(str(available)),
        used=Decimal(str(used or 0)),
        source="groww:equity",
    )
