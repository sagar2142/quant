"""Shared pieces for the live-order tests."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from core.clock import utc_now
from core.instruments import InstrumentId
from core.orders import OrderState, OrderType, Side
from trading.execution.broker import BrokerFunds, BrokerOrder, BrokerPosition
from trading.execution.orders import Order, TradingMode

RELIANCE = InstrumentId("NSE:INE002A01018")
TCS = InstrumentId("NSE:INE467B01029")


class Uncommitted:
    """A connection whose commits do nothing, so the fixture can undo the test."""

    def __init__(self, conn) -> None:
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def commit(self) -> None:
        pass


def an_order(quantity: int = 10, side: Side = Side.BUY, **overrides) -> Order:
    """An order in the state it is in when it is first written down."""
    fields = {
        "strategy_id": "manual",
        "instrument_id": RELIANCE,
        "side": side,
        "quantity": Decimal(quantity),
        "order_type": OrderType.MARKET,
        "mode": TradingMode.LIVE,
        "decision_time": utc_now(),
        **overrides,
    }
    order = Order(**fields)
    order.transition(OrderState.RISK_CHECKED)
    order.transition(OrderState.SUBMITTED)
    return order


def venue_order(venue_id: str = "GRW-1", **overrides) -> BrokerOrder:
    fields = {
        "broker_order_id": venue_id,
        "instrument_id": RELIANCE,
        "side": Side.BUY,
        "quantity": Decimal(10),
        "filled_quantity": Decimal(0),
        "price": None,
        "status": "ACKED",
        "placed_at": "",
        **overrides,
    }
    return BrokerOrder(**fields)


class FakeBroker:
    """A venue with a balance, a book, and a scripted answer to a submit."""

    def __init__(self, cash: int = 1_000_000, answer: object = "GRW-1") -> None:
        self.cash = Decimal(cash)
        self.answer = answer
        self.held: list[BrokerPosition] = []
        self.book: list[BrokerOrder] = []
        self.sent: list[Order] = []
        self.cancelled: list[str] = []
        self.broken: Exception | None = None

    def funds(self) -> BrokerFunds:
        if self.broken:
            raise self.broken
        return BrokerFunds(available=self.cash, used=Decimal(0))

    def holdings(self) -> list[BrokerPosition]:
        return self.held

    def positions(self) -> list[BrokerPosition]:
        return []

    def orders(self) -> list[BrokerOrder]:
        return self.book

    def cancel(self, broker_order_id: str) -> None:
        self.cancelled.append(broker_order_id)

    def submit(self, order: Order, reference_price: Decimal) -> str:
        self.sent.append(order)
        if isinstance(self.answer, Exception):
            raise self.answer
        return str(self.answer)


def holding(quantity: int, price: int = 1000, instrument_id=RELIANCE) -> BrokerPosition:
    return BrokerPosition(instrument_id, Decimal(quantity), Decimal(price))


def minutes_ago(minutes: int) -> datetime:
    return utc_now() - timedelta(minutes=minutes)
