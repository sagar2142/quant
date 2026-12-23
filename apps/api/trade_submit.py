"""Sending a live order, and settling what became of it -- MASTER_PLAN §8, §19, §21.

**Nothing leaves without a verdict from this process.** Submit used to check
that trading was armed and then send whatever arrived; the limits ran only in
the preview, which a caller could skip. The account, the limits and the budget
are now read here, on every order, at the moment it is sent.

**Anything unreadable is a refusal.** No broker reading, no database, no recent
price: each one stops the order, because each one is a limit that would
otherwise have passed by not being looked at.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException

from apps.api.live_account import LiveAccount, forget_accounts, read_account
from apps.api.panel_source import latest_quote
from apps.api.trade_account import broker_for
from apps.api.trade_gates import require_armed, require_connected
from apps.api.trade_models import (
    MANUAL_STRATEGY,
    OrderRequest,
    ReconcileResponse,
    SubmitResponse,
)
from apps.api.trade_risk import Priced, assess, price_order
from core.clock import utc_now
from core.orders import OrderState, OrderType, Side
from ops.db import optional_connection
from ops.migrations import pending
from trading.execution.broker import BrokerError, BrokerOrder, BrokerOutcomeUnknownError
from trading.execution.live_ledger import DuplicateOrderError, LiveLedger
from trading.execution.live_reconcile import reconcile, resolve_unknown, sync
from trading.execution.orders import Order, TradingMode
from trading.risk.engine import RiskEngine, RiskVerdict
from trading.risk.kill_store import read_kill

__all__ = [
    "cancel_order",
    "order_database",
    "quoted",
    "reconcile_live",
    "submit_order",
    "sync_quietly",
]

logger = logging.getLogger("uvicorn.error")


@contextmanager
def order_database() -> Iterator[LiveLedger]:
    """The order record, or a refusal saying why there is not one."""
    with optional_connection() as conn:
        if conn is None:
            raise HTTPException(
                status_code=503,
                detail="the order database is unreachable, and an order that cannot be "
                "recorded is not sent. Start it with: docker compose up -d postgres",
            )
        if pending(conn):
            raise HTTPException(
                status_code=503,
                detail="the order database is missing a schema change. "
                "Run: python -m apps.cli.migrate --apply",
            )
        yield LiveLedger(conn)


def quoted(symbol: str) -> dict[str, object]:
    quote = latest_quote(symbol)
    if quote is None:
        raise HTTPException(status_code=404, detail=f"{symbol.upper()} is not in the panel")
    return quote


def _refusal(verdict: RiskVerdict) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail={
            "error": "refused by risk checks",
            "blocked_by": [{"gate": c.name, "detail": c.message} for c in verdict.breaches],
        },
    )


def _build(request: OrderRequest, priced: Priced) -> Order:
    order = Order(
        strategy_id=MANUAL_STRATEGY,
        # ISIN-keyed, never the ticker: a symbol can wear more than one ISIN
        # over its life, and an order against the wrong one is an order in the
        # wrong security (§1.1).
        instrument_id=priced.instrument_id,
        side=Side(request.side),
        quantity=priced.quantity,
        order_type=OrderType(request.order_type),
        mode=TradingMode.LIVE,
        decision_time=utc_now(),
        limit_price=priced.price if request.order_type == "LIMIT" else None,
        idempotency_key=request.client_order_id or uuid.uuid4().hex,
    )
    order.transition(OrderState.RISK_CHECKED, "every limit passed")
    order.transition(OrderState.SUBMITTED, "sending")
    return order


def _approve(
    request: OrderRequest, priced: Priced, risk: RiskEngine, account: LiveAccount, book: LiveLedger
) -> Order:
    """Judge the order and write it down, in one locked transaction.

    The lock is what makes the budget a budget: two requests reading it at once
    would each find room for one order and between them send two.
    """
    now = utc_now()
    book.lock()
    halt = read_kill(book.conn)
    if halt.engaged and not risk.is_killed:
        risk.engage_kill(halt.reason or "halted elsewhere", halt.engaged_by or "unknown")
    sync(book, list(account.orders), now)
    found = assess(
        priced, risk, account, (book.usage(now), book.mark_equity(account.equity, now)), now
    )
    if not found.verdict.allowed:
        book.record_verdict(found.verdict, MANUAL_STRATEGY, None)
        book.conn.commit()
        raise _refusal(found.verdict)
    order = _build(request, priced)
    book.record_submitting(order, priced.symbol, priced.price)
    book.record_verdict(found.verdict, MANUAL_STRATEGY, order)
    book.conn.commit()
    return order


def _settle(book: LiveLedger, order: Order, state: OrderState, detail: str, venue_id: str) -> bool:
    """Record what became of it. False when that failed.

    Never raises: by now the order exists or does not, and an error here must
    not replace the answer the operator is waiting for.
    """
    try:
        book.advance(order.order_id, state, detail, venue_id or None)
        book.conn.commit()
    except Exception:
        logger.exception("order %s is %s but was not recorded", order.order_id, state.value)
        return False
    return True


def _not_acknowledged(book: LiveLedger, order: Order, exc: Exception) -> HTTPException:
    """Record a send that failed, as a refusal only when it was one.

    An error nobody anticipated is not evidence the order did not go: a crash
    while reading the venue's answer happens after the venue has answered.
    """
    refused = isinstance(exc, BrokerError | PermissionError)
    if refused and not isinstance(exc, BrokerOutcomeUnknownError):
        _settle(book, order, OrderState.REJECTED, str(exc), "")
        return HTTPException(status_code=502, detail=f"broker rejected the order: {exc}")
    logger.error("order %s has no known outcome", order.order_id, exc_info=exc)
    _settle(book, order, OrderState.UNKNOWN, str(exc) or type(exc).__name__, "")
    return HTTPException(
        status_code=504,
        detail="it is not known whether this order reached the exchange. "
        f"Do not send it again; reconcile first. ({exc})",
    )


def submit_order(
    request: OrderRequest, risk: RiskEngine, session: str | None = None
) -> SubmitResponse:
    """Check, record, send, record. Any step failing stops the ones after it."""
    require_armed(risk, session)
    if request.kind != "EQUITY":
        # The rest of this path builds a cash order in `symbol`, so an option
        # ticket sent through it would have bought the underlying shares.
        raise HTTPException(
            status_code=422, detail="options can be previewed here but not sent; only equity can"
        )
    priced = price_order(request, quoted(request.symbol))
    broker = broker_for(session)
    with order_database() as book:
        try:
            order = _approve(request, priced, risk, read_account(broker), book)
        except BrokerError as exc:
            raise HTTPException(
                status_code=502, detail=f"the account could not be read, so nothing was sent: {exc}"
            ) from exc
        except DuplicateOrderError as exc:
            raise HTTPException(status_code=409, detail=f"already sent: {exc}") from exc
        try:
            venue_id = broker.submit(order, priced.price)
        except Exception as exc:
            raise _not_acknowledged(book, order, exc) from exc
        recorded = _settle(book, order, OrderState.ACKNOWLEDGED, "venue accepted", venue_id)
    forget_accounts()
    return SubmitResponse(
        order_id=str(order.order_id),
        broker_order_id=venue_id,
        symbol=priced.symbol,
        side=request.side,
        quantity=str(priced.quantity),
        submitted_at=order.decision_time,
        recorded=recorded,
    )


def cancel_order(
    broker_order_id: str, risk: RiskEngine, session: str | None = None
) -> dict[str, str]:
    """Ask the venue to cancel. Whether it did is read back from its book."""
    require_armed(risk, session)
    try:
        broker_for(session).cancel(broker_order_id)
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    forget_accounts()
    return {"cancelled": broker_order_id}


def reconcile_live(session: str | None = None) -> ReconcileResponse:
    """Settle open questions against the venue, and compare the shares (§9)."""
    require_connected(session)
    try:
        account = read_account(broker_for(session))
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    now = utc_now()
    venue = list(account.orders)
    with order_database() as book:
        book.lock()
        settled = resolve_unknown(book, venue, now)
        changed = sync(book, venue, now)
        breaks = reconcile(book, account.quantities, now)
        unresolved = book.usage(now).unresolved
        book.conn.commit()
    return ReconcileResponse(
        settled=settled,
        fills=changed.fills,
        unpriced=changed.unpriced,
        unresolved=unresolved,
        breaks=[b.format().strip() for b in breaks],
    )


def sync_quietly(venue: list[BrokerOrder]) -> None:
    """Record fills seen while the order book was being displayed.

    Best effort: the screen is showing the venue's own rows either way, and the
    next submit or reconcile takes the same step where it does matter.
    """
    try:
        with order_database() as book:
            sync(book, venue, utc_now())
            book.conn.commit()
    except HTTPException as exc:
        logger.warning("fills not recorded: %s", exc.detail)
    except Exception:
        logger.exception("fills not recorded")
