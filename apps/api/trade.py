"""Order entry — MASTER_PLAN §8, §12.7, §21.

**Why this file did not exist.** Every piece of the order path was already
built: `Order` and its state machine, `RiskEngine.check`, `KiteBroker.submit`,
the kill switch, the notional budget. None of it was reachable from outside the
process, so the console could describe a market in detail and not act on one.

**Preview and submit are separate endpoints with different requirements.** A
preview is arithmetic — notional, costs, which limits the order comes near —
and needs no credentials, no live environment and no permission, so it works
today and is where the thinking happens. A submit sends real money to a real
exchange and passes every guard the system has.

**The gates are reported, not hidden.** `GET /trade/status` answers "could I
place an order right now, and if not, what exactly is missing" — environment,
live permission, credentials, kill switch. A console that greys a button out
without saying why teaches you to distrust it; one that says "KITE_ACCESS_TOKEN
is empty" tells you what to do next.

**Nothing here invents a fallback.** No simulated fills, no pretend order ids,
no demo mode that looks like trading and is not. If the chain is incomplete the
request fails with the reason (§14.1.5) — this system had simulated positions
once and they were removed, because a book you did not trade is worse than no
book at all.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException

from apps.api.accounts import SessionCookie
from apps.api.auth import ReadAccess, WriteAccess
from apps.api.panel_source import latest_quote
from apps.api.trade_account import (
    account_funds,
    broker_for,
    executed_fills,
    held_positions,
    working_orders,
)
from apps.api.trade_exposure import (
    INDUSTRY_PREFIX,
    UNCLASSIFIED,
    cluster_for,
    sector_exposure,
)
from apps.api.trade_gates import (
    live_gates,
    require_armed,
)
from apps.api.trade_models import (
    BUY_COST_RATE,
    MANUAL_STRATEGY,
    SELL_COST_RATE,
    ExecutedFill,
    FundsResponse,
    HeldPosition,
    OrderRequest,
    PreviewResponse,
    SubmitResponse,
    TradeStatusResponse,
    WorkingOrder,
    parse_decimal,
)
from apps.api.trade_options import (
    option_preview,
)
from core.clock import utc_now
from core.instruments import InstrumentId
from trading.risk.engine import RiskEngine
from trading.risk.limits import PortfolioState, ProposedOrder

if TYPE_CHECKING:  # pragma: no cover - types only; the runtime import is local
    pass

__all__ = [
    "INDUSTRY_PREFIX",
    "MANUAL_STRATEGY",
    "UNCLASSIFIED",
    "build_trade_router",
    "live_gates",
    "sector_exposure",
]

#: Group for a name NSE does not classify. Named rather than blank, because an
#: empty cluster is what made the concentration limit unfailable — every
#: unclassified order landed in the same nameless bucket as every other and the

#: Namespace for an industry-derived group, mirroring `CORRELATION_PREFIX`. The
#: two groupings answer different questions and must not be mistaken for each

#: Strategy id recorded against a hand-entered order.
#:
#: Not blank, and not the name of a researched strategy. A discretionary order
#: labelled as though a tested strategy produced it would corrupt the only

#: Indicative NSE delivery costs for the ticket's estimate, as fractions of
#: notional. Selling costs more: STT falls on the sell leg, as does stamp duty.
#:
#: The authoritative model is `engine.costs.india.NseEquityCostModel`, which
#: the backtester uses and which prices every component properly including the
#: per-scrip DP charge. This is a display estimate of the same order of
#: magnitude and is labelled as one — a ticket quoting a number that disagreed
#: with the backtester would make one of the two a liar.

#: The chain speaks CE and PE; the instrument model speaks CALL and PUT.


def estimated_costs(notional: Decimal, side: str) -> Decimal:
    """Indicative cost of one leg. See `BUY_COST_RATE`."""
    rate = BUY_COST_RATE if side == "BUY" else SELL_COST_RATE
    return (notional * rate).quantize(Decimal("0.01"))


def _preview(request: OrderRequest, risk: RiskEngine) -> PreviewResponse:
    """Risk verdict and cost for an order, sending nothing."""
    if request.kind == "OPTION":
        return option_preview(request, risk)

    quantity = parse_decimal(request.quantity, "quantity")
    reference = parse_decimal(request.reference_price, "reference_price")
    equity = parse_decimal(request.equity, "equity")
    if quantity <= 0:
        raise HTTPException(status_code=422, detail="quantity must be positive")
    if reference <= 0:
        raise HTTPException(status_code=422, detail="reference_price must be positive")
    if equity <= 0:
        raise HTTPException(status_code=422, detail="equity must be positive")

    quote = latest_quote(request.symbol)
    if quote is None:
        raise HTTPException(status_code=404, detail=f"{request.symbol.upper()} is not in the panel")
    instrument_id = InstrumentId(str(quote["instrument_id"]))
    last_close = Decimal(str(quote["last_close"]))

    # No open positions and no drawdown, because there is no book to read them
    # from. That makes this a check of the order *in isolation* — size, price
    # band, liquidity — and not of portfolio concentration, which needs
    # holdings this system does not have until a broker is connected. Said
    # plainly rather than assumed: a concentration check that always passes
    # because it sees an empty book is worse than no check at all.
    #
    # The last close and ADV are supplied, so the fat-finger band and the
    # participation limit are evaluated against real numbers rather than
    # blocking for want of an input.
    state = PortfolioState(
        equity=equity,
        cash=equity,
        peak_equity=equity,
        day_start_equity=equity,
        last_prices={instrument_id: last_close},
        adv={instrument_id: Decimal(str(quote["adv"]))},
    )
    proposed = ProposedOrder(
        strategy_id=MANUAL_STRATEGY,
        instrument_id=instrument_id,
        quantity=quantity,
        price=reference,
        multiplier=Decimal(1) if request.side == "BUY" else Decimal(-1),
        cluster=cluster_for(instrument_id),
    )
    verdict = risk.check(proposed, state)
    notional = proposed.notional
    costs = estimated_costs(notional, request.side)
    impact = notional + costs if request.side == "BUY" else costs - notional

    return PreviewResponse(
        symbol=request.symbol.upper(),
        instrument_id=str(instrument_id),
        last_close=f"{last_close:.2f}",
        kind="EQUITY",
        side=request.side,
        quantity=str(quantity),
        notional=f"{notional:.2f}",
        estimated_costs=f"{costs:.2f}",
        cash_impact=f"{impact:.2f}",
        allowed=verdict.allowed,
        breaches=list(verdict.reasons),
        checks=[{"name": c.name, "passed": c.passed, "detail": c.message} for c in verdict.checks],
    )


def _submit(request: OrderRequest, risk: RiskEngine, session: str | None = None) -> SubmitResponse:
    """Place a live order. Reached only with every gate open."""
    require_armed(risk, session)

    # Imported here, not at module scope: `KiteBroker.__post_init__` calls
    # `require_live_permission`, which raises in every non-live environment.
    # A module-scope import would make this file unimportable in development.
    from core.orders import OrderType, Side  # noqa: PLC0415
    from trading.execution.broker import BrokerError  # noqa: PLC0415
    from trading.execution.orders import Order, TradingMode  # noqa: PLC0415

    quantity = parse_decimal(request.quantity, "quantity")
    reference = parse_decimal(request.reference_price, "reference_price")
    quote = latest_quote(request.symbol)
    if quote is None:
        raise HTTPException(status_code=404, detail=f"{request.symbol.upper()} is not in the panel")
    order = Order(
        strategy_id=MANUAL_STRATEGY,
        # ISIN-keyed, never the ticker: a symbol can wear more than one ISIN
        # over its life, and an order against the wrong one is an order in the
        # wrong security (§1.1).
        instrument_id=InstrumentId(str(quote["instrument_id"])),
        side=Side.BUY if request.side == "BUY" else Side.SELL,
        quantity=quantity,
        order_type=OrderType.LIMIT if request.order_type == "LIMIT" else OrderType.MARKET,
        mode=TradingMode.LIVE,
        decision_time=utc_now(),
        limit_price=parse_decimal(request.limit_price, "limit_price")
        if request.limit_price
        else None,
    )
    broker = broker_for(session)
    try:
        broker_order_id = broker.submit(order, reference)  # type: ignore[attr-defined]
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=f"broker rejected the order: {exc}") from exc

    return SubmitResponse(
        order_id=str(order.order_id),
        broker_order_id=broker_order_id,
        symbol=request.symbol.upper(),
        side=request.side,
        quantity=str(quantity),
        submitted_at=order.decision_time,
    )


def build_trade_router(risk: RiskEngine) -> APIRouter:
    """Order entry, risk preview and broker status.

    Args:
        risk: The same engine the rest of the system uses, injected rather than
            constructed here — a second engine would carry a second kill
            switch, and engaging one would not stop the other.
    """
    router = APIRouter(prefix="/trade", tags=["trade"])

    @router.get("/status", response_model=TradeStatusResponse, dependencies=[ReadAccess])
    def status(session: SessionCookie = None) -> TradeStatusResponse:
        """Whether an order could be placed right now, and what is missing."""
        gates = live_gates(risk, session)
        armed = all(g.ready for g in gates)
        return TradeStatusResponse(
            can_trade=armed, mode="LIVE" if armed else "BLOCKED", gates=gates
        )

    @router.post("/preview", response_model=PreviewResponse, dependencies=[ReadAccess])
    def preview(request: OrderRequest) -> PreviewResponse:
        """Cost and risk verdict for an order, without sending anything."""
        return _preview(request, risk)

    @router.post("/orders", response_model=SubmitResponse, dependencies=[WriteAccess])
    def submit(request: OrderRequest, session: SessionCookie = None) -> SubmitResponse:
        """Place a live order. Every gate must be open."""
        return _submit(request, risk, session)

    @router.get("/orders", response_model=list[WorkingOrder], dependencies=[ReadAccess])
    def orders(session: SessionCookie = None) -> list[WorkingOrder]:
        """Today's order book, read from the venue."""
        return working_orders(risk, session)

    @router.get("/positions", response_model=list[HeldPosition], dependencies=[ReadAccess])
    def positions(session: SessionCookie = None) -> list[HeldPosition]:
        """What the broker believes is held — the reconciliation baseline (§9)."""
        return held_positions(risk, session)

    @router.get("/funds", response_model=FundsResponse, dependencies=[ReadAccess])
    def funds(session: SessionCookie = None) -> FundsResponse:
        """The venue's balance — the denominator every percentage limit uses."""
        return account_funds(risk, session)

    @router.get("/fills", response_model=list[ExecutedFill], dependencies=[ReadAccess])
    def fills(session: SessionCookie = None) -> list[ExecutedFill]:
        """Today's executions, as the venue reports them."""
        return executed_fills(risk, session)

    @router.delete("/orders/{broker_order_id}", dependencies=[WriteAccess])
    def cancel(broker_order_id: str, session: SessionCookie = None) -> dict[str, str]:
        """Cancel a working order at the venue."""
        require_armed(risk, session)

        from trading.execution.broker import BrokerError  # noqa: PLC0415

        broker = broker_for(session)
        try:
            broker.cancel(broker_order_id)  # type: ignore[attr-defined]
        except BrokerError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"cancelled": broker_order_id}

    return router
