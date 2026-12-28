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

from fastapi import APIRouter, HTTPException

from apps.api.accounts import SessionCookie
from apps.api.auth import ReadAccess, WriteAccess
from apps.api.live_account import read_account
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
    sector_exposure,
)
from apps.api.trade_gates import (
    credential_gate,
    live_gates,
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
    ReconcileResponse,
    SubmitResponse,
    TradeStatusResponse,
    WorkingOrder,
    parse_decimal,
)
from apps.api.trade_options import (
    option_preview,
)
from apps.api.trade_risk import Assessment, Priced, assess, price_order, proposed_order
from apps.api.trade_submit import (
    cancel_order,
    order_database,
    quoted,
    reconcile_live,
    submit_order,
)
from core.clock import utc_now
from trading.execution.broker import BrokerError
from trading.risk.engine import RiskEngine
from trading.risk.limits import PortfolioState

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


def _typed_state(request: OrderRequest, priced: Priced) -> PortfolioState:
    """An otherwise empty account holding the capital in the request.

    A check of the order in isolation — size, price band, liquidity — and not of
    concentration or loss, which need holdings and a history. The response says
    which basis was used, because a concentration check that passes for want of
    a book must not read as one that passed.
    """
    equity = parse_decimal(request.equity, "equity")
    if equity <= 0:
        raise HTTPException(status_code=422, detail="equity must be positive")
    return PortfolioState(
        equity=equity,
        cash=equity,
        peak_equity=equity,
        day_start_equity=equity,
        last_prices={priced.instrument_id: priced.last_close},
        adv={priced.instrument_id: priced.adv},
    )


def _account_verdict(
    priced: Priced, risk: RiskEngine, session: str | None
) -> tuple[Assessment | None, str]:
    """The verdict a submit would reach now, or None and why there is not one."""
    if not credential_gate(session).ready:
        return None, "no broker connected"
    now = utc_now()
    try:
        account = read_account(broker_for(session))
        with order_database() as book:
            # Read only: nothing here is committed, so a preview does not open
            # the day's loss accounting.
            ledger = (book.usage(now), book.mark_equity(account.equity, now))
    except BrokerError as exc:
        return None, f"the account could not be read, so a submit would be refused: {exc}"
    except HTTPException as exc:
        return None, f"a submit would be refused: {exc.detail}"
    return assess(priced, risk, account, ledger, now), ""


def _preview(
    request: OrderRequest, risk: RiskEngine, session: str | None = None
) -> PreviewResponse:
    """Risk verdict and cost for an order, sending nothing."""
    if request.kind == "OPTION":
        return option_preview(request, risk)

    priced = price_order(request, quoted(request.symbol))
    typed = _typed_state(request, priced)
    found, note = _account_verdict(priced, risk, session)
    verdict = found.verdict if found else risk.check(proposed_order(priced), typed)
    notional = priced.notional
    costs = estimated_costs(notional, request.side)
    impact = notional + costs if request.side == "BUY" else costs - notional

    return PreviewResponse(
        symbol=priced.symbol,
        instrument_id=str(priced.instrument_id),
        last_close=f"{priced.last_close:.2f}",
        kind="EQUITY",
        side=request.side,
        quantity=str(priced.quantity),
        notional=f"{notional:.2f}",
        estimated_costs=f"{costs:.2f}",
        cash_impact=f"{impact:.2f}",
        allowed=verdict.allowed,
        breaches=list(verdict.reasons),
        checks=[{"name": c.name, "passed": c.passed, "detail": c.message} for c in verdict.checks],
        basis="account" if found else "typed",
        note=note,
        budget_remaining=f"{found.budget_remaining:.2f}" if found else None,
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
    def preview(request: OrderRequest, session: SessionCookie = None) -> PreviewResponse:
        """Cost and risk verdict for an order, without sending anything."""
        return _preview(request, risk, session)

    @router.post("/orders", response_model=SubmitResponse, dependencies=[WriteAccess])
    def submit(request: OrderRequest, session: SessionCookie = None) -> SubmitResponse:
        """Place a live order. Every gate open, every limit passed."""
        return submit_order(request, risk, session)

    @router.post("/reconcile", response_model=ReconcileResponse, dependencies=[WriteAccess])
    def reconcile(session: SessionCookie = None) -> ReconcileResponse:
        """Settle unanswered orders and record fills, from the venue's book."""
        return reconcile_live(session)

    @router.get("/orders", response_model=list[WorkingOrder], dependencies=[ReadAccess])
    def orders(session: SessionCookie = None) -> list[WorkingOrder]:
        """Today's order book, read from the venue."""
        return working_orders(session)

    @router.get("/positions", response_model=list[HeldPosition], dependencies=[ReadAccess])
    def positions(session: SessionCookie = None) -> list[HeldPosition]:
        """What the broker believes is held — the reconciliation baseline (§9)."""
        return held_positions(session)

    @router.get("/funds", response_model=FundsResponse, dependencies=[ReadAccess])
    def funds(session: SessionCookie = None) -> FundsResponse:
        """The venue's balance — the denominator every percentage limit uses."""
        return account_funds(session)

    @router.get("/fills", response_model=list[ExecutedFill], dependencies=[ReadAccess])
    def fills(session: SessionCookie = None) -> list[ExecutedFill]:
        """Today's executions, as the venue reports them."""
        return executed_fills(session)

    @router.delete("/orders/{broker_order_id}", dependencies=[WriteAccess])
    def cancel(broker_order_id: str, session: SessionCookie = None) -> dict[str, str]:
        """Cancel a working order at the venue."""
        return cancel_order(broker_order_id, risk, session)

    return router
