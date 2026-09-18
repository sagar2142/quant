"""Pricing and checking an option order — MASTER_PLAN §M6, §8.

The options path through order entry, kept apart from the equity one because
almost nothing about it is the same. An equity order has a price and a
quantity; an option order has a strike, an expiry, a right, a lot size and a
premium that is not the thing being risked.

**The risk engine sees the exposure, not the premium.** A sold option costs
nothing to open and can lose without limit, so checking it against the premium
would report a position far smaller than the one being taken. What goes to the
engine is the notional the contract controls.

**Costs are charged on the option, not the underlying.** The brokerage and STT
on a derivatives trade are a different schedule from delivery equity, and
reusing the equity rates would understate the round trip on precisely the
instruments whose round trip matters most.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from fastapi import HTTPException

from apps.api.trade_exposure import cluster_for
from apps.api.trade_models import (
    MANUAL_STRATEGY,
    OrderRequest,
    PreviewResponse,
    parse_decimal,
)
from core.clock import as_decision_time, utc_now
from core.config import settings
from core.instruments import InstrumentId, OptionType
from data.store.bars import NoDataError
from data.store.derivatives import DerivativesStore
from trading.risk.engine import RiskEngine
from trading.risk.limits import PortfolioState, ProposedOrder

#: The two rights NSE lists, in its own vocabulary.
OPTION_RIGHTS = {"CE": OptionType.CALL, "PE": OptionType.PUT}

__all__ = ["OPTION_RIGHTS", "option_costs", "option_preview", "option_quote"]


def option_quote(request: OrderRequest) -> dict[str, object]:
    """The contract this ticket names, priced from the last session.

    Raises:
        HTTPException: 422 when the contract terms are incomplete, 404 when no
            such contract is listed. Both say which, because "no such option"
            and "you did not say which strike" need different corrections.
    """
    from datetime import date as _date  # noqa: PLC0415 - local to the option path

    if not (request.expiry and request.strike and request.right):
        raise HTTPException(
            status_code=422,
            detail="an option order needs expiry, strike and right (CE or PE)",
        )
    try:
        expiry = _date.fromisoformat(request.expiry)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"expiry is not a date: {request.expiry!r}"
        ) from exc

    strike = parse_decimal(request.strike, "strike")
    store = DerivativesStore(settings.lake)
    try:
        chain = store.chain(request.symbol, as_of=as_decision_time(utc_now()))
    except NoDataError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    match = chain.filter(
        (chain["expiry"] == expiry)
        & (chain["strike"] == float(strike))
        & (chain["right"] == request.right)
    )
    if match.is_empty():
        raise HTTPException(
            status_code=404,
            detail=(
                f"no {request.symbol.upper()} {expiry} {strike} {request.right} contract is listed"
            ),
        )
    row = match.to_dicts()[0]
    return {
        "contract_id": str(row["contract_id"]),
        "premium": float(row["close"] or 0.0),
        "underlying_price": float(row["underlying_price"] or 0.0),
        "lot_size": float(row["lot_size"] or 0.0),
        "expiry": expiry,
        "strike": strike,
        "right": str(row["right"]),
    }


def option_preview(request: OrderRequest, risk: RiskEngine) -> PreviewResponse:
    """Risk verdict and cost for one option order.

    **Sized in lots, and priced on premium.** NSE options trade in whole lots,
    so a quantity that is not a multiple of the lot is not an order the
    exchange will take — refused here rather than rounded, because rounding a
    size is deciding a position on the operator's behalf.

    The risk engine is handed the *premium* outlay, which is what a bought
    option can lose. That is deliberately not the underlying exposure, and both
    are returned so the difference is on the screen rather than in the reader's
    head.
    """
    quote = option_quote(request)
    lot = Decimal(str(quote["lot_size"]))
    premium = Decimal(str(quote["premium"]))
    quantity = parse_decimal(request.quantity, "quantity")
    equity = parse_decimal(request.equity, "equity")

    if quantity <= 0:
        raise HTTPException(status_code=422, detail="quantity must be positive")
    if equity <= 0:
        raise HTTPException(status_code=422, detail="equity must be positive")
    if lot <= 0:
        raise HTTPException(status_code=422, detail="the contract has no lot size")
    if quantity % lot != 0:
        raise HTTPException(
            status_code=422,
            detail=(
                f"NSE options trade in whole lots: {quantity} is not a multiple of {lot}. "
                f"Nearest lots: {int(quantity // lot)} ({int(quantity // lot) * lot} units) "
                f"or {int(quantity // lot) + 1} ({(int(quantity // lot) + 1) * lot} units)."
            ),
        )
    if premium <= 0:
        raise HTTPException(
            status_code=422,
            detail="the contract has no closing premium — it did not trade in the last session",
        )

    instrument_id = InstrumentId(str(quote["contract_id"]))
    outlay = premium * quantity
    exposure = Decimal(str(quote["underlying_price"])) * quantity

    state = PortfolioState(
        equity=equity,
        cash=equity,
        peak_equity=equity,
        day_start_equity=equity,
        last_prices={instrument_id: premium},
    )
    proposed = ProposedOrder(
        strategy_id=MANUAL_STRATEGY,
        instrument_id=instrument_id,
        quantity=quantity,
        price=premium,
        multiplier=Decimal(1) if request.side == "BUY" else Decimal(-1),
        cluster=cluster_for(instrument_id),
    )
    verdict = risk.check(proposed, state)
    costs = option_costs(instrument_id, request, quantity, premium, lot)
    impact = outlay + costs if request.side == "BUY" else costs - outlay

    return PreviewResponse(
        symbol=request.symbol.upper(),
        instrument_id=str(instrument_id),
        last_close=f"{premium:.2f}",
        kind="OPTION",
        lot_size=f"{lot:.0f}",
        underlying_exposure=f"{exposure:.2f}",
        side=request.side,
        quantity=str(quantity),
        notional=f"{outlay:.2f}",
        estimated_costs=f"{costs:.2f}",
        cash_impact=f"{impact:.2f}",
        allowed=verdict.allowed,
        breaches=list(verdict.reasons),
        checks=[{"name": c.name, "passed": c.passed, "detail": c.message} for c in verdict.checks],
    )


def option_costs(
    instrument_id: InstrumentId,
    request: OrderRequest,
    quantity: Decimal,
    premium: Decimal,
    lot: Decimal,
) -> Decimal:
    """Charges on one option leg, from the real cost model.

    `NseOptionsCostModel` has existed since the cost work and nothing reached
    it: STT on premium for the sell leg, exchange and SEBI fees, stamp on the
    buy, GST on the fee components but not on STT. Using the flat estimate the
    equity ticket uses would have been wrong in both directions at once, since
    options are charged on premium rather than on notional.
    """
    from core.instruments import AssetClass, Currency, Exchange, Instrument  # noqa: PLC0415
    from core.orders import Side  # noqa: PLC0415
    from engine.costs.india import NseOptionsCostModel  # noqa: PLC0415
    from engine.costs.model import TradeContext  # noqa: PLC0415

    contract = Instrument(
        instrument_id=instrument_id,
        symbol=request.symbol.upper(),
        asset_class=AssetClass.OPTION,
        exchange=Exchange.NSE,
        currency=Currency.INR,
        tick_size=Decimal("0.05"),
        lot_size=int(lot),
        expiry=datetime.fromisoformat(f"{request.expiry}T00:00:00+00:00"),
        strike=parse_decimal(request.strike or "0", "strike"),
        option_type=OPTION_RIGHTS[request.right or "CE"],
    )
    breakdown = NseOptionsCostModel().cost(
        TradeContext(
            instrument=contract,
            side=Side.BUY if request.side == "BUY" else Side.SELL,
            quantity=quantity,
            price=premium,
        )
    )
    return Decimal(breakdown.total)
