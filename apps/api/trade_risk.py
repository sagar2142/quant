"""Judging a live order against the account it would land in -- MASTER_PLAN §8.

Preview and submit both come through `assess`, so the verdict on the screen and
the one that decides are the same computation on the same reading.

The engine's own limits cover size, price, concentration and loss. Added here
are the questions only a real account raises: is there cash for it, are the
shares there to sell, is the price it is judged against recent, has the session
spent its budget, and is an earlier order still unaccounted for.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal

from fastapi import HTTPException

from apps.api.live_account import LiveAccount
from apps.api.trade_exposure import cluster_for, sector_exposure
from apps.api.trade_models import BUY_COST_RATE, MANUAL_STRATEGY, OrderRequest, parse_decimal
from apps.cli.paper_market import results_ahead
from core.calendars import nse_equity_calendar
from core.config import settings
from core.instruments import InstrumentId
from ops.schedule import feed_named, latest_due_session
from trading.execution.broker import SESSION_NOTIONAL_BUDGET
from trading.execution.live_ledger import AccountMarks, SessionUsage
from trading.risk.engine import RiskEngine, RiskVerdict
from trading.risk.limits import PortfolioState, ProposedOrder, RiskCheck, RiskDecision

__all__ = ["Assessment", "Priced", "assess", "price_order", "proposed_order"]

#: One, not zero. The calendar knows weekends and not holidays, so the morning
#: after a holiday looks exactly like one missed ingest.
MAX_SESSIONS_MISSED = 1


@dataclass(frozen=True)
class Priced:
    """A request with its identity, size and price settled."""

    symbol: str
    side: str
    instrument_id: InstrumentId
    quantity: Decimal
    price: Decimal
    last_close: Decimal
    adv: Decimal
    #: Session the last close belongs to.
    as_of: str

    @property
    def notional(self) -> Decimal:
        return self.quantity * self.price


@dataclass(frozen=True)
class Assessment:
    verdict: RiskVerdict
    #: What the session may still transact, before this order.
    budget_remaining: Decimal


def price_order(request: OrderRequest, quote: dict[str, object]) -> Priced:
    """Settle what is being ordered and at what price it is judged.

    A limit order is judged at its limit, because that is what goes to the
    exchange. Judging it at the screen's reference price let any limit through
    as long as the reference beside it looked sane.
    """
    quantity = parse_decimal(request.quantity, "quantity")
    if quantity <= 0:
        raise HTTPException(status_code=422, detail="quantity must be positive")
    if quantity != quantity.to_integral_value():
        raise HTTPException(status_code=422, detail="quantity must be a whole number of shares")

    field_name = "limit_price" if request.order_type == "LIMIT" else "reference_price"
    raw = request.limit_price if request.order_type == "LIMIT" else request.reference_price
    if not raw:
        raise HTTPException(status_code=422, detail=f"{field_name} is required")
    price = parse_decimal(raw, field_name)
    if price <= 0:
        raise HTTPException(status_code=422, detail=f"{field_name} must be positive")

    return Priced(
        symbol=request.symbol.upper(),
        side=request.side,
        instrument_id=InstrumentId(str(quote["instrument_id"])),
        quantity=quantity,
        price=price,
        last_close=Decimal(str(quote["last_close"])),
        adv=Decimal(str(quote["adv"])),
        as_of=str(quote["as_of"]),
    )


def proposed_order(priced: Priced, days_to_results: int | None = None) -> ProposedOrder:
    """The engine's view of it. The sign is on the quantity."""
    sign = 1 if priced.side == "BUY" else -1
    return ProposedOrder(
        strategy_id=MANUAL_STRATEGY,
        instrument_id=priced.instrument_id,
        quantity=priced.quantity * sign,
        price=priced.price,
        cluster=cluster_for(priced.instrument_id),
        days_to_results=days_to_results,
    )


def _sessions_missed(as_of: str, now: datetime) -> int:
    """Weekday sessions that should be in the panel and are not."""
    due = latest_due_session(feed_named("nse"), now)
    if due is None:
        return MAX_SESSIONS_MISSED + 1
    after = date.fromisoformat(as_of) + timedelta(days=1)
    return len(nse_equity_calendar().sessions_between(after, due)) if after <= due else 0


def _account_checks(
    priced: Priced, account: LiveAccount, usage: SessionUsage, now: datetime
) -> list[RiskCheck]:
    missed = _sessions_missed(priced.as_of, now)
    left = SESSION_NOTIONAL_BUDGET - usage.notional
    checks = [
        RiskCheck(
            "price_fresh",
            passed=missed <= MAX_SESSIONS_MISSED,
            observed=Decimal(missed),
            threshold=Decimal(MAX_SESSIONS_MISSED),
            message=f"sessions published since the close of {priced.as_of} used here",
        ),
        RiskCheck(
            "session_budget",
            passed=priced.notional <= left,
            observed=priced.notional,
            threshold=left,
            message="left of today's live trading budget",
        ),
        RiskCheck(
            "unresolved_orders",
            passed=usage.unresolved == 0,
            observed=Decimal(usage.unresolved),
            threshold=Decimal(0),
            message="earlier orders whose fate is unknown; reconcile first",
        ),
    ]
    if priced.side == "SELL":
        sellable = account.sellable(priced.instrument_id)
        checks.append(
            RiskCheck(
                "shares_held",
                passed=priced.quantity <= sellable,
                observed=priced.quantity,
                threshold=sellable,
                message="shares held and not already promised to another sell",
            )
        )
    else:
        cost = priced.notional * (1 + BUY_COST_RATE)
        checks.append(
            RiskCheck(
                "cash",
                passed=cost <= account.cash,
                observed=cost,
                threshold=account.cash,
                message="cost with charges, against available cash",
            )
        )
    return checks


def assess(
    priced: Priced,
    risk: RiskEngine,
    account: LiveAccount,
    ledger: tuple[SessionUsage, AccountMarks],
    now: datetime,
) -> Assessment:
    """Every limit, against the account as it stands.

    Args:
        ledger: What today's orders have used, and the past balances the loss
            limits compare against.
    """
    usage, marks = ledger
    exposure = account.exposure
    state = PortfolioState(
        equity=account.equity,
        cash=account.cash,
        peak_equity=marks.peak_equity,
        day_start_equity=marks.opening_equity,
        positions=exposure,
        clusters=sector_exposure(exposure)[0],
        open_orders=account.open_orders,
        orders_this_minute=usage.last_minute,
        last_prices={priced.instrument_id: priced.last_close},
        adv={priced.instrument_id: priced.adv},
    )
    days = results_ahead(settings.lake).get(priced.instrument_id)
    verdict = risk.check(proposed_order(priced, days), state)
    checks = (*verdict.checks, *_account_checks(priced, account, usage, now))
    allowed = all(c.passed for c in checks)
    return Assessment(
        verdict=RiskVerdict(
            decision=RiskDecision.ALLOW if allowed else RiskDecision.BLOCK,
            checks=checks,
            scale=verdict.scale,
        ),
        budget_remaining=SESSION_NOTIONAL_BUDGET - usage.notional,
    )
