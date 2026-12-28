"""Building an option chain from the stored contracts — MASTER_PLAN §M6.

Separated from the strategy analysis and the routing because it is the part
that touches the data: it reads the derivatives store, prices each contract,
and decides what the underlying was actually trading at. The strategy side
takes legs a caller already has and never opens a store at all.

**The traded underlying is recovered, not assumed.** A chain priced off the
cash close computes every implied volatility against a spot the options market
was not using, and the error shows up as a systematic gap between call and put
volatility at the same strike. Put-call parity solves for the spot the two
legs jointly imply, and the response says which one it used.
"""

from __future__ import annotations

import math
from datetime import date

from fastapi import HTTPException
from pydantic import BaseModel

from core.clock import as_decision_time, utc_now
from core.config import settings
from data.store.bars import NoDataError
from data.store.derivatives import DerivativesStore
from quant.options.pricing import CALL, PUT, greeks, implied_volatility, time_to_expiry

#: Annualised risk-free rate used when the caller does not supply one.
#:
#: Roughly the 91-day Indian T-bill. It is a default rather than a truth: the
#: whole implied-volatility surface moves with it, so it is exposed as a query
#: parameter and named here where it can be argued with.
DEFAULT_RATE = 0.065

__all__ = [
    "DEFAULT_RATE",
    "ChainResponse",
    "ChainRow",
    "ContractLeg",
    "as_float",
    "assemble_chain",
    "implied_underlying",
    "store",
]


class ContractLeg(BaseModel):
    """One side of a strike."""

    contract_id: str
    close: float
    settlement: float
    open_interest: float
    oi_change: float
    volume: float
    trades: float
    implied_vol: float | None
    delta: float | None
    gamma: float | None
    vega: float | None
    theta: float | None


class ChainRow(BaseModel):
    strike: float
    call: ContractLeg | None
    put: ContractLeg | None


class ChainResponse(BaseModel):
    underlying: str
    session: date
    expiry: date
    days_to_expiry: int
    #: The cash close NSE stamped on these contracts.
    underlying_price: float
    #: What every price on this chain was actually computed against, and where
    #: it came from. Reported rather than assumed: a reader comparing an
    #: implied volatility here against another screen needs to know which
    #: underlying produced it.
    pricing_price: float
    pricing_source: str
    lot_size: float
    rate: float
    rows: list[ChainRow]
    #: Strike whose call and put are closest in value — the market's own
    #: forward, and a better centre for a chain than the spot when the two
    #: disagree.
    atm_strike: float | None


def store() -> DerivativesStore:
    return DerivativesStore(settings.lake)


def as_float(value: object) -> float:
    """A polars cell as a float, treating null and unparseable as zero.

    Zero rather than None because these are prices and open interests on a
    contract that exists: a strike nobody traded has an open interest of zero,
    which is a fact. The quantities that genuinely may not exist — implied
    volatility and the Greeks — stay `None` and are never coerced here.
    """
    if value is None:
        return 0.0
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


#: Paired strikes needed before the chain is allowed to price itself.
#:
#: Three is enough for a median to survive one stale quote and few enough that
#: a thin chain still gets a forward. Below it the cash close is the honest
#: fallback — a forward inferred from two strikes is a guess with a decimal
#: point.
MIN_PARITY_PAIRS = 3

#: How far the *middle half* of the estimates may disagree, as a fraction of
#: the median, before the chain is treated as inconsistent.
#:
#: **Measured across the middle half, not end to end.** The first version of
#: this checked min against max, which is not a robust statistic and threw away
#: the reason for taking a median in the first place. On a real RELIANCE chain
#: it rejected a perfectly good forward: thirty-one strikes spanned 1.60% end to
#: end and 0.19% across the middle half, and every outlier was a strike that had
#: not traded — 1180 implied 1324.50 on zero call volume, 1430 implied 1316.79
#: on zero put volume. One untraded far strike is enough to veto the whole
#: chain when the test is min against max.
MAX_PARITY_SPREAD = 0.005


def implied_underlying(
    by_strike: dict[float, dict[str, dict[str, object]]], years: float, rate: float
) -> float | None:
    """The underlying price the option quotes are consistent with, or None.

    **The cash close is the wrong number to price these with.** NSE stamps
    `UndrlygPric` from the cash market, but Indian stock options trade against
    the futures, which carry. On RELIANCE that gap was ₹6.50 — cash at 1302.50
    against 1309 — and pricing off the smaller number pushed call implied
    volatility up and put implied volatility down by about five points each,
    inventing a skew that is not in the market. Every Greek inherited the same
    bias.

    Put-call parity gives the right number without needing the futures leg at
    all: `C - P = S - K·e^(-rT)`, so each paired strike is one estimate of S,
    and a real chain agrees across all of them. The median is taken rather than
    the mean because one untraded far strike prints a stale quote, and a mean
    would let it move the whole surface.

    Returns None when the chain cannot vouch for itself — too few pairs, or
    estimates that disagree by more than `MAX_PARITY_SPREAD`. The caller then
    falls back to the cash close and says so, because a made-up forward would
    be worse than a known-biased one nobody was told about.
    """
    if years <= 0:
        return None
    discount = math.exp(-rate * years)

    # Both legs must have traded. A strike that printed no volume carries an
    # older quote against today's other leg, and parity across those two
    # describes nothing. On a real RELIANCE chain this is the single largest
    # source of disagreement — 1180 implied 1324.50 on zero call volume, 1430
    # implied 1316.79 on zero put volume — and excluding it costs only the
    # strikes nobody wanted.
    estimates = sorted(
        (as_float(legs[CALL]["close"]) - as_float(legs[PUT]["close"])) + strike * discount
        for strike, legs in by_strike.items()
        if CALL in legs
        and PUT in legs
        and as_float(legs[CALL]["close"]) > 0
        and as_float(legs[PUT]["close"]) > 0
        and as_float(legs[CALL]["volume"]) > 0
        and as_float(legs[PUT]["volume"]) > 0
    )
    if len(estimates) < MIN_PARITY_PAIRS:
        return None

    middle = estimates[len(estimates) // 2]
    if middle <= 0:
        return None
    # Across the middle half, not end to end. See MAX_PARITY_SPREAD.
    low = estimates[len(estimates) // 4]
    high = estimates[(3 * len(estimates)) // 4]
    if (high - low) / middle > MAX_PARITY_SPREAD:
        return None
    return middle


def _leg(row: dict[str, object], spot: float, years: float, rate: float) -> ContractLeg:
    """One contract, priced.

    IV and Greeks are None together: a Greek computed from a volatility that
    could not be inverted would be a number derived from nothing.

    **Inverted from the settlement price, not the last trade.** `close` is the
    last price that printed, and on a strike nobody traded today that print is
    hours or days old while the underlying has moved on. Inverting it produced
    volatilities of 200% and more on four-day options -- measured on this
    chain, five contracts, every one of them with a volume of zero -- and the
    same stale prints broke monotonicity across strikes at five places, with a
    1110 call marked above a 1100 call. The solver was right; it was being
    handed a price that was never a market.

    Settlement is the exchange's own daily mark. It exists for every contract
    including the ones that did not trade, and it is computed to be internally
    consistent, so the same chain inverts to a clean smile (0.455, 0.420,
    0.385, 0.353, 0.282 across those five) and one monotonicity break rather
    than five -- the survivor being two adjacent strikes 0.05 apart at a price
    of 0.15, which is the tick, not a mispricing.

    `close` remains the fallback for a row with no settlement, and is still
    reported beside the mark so the last trade is visible rather than replaced.
    """
    close = as_float(row["close"])
    settlement = as_float(row["settlement"])
    strike = as_float(row["strike"])
    right = str(row["right"])
    mark = settlement if settlement > 0 else close
    vol = implied_volatility(mark, spot, strike, years, rate, right)
    sensitivities = greeks(spot, strike, years, rate, vol, right) if vol else None
    return ContractLeg(
        contract_id=str(row["contract_id"]),
        close=close,
        settlement=as_float(row["settlement"]),
        open_interest=as_float(row["open_interest"]),
        oi_change=as_float(row["oi_change"]),
        volume=as_float(row["volume"]),
        trades=as_float(row["trades"]),
        implied_vol=vol,
        delta=sensitivities.delta if sensitivities else None,
        gamma=sensitivities.gamma if sensitivities else None,
        vega=sensitivities.vega if sensitivities else None,
        theta=sensitivities.theta if sensitivities else None,
    )


def assemble_chain(
    underlying: str,
    expiry: date | None,
    rate: float,
    window: int,
) -> ChainResponse:
    """Calls and puts side by side at each strike, with IV and Greeks.

    Module-level rather than nested in the router so the assembly can be
    tested without standing up an application, which is the only way to
    check the pricing against a real chain rather than a fixture.
    """
    as_of = as_decision_time(utc_now())
    try:
        held = store().chain(underlying, as_of=as_of)
    except NoDataError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if held.is_empty():
        raise HTTPException(status_code=404, detail=f"{underlying.upper()} has no listed contracts")

    options = held.filter(held["right"].is_in([CALL, PUT]))
    if options.is_empty():
        raise HTTPException(
            status_code=404, detail=f"{underlying.upper()} lists futures but no options"
        )

    available = sorted(set(options["expiry"].to_list()))
    wanted = expiry or available[0]
    if wanted not in available:
        raise HTTPException(
            status_code=404,
            detail=f"{underlying.upper()} has no {wanted} expiry; listed: "
            + ", ".join(d.isoformat() for d in available[:8]),
        )

    slice_ = options.filter(options["expiry"] == wanted)
    session = slice_["event_time"][0].date()
    spot = as_float(slice_["underlying_price"].max())
    lot = as_float(slice_["lot_size"].max())
    days = (wanted - session).days
    years = time_to_expiry(days)

    by_strike: dict[float, dict[str, dict[str, object]]] = {}
    for row in slice_.to_dicts():
        strike = as_float(row["strike"])
        by_strike.setdefault(strike, {})[str(row["right"])] = row

    # What the options are actually trading against, which is not the cash
    # close NSE stamps on them. See `implied_underlying`.
    parity = implied_underlying(by_strike, years, rate)
    pricing_spot = parity if parity is not None else spot

    strikes = sorted(by_strike)
    # Centred on the money. A full chain is mostly strikes nobody trades,
    # and returning all of them buries the ones that matter.
    if spot > 0 and len(strikes) > window * 2:
        nearest = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
        strikes = strikes[max(0, nearest - window) : nearest + window + 1]

    rows: list[ChainRow] = []
    atm_strike: float | None = None
    smallest_gap = float("inf")
    for strike in strikes:
        legs = by_strike[strike]
        call_row = legs.get(CALL)
        put_row = legs.get(PUT)
        call = _leg(call_row, pricing_spot, years, rate) if call_row else None
        put = _leg(put_row, pricing_spot, years, rate) if put_row else None
        if call and put:
            gap = abs(call.close - put.close)
            if gap < smallest_gap:
                smallest_gap = gap
                atm_strike = strike
        rows.append(ChainRow(strike=strike, call=call, put=put))

    return ChainResponse(
        underlying=underlying.upper(),
        session=session,
        expiry=wanted,
        days_to_expiry=days,
        underlying_price=spot,
        pricing_price=pricing_spot,
        pricing_source="parity" if parity is not None else "cash",
        lot_size=lot,
        rate=rate,
        rows=rows,
        atm_strike=atm_strike,
    )
