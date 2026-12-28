"""What a multi-leg position is worth, and what moves it — MASTER_PLAN §M6.

Split from the position model and its analysis because it answers the narrow
question: *given these legs and this spot, what is the number?* The model above
it decides what a position **is**; the analysis below it decides what to
**say** about one. This is the arithmetic in between, and it is the part with
no opinions.

**Two payoffs, deliberately.** `expiry_payoff` is intrinsic value at expiry and
always answerable. `value_at` is the position marked before expiry, which needs
a volatility per leg — and returns `None` when any leg lacks one rather than
substituting a guess, because a curve drawn from an invented volatility looks
exactly like a curve drawn from a real one.
"""

from __future__ import annotations

from itertools import pairwise

from quant.options.position import Leg, LegKind, Position
from quant.options.pricing import CALL, PUT, Greeks, black_scholes, greeks, time_to_expiry

__all__ = [
    "breakevens",
    "expiry_payoff",
    "position_greeks",
    "upside_slope",
    "value_at",
]


def _leg_payoff(leg: Leg, spot: float) -> float:
    """One leg's value per unit at expiry."""
    if leg.kind is LegKind.UNDERLYING:
        return spot
    if leg.kind is LegKind.CALL:
        return max(spot - leg.strike, 0.0)
    return max(leg.strike - spot, 0.0)


def expiry_payoff(position: Position, spot: float) -> float:
    """Profit or loss in rupees if the underlying settles at `spot`.

    Net of what was paid to open, so zero is break-even rather than "the
    options expired worthless".
    """
    gross = sum(leg.quantity * _leg_payoff(leg, spot) for leg in position.legs)
    return gross * position.lot_size - position.net_premium


def value_at(position: Position, spot: float, days: float | None = None) -> float | None:
    """Mark-to-model profit or loss before expiry, or None if unmarkable.

    Args:
        position: The structure.
        spot: Underlying price to mark at.
        days: Days remaining. Defaults to the position's own.

    Returns:
        None when any option leg has no implied volatility. Deliberately all
        or nothing: a position marked with half its legs at market vol and half
        at a guess is a number whose error nobody can bound.
    """
    remaining = position.days_to_expiry if days is None else days
    years = time_to_expiry(remaining)

    total = 0.0
    for leg in position.legs:
        if leg.kind is LegKind.UNDERLYING:
            total += leg.quantity * spot
            continue
        vol = leg.implied_vol
        if vol is None or vol <= 0:
            return None
        right = CALL if leg.kind is LegKind.CALL else PUT
        priced = black_scholes(spot, leg.strike, years, position.rate, vol, right)
        if priced is None:
            return None
        total += leg.quantity * priced
    return total * position.lot_size - position.net_premium


def position_greeks(position: Position, spot: float | None = None) -> Greeks | None:
    """Aggregate sensitivities, per lot-scaled position.

    Returns:
        None if any option leg lacks a volatility, for the same reason
        `value_at` does: a partial aggregate is worse than none, because it
        looks complete.
    """
    price = position.spot if spot is None else spot
    years = time_to_expiry(position.days_to_expiry)

    delta = gamma = vega = theta = rho = 0.0
    for leg in position.legs:
        size = leg.quantity * position.lot_size
        if leg.kind is LegKind.UNDERLYING:
            # Delta one, and no second-order exposure at all. Stated rather
            # than skipped: a covered call's delta is the sum of a short call's
            # and the stock's, and omitting the stock inverts the sign.
            delta += size
            continue
        vol = leg.implied_vol
        if vol is None or vol <= 0:
            return None
        right = CALL if leg.kind is LegKind.CALL else PUT
        one = greeks(price, leg.strike, years, position.rate, vol, right)
        if one is None:
            # Expired, or a degenerate input. Withheld for the same reason a
            # missing volatility is: an aggregate short one leg looks complete.
            return None
        delta += size * one.delta
        gamma += size * one.gamma
        vega += size * one.vega
        theta += size * one.theta
        rho += size * one.rho

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def breakevens(curve: list[tuple[float, float]]) -> list[float]:
    """Prices where the expiry payoff crosses zero.

    Found by sign change and linear interpolation between adjacent points. A
    kink exactly on a strike can sit between samples, so these are accurate to
    the curve's resolution and not to the paisa — which is the honest precision
    for a number computed from a plotted line.
    """
    crossings: list[float] = []
    for (x0, y0), (x1, y1) in pairwise(curve):
        if y0 == 0.0:
            crossings.append(x0)
        elif (y0 < 0) != (y1 < 0):
            crossings.append(x0 + (x1 - x0) * (-y0) / (y1 - y0))
    return crossings


def upside_slope(position: Position) -> float:
    """Payoff gradient per unit above every strike.

    Above every strike, puts are worthless and calls pay one-for-one, so this
    is the exact asymptotic slope — which is what decides whether a bound
    exists at all, rather than reading the worst point of a plotted range and
    calling it the worst case.

    **Only the upside can be unbounded.** A price cannot go below zero, so the
    downside always terminates at spot 0 and every position has a finite worst
    case on the way down. Treating the down tail as running to negative
    infinity reported "unbounded loss" for a long share, a covered call and a
    short put — the last of which is the textbook finite number (the strike
    less the premium) and the first two of which are among the most
    conservative positions there are. A builder that calls a covered call
    unlimited-risk teaches its reader to ignore the warning on the one
    position that has earned it.
    """
    return float(
        sum(leg.quantity for leg in position.legs if leg.kind in (LegKind.UNDERLYING, LegKind.CALL))
    )
