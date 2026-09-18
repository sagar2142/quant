"""Multi-leg option positions — MASTER_PLAN §M6.

**A chain prices one contract at a time; nobody trades one contract at a time.**
A spread's risk is not the sum of two rows read separately — the whole point of
the structure is that the legs offset, and the offset is exactly what a
strike-by-strike view cannot show. This computes what a combination is actually
worth, what it is exposed to, and where it stops making money.

Three things it will not do:

**It will not invent a bound that does not exist.** A short call loses without
limit. Reporting the worst point of whatever price range happened to be plotted
would produce a finite, confident, wrong number — and it is precisely the
position where that number matters. Unbounded is returned as `None`.

**Nor will it invent one that does.** Only the upside is unbounded, because a
price cannot fall below zero: a long share, a covered call and a short put all
have a finite worst case, and the last of those is the textbook one (the strike
less the premium). Calling them unlimited-risk is not caution, it is noise — it
teaches the reader to skip the warning on the position that has earned it.

**It will not conflate expiry payoff with present value.** The hockey-stick is
what the position pays if held to expiry; it is not what it is worth now, and a
position can be deeply underwater on the first while comfortably ahead on the
second. Both curves are produced, separately.

**It will not aggregate Greeks across underlyings.** Adding the delta of a
RELIANCE call to the delta of an INFY put yields a number with no meaning. The
caller supplies one underlying's legs, and a mixed basket is refused.
"""

from __future__ import annotations

from dataclasses import dataclass

from quant.options.payoff import (
    breakevens,
    expiry_payoff,
    position_greeks,
    upside_slope,
    value_at,
)
from quant.options.position import Leg, LegKind, Position, PositionError
from quant.options.pricing import Greeks

__all__ = [
    "STRUCTURES",
    "Leg",
    "LegKind",
    "Position",
    "PositionAnalysis",
    "PositionError",
    "analyse",
    "breakevens",
    "expiry_payoff",
    "position_greeks",
    "structure_legs",
    "value_at",
]

#: Points in a payoff curve. Enough that a kink at a strike is visible, few
#: enough that the browser is not asked to draw a thousand-point path.
CURVE_POINTS = 121

#: How far either side of spot a payoff curve is drawn, as a fraction. Wide
#: enough to contain the strikes of an ordinary structure; the analysis reports
#: unboundedness rather than relying on this range to describe the tails.
CURVE_SPAN = 0.35


@dataclass(frozen=True)
class PositionAnalysis:
    """What a structure is, in the terms a trader decides on."""

    underlying: str
    spot: float
    days_to_expiry: float
    net_premium: float
    #: (price, profit) at expiry.
    payoff: list[tuple[float, float]]
    #: (price, profit) marked now, or empty when a leg has no volatility.
    value: list[tuple[float, float]]
    breakevens: list[float]
    #: None means unbounded. A short call's loss has no maximum, and a number
    #: taken from the edge of a chart would be a confident fiction.
    max_profit: float | None
    max_loss: float | None
    greeks: Greeks | None
    #: Why a bound is missing, in words, when one is.
    note: str = ""


def analyse(
    position: Position,
    span: float = CURVE_SPAN,
    points: int = CURVE_POINTS,
) -> PositionAnalysis:
    """Payoff, present value, break-evens, bounds and Greeks.

    Args:
        position: The structure.
        span: Fraction of spot to plot either side.
        points: Samples in each curve.
    """
    strikes = [leg.strike for leg in position.legs if leg.kind is not LegKind.UNDERLYING]
    low = min([position.spot * (1 - span), *strikes]) * 0.9
    high = max([position.spot * (1 + span), *strikes]) * 1.1
    step = (high - low) / max(1, points - 1)

    # The strikes are in the grid, not merely near it. An expiry payoff is
    # piecewise linear with a kink at every strike, so its maximum and minimum
    # are *always* attained at a strike or at the tails — a uniform grid that
    # steps over 2500 by four rupees reports a straddle's worst case as 5%
    # better than it is, and does so with no sign that anything was missed.
    grid = sorted({low + step * i for i in range(points)} | set(strikes))
    payoff = [(price, expiry_payoff(position, price)) for price in grid]

    marked = [value_at(position, price) for price in grid]
    value = (
        [(price, v) for price, v in zip(grid, marked, strict=True) if v is not None]
        if all(v is not None for v in marked)
        else []
    )

    # The worthless case, whether or not it is plotted. A payoff's downside
    # extremum sits at spot 0, which is usually far outside the display range —
    # reading the bound off the drawn curve would report a short put's worst
    # case as whatever the left edge of the chart happened to be.
    profits = [p for _, p in payoff] + [expiry_payoff(position, 0.0)]

    # The upside slope decides both bounds, not the plotted range. A positive
    # slope means profit grows without limit, a negative one means loss does,
    # and zero means the payoff is flat out there — so the extreme of the
    # sampled interior really is the extreme.
    up = upside_slope(position)
    unbounded_profit = up > 0
    unbounded_loss = up < 0

    notes: list[str] = []
    if unbounded_loss:
        notes.append("loss is unbounded — a naked short call has no worst case")
    if not value:
        notes.append("present value withheld: a leg has no implied volatility")

    return PositionAnalysis(
        underlying=position.underlying,
        spot=position.spot,
        days_to_expiry=position.days_to_expiry,
        net_premium=position.net_premium,
        payoff=payoff,
        value=value,
        breakevens=breakevens(payoff),
        max_profit=None if unbounded_profit else max(profits),
        max_loss=None if unbounded_loss else min(profits),
        greeks=position_greeks(position),
        note="; ".join(notes),
    )


#: The structures a builder offers, as (leg kind, quantity, strike index).
#: `strike index` selects from the strikes the caller supplies, ascending, so
#: one description serves every width.
STRUCTURES: dict[str, tuple[str, tuple[tuple[LegKind, int, int], ...]]] = {
    "long_call": ("Long call", ((LegKind.CALL, 1, 0),)),
    "long_put": ("Long put", ((LegKind.PUT, 1, 0),)),
    "short_call": ("Short call", ((LegKind.CALL, -1, 0),)),
    "short_put": ("Short put", ((LegKind.PUT, -1, 0),)),
    "bull_call_spread": ("Bull call spread", ((LegKind.CALL, 1, 0), (LegKind.CALL, -1, 1))),
    "bear_put_spread": ("Bear put spread", ((LegKind.PUT, 1, 1), (LegKind.PUT, -1, 0))),
    "long_straddle": ("Long straddle", ((LegKind.CALL, 1, 0), (LegKind.PUT, 1, 0))),
    "short_straddle": ("Short straddle", ((LegKind.CALL, -1, 0), (LegKind.PUT, -1, 0))),
    "long_strangle": ("Long strangle", ((LegKind.PUT, 1, 0), (LegKind.CALL, 1, 1))),
    "short_strangle": ("Short strangle", ((LegKind.PUT, -1, 0), (LegKind.CALL, -1, 1))),
    "iron_condor": (
        "Iron condor",
        (
            (LegKind.PUT, 1, 0),
            (LegKind.PUT, -1, 1),
            (LegKind.CALL, -1, 2),
            (LegKind.CALL, 1, 3),
        ),
    ),
    "call_butterfly": (
        "Call butterfly",
        ((LegKind.CALL, 1, 0), (LegKind.CALL, -2, 1), (LegKind.CALL, 1, 2)),
    ),
    "covered_call": ("Covered call", ((LegKind.UNDERLYING, 1, 0), (LegKind.CALL, -1, 0))),
    "collar": (
        "Collar",
        ((LegKind.UNDERLYING, 1, 0), (LegKind.PUT, 1, 0), (LegKind.CALL, -1, 1)),
    ),
}


def structure_legs(name: str, strikes: list[float]) -> tuple[tuple[LegKind, int, float], ...]:
    """Expand a named structure against a list of strikes, ascending.

    Raises:
        PositionError: if the name is unknown, or too few strikes were given.
            Refused rather than padded — a butterfly built from two strikes is
            a vertical spread wearing the wrong name, and it would price and
            plot perfectly well while being a different position entirely.
    """
    if name not in STRUCTURES:
        raise PositionError(f"unknown structure {name!r}; expected one of {sorted(STRUCTURES)}")
    _label, template = STRUCTURES[name]
    needed = max(index for _, _, index in template) + 1
    if len(strikes) < needed:
        raise PositionError(f"{name} needs {needed} strike(s), got {len(strikes)}")

    ordered = sorted(strikes)
    return tuple((kind, quantity, ordered[index]) for kind, quantity, index in template)
