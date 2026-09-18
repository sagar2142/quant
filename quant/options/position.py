"""What a multi-leg option position *is* — MASTER_PLAN §M6.

The model, kept apart from the arithmetic that values it and from the analysis
that describes it. A `Position` is a set of legs and a lot size; it validates
that the set is coherent and nothing more. Everything that needs a spot price
lives in `payoff`, and everything that needs an opinion lives in `strategy`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

__all__ = ["Leg", "LegKind", "Position", "PositionError"]


class PositionError(ValueError):
    """The legs do not describe a position that can be analysed."""


class LegKind(str, Enum):
    CALL = "CE"
    PUT = "PE"
    #: A future or the underlying itself. Delta one, no strike, no volatility —
    #: included because a covered call and a collar are not option-only
    #: structures and pretending otherwise makes them unrepresentable.
    UNDERLYING = "EQ"


@dataclass(frozen=True)
class Leg:
    """One leg, in lots.

    `quantity` is signed: negative is short. Lots rather than units because
    that is how the contract trades — an NSE option is 1 lot of `lot_size`,
    and quoting a position in units invites an order for a quantity the
    exchange will not accept.
    """

    kind: LegKind
    quantity: int
    #: Premium (or price, for the underlying) per unit, as paid or received.
    price: float
    strike: float = 0.0
    #: Implied volatility for present-value marking. `None` means this leg
    #: cannot be marked, and the whole position's present value is withheld
    #: rather than computed from a mixture of real and assumed volatilities.
    implied_vol: float | None = None

    def __post_init__(self) -> None:
        if self.quantity == 0:
            raise PositionError("a leg with zero quantity is not a leg")
        if self.kind is not LegKind.UNDERLYING and self.strike <= 0:
            raise PositionError(f"{self.kind.value} leg needs a positive strike")


@dataclass(frozen=True)
class Position:
    """A structure on one underlying."""

    underlying: str
    legs: tuple[Leg, ...]
    spot: float
    lot_size: float
    days_to_expiry: float
    rate: float = 0.065

    def __post_init__(self) -> None:
        if not self.legs:
            raise PositionError("a position needs at least one leg")
        if self.spot <= 0:
            raise PositionError("spot must be positive")
        if self.lot_size <= 0:
            raise PositionError("lot size must be positive")

    @property
    def net_premium(self) -> float:
        """Cash paid (positive) or received (negative) to open, in rupees.

        Signed from the buyer's side throughout: a debit spread costs money and
        a credit spread pays, and the sign is the difference between a maximum
        loss you have already funded and one you have not.
        """
        return sum(leg.quantity * leg.price for leg in self.legs) * self.lot_size
