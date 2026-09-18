"""Holding a book to the position cap it declared — MASTER_PLAN §8.

**A declared cap that nothing reads is not a cap.** Every strategy here puts a
`max_position` on its spec and then weights names as `gross / count`, which
agrees with the declared figure only when the count happens to divide out that
way. Nothing checked, so the two numbers drifted apart silently.

The paper book found the gap the expensive way. `gross` was set to 0.9 on the
reasoning that nine names come to 0.10 each and fit the risk engine's 10%
limit; the universe filtered to eight, every name became 0.1125, and the engine
rejected all eight orders. It did that every session for six days. Nothing was
wrong with any individual order — the breach was in the weighting — so the
cycle ran, planned, submitted nothing, and reported success.

**Clamped, not renormalised.** Pushing the excess onto the other names would
drive them into the same cap, and where it did not it would rebuild the
concentration the cap exists to prevent. The book finishes under its gross
target instead, which is the direction that cannot breach a limit: the strategy
fits inside the risk engine, because the risk engine does not move for the
strategy.
"""

from __future__ import annotations

from decimal import Decimal

from core.instruments import InstrumentId

__all__ = ["capped"]


def capped(
    weights: dict[InstrumentId, Decimal], cap: Decimal | None
) -> dict[InstrumentId, Decimal]:
    """Every name held to `cap`, by magnitude.

    Args:
        weights: Target weights as fractions of NAV, signed.
        cap: The largest fraction any one name may take. `None` or a
            non-positive value means no cap, and the weights pass through.

    Returns:
        The same names, each bounded to ±`cap`.

    By magnitude, because a long-short book weights each leg positive and signs
    it afterwards. A caller that signs first must not find the cap binding on
    the long side and quietly ignored on the short one.
    """
    if cap is None or cap <= 0:
        return weights
    return {name: max(-cap, min(weight, cap)) for name, weight in weights.items()}
