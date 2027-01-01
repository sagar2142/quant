"""What happens to a book between one close and the next open -- MASTER_PLAN §9, §14.

**After the last session at the old price is valued and decided on, and before
anything fills at the new one.** Applied earlier, the new share count met the
old price: an account holding a 1:1 bonus gained the whole position for one bar,
lost it on the next, and sold half of it in between.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from decimal import ROUND_DOWN, Decimal

from core.instruments import InstrumentId
from data.corpactions.actions import ActionType, CorporateActionBook
from engine.accounting import Portfolio

__all__ = ["apply_overnight", "in_new_shares"]


def apply_overnight(
    actions: CorporateActionBook,
    portfolio: Portfolio,
    marks: dict[InstrumentId, Decimal],
    night: tuple[datetime, datetime],
    ordered: Iterable[InstrumentId] = (),
) -> dict[InstrumentId, Decimal]:
    """Apply every action with an ex-date in (previous, current].

    Args:
        marks: Last-seen prices, changed in place. A share that does not trade
            on the day keeps its last one, which has to be in the new shares.
        ordered: Shares with an order waiting for the open, held or not.

    Returns:
        New shares per old, for anything held or `ordered` that split.
    """
    rebased: dict[InstrumentId, Decimal] = {}
    for name in dict.fromkeys((*portfolio.open_positions(), *ordered)):
        for action in actions.effective_between(name, *night):
            if action.action_type.changes_share_count:
                portfolio.apply_split(name, action.ratio)
                rebased[name] = rebased.get(name, Decimal(1)) * action.ratio
                if name in marks:
                    marks[name] /= action.ratio
            elif action.action_type is ActionType.DIVIDEND:
                portfolio.apply_dividend(name, action.cash_per_share)
    return rebased


def in_new_shares(quantity: Decimal, ratio: Decimal | None) -> Decimal:
    """An order sized before a split, in the shares it will fill in.

    A purchase is cut to whole shares. A sale is not: closing a holding has to
    close the odd fraction a 3:2 bonus leaves behind.
    """
    if ratio is None:
        return quantity
    changed = quantity * ratio
    return changed.to_integral_value(rounding=ROUND_DOWN) if changed > 0 else changed
