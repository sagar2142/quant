"""The account the console reports — MASTER_PLAN §9, §21.

**The money on screen is the broker's, or there is none.** These endpoints read
the connected broker: positions it holds, funds it reports, fills it executed.
Where no broker is connected they report `present=False` and every figure is
`None`, which the console renders as an em dash.

**Why this module exists.** The account surfaces used to read the paper book,
so a console with no broker and no capital still showed a P&L in rupees, a
drawdown and a risk utilisation — all of it derived from a simulated ten lakh
nobody had funded. The first thing an operator asked on seeing it was whether
the money was theirs. A number that has to be explained is a number in the
wrong place.

The paper book still exists and still matters: it is the forward test that M9
requires and the thing `apps.cli.drift` measures against the backtest. It is
research, and it is reported as research, under its own endpoints. What it is
not is an account.

**Absent is not empty.** A broker that cannot be reached raises rather than
returning zeros, and that distinction reaches the screen intact: "not
connected" and "flat" are different facts, and a position screen that confuses
them is the one that gets somebody hurt (§9).
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import TYPE_CHECKING

from apps.api.snapshot import BookSnapshot
from core.clock import utc_now

if TYPE_CHECKING:  # pragma: no cover - types only
    from trading.execution.live_ledger import AccountMarks

__all__ = ["live_snapshot", "no_account"]

logger = logging.getLogger("uvicorn.error")

#: Returned whenever there is no broker to ask. Every money field is null, so
#: nothing downstream can mistake an unread account for a flat one.
NO_ACCOUNT = BookSnapshot(present=False)


def no_account() -> BookSnapshot:
    """The absent account, as every caller should render it."""
    return NO_ACCOUNT


def live_snapshot(session: str | None = None) -> BookSnapshot:
    """What the connected broker says the account holds.

    Args:
        session: The signed-in session, so an account's stored broker keys are
            used before any set in the environment.

    Returns:
        A snapshot, or `no_account()` when no broker is connected or the broker
        cannot answer. Never a zero-filled one: an account that could not be
        read has not been read, and reporting it as flat would be a claim
        nobody made.
    """
    from apps.api.trade_gates import credential_gate  # noqa: PLC0415 - avoids a cycle

    if not credential_gate(session).ready:
        return no_account()

    import httpx  # noqa: PLC0415
    from fastapi import HTTPException  # noqa: PLC0415

    from apps.api.live_account import display_account  # noqa: PLC0415
    from trading.execution.broker import BrokerError  # noqa: PLC0415

    try:
        account, fresh = display_account(session)
    except (BrokerError, HTTPException, httpx.HTTPError, PermissionError):
        # The four ways this legitimately fails: the adapter refusing, the
        # factory reporting no usable credentials, the network, or the plane
        # guard. Anything else is a defect here and should surface as a 500
        # rather than be reported to the operator as an empty account.
        #
        # `PermissionError` is the §21 guard, and it fires on a path the gate
        # above has already called ready. Credentials stored through the
        # console satisfy `credential_gate`, so execution reaches here and
        # `GrowwBroker.__post_init__` then refuses to construct outside a live
        # environment. That escaped as a 500, and the console reads a failed
        # `/vitals` poll as "no account" -- so connecting a broker was the act
        # that made the bar say NO ACCOUNT, with every figure an em dash and a
        # staleness that had never been read. Paper genuinely has no live
        # account to report; saying so is the honest answer, and it is the one
        # this function already exists to give.
        return no_account()

    equity = account.equity
    exposure = sum(account.held.values(), Decimal(0))
    marks = _record_marks(equity) if fresh else _last_marks.get("live")
    pnl = equity - marks.opening_equity if marks else None

    return BookSnapshot(
        present=True,
        equity=equity,
        cash=account.cash,
        # Null until a history exists, never derived from one reading: a
        # drawdown against today's equity is always zero, which would report
        # every account as being at its high-water mark.
        peak_equity=marks.peak_equity if marks else None,
        drawdown=min(Decimal(0), (equity - marks.peak_equity) / marks.peak_equity)
        if marks and marks.peak_equity > 0
        else None,
        day_pnl=pnl,
        day_pnl_pct=pnl / marks.opening_equity
        if marks and pnl is not None and marks.opening_equity > 0
        else None,
        gross_exposure=(exposure / equity) if equity > 0 else None,
        # The same number: a delivery account cannot be short.
        net_exposure=(exposure / equity) if equity > 0 else None,
    )


#: The marks that go with the cached reading, so the bar does not alternate
#: between a drawdown and an em dash as the cache serves and refreshes.
_last_marks: dict[str, AccountMarks | None] = {}


def _record_marks(equity: Decimal) -> AccountMarks | None:
    """Note this balance, and return the ones to compare it with.

    This is what gives the daily-loss limit an opening balance: the first order
    of the day is too late to start counting from.
    """
    from ops.db import optional_connection  # noqa: PLC0415
    from trading.execution.live_ledger import LiveLedger  # noqa: PLC0415

    marks = None
    try:
        with optional_connection() as conn:
            if conn is not None:
                marks = LiveLedger(conn).mark_equity(equity, utc_now())
                conn.commit()
    except Exception:
        # A screen without a drawdown is still a screen. The order path reads
        # the same table itself and refuses when it cannot.
        logger.exception("the account balance could not be recorded")
    _last_marks["live"] = marks
    return marks
