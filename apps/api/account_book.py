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

from decimal import Decimal

from apps.api.snapshot import BookSnapshot

__all__ = ["live_snapshot", "no_account"]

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

    from apps.api.trade_account import broker_for  # noqa: PLC0415
    from trading.execution.broker import BrokerError  # noqa: PLC0415

    try:
        broker = broker_for(session)
        funds = broker.funds()
        positions = broker.positions()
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

    equity = funds.available + funds.used
    exposure = sum((abs(p.quantity * p.average_price) for p in positions), Decimal(0))
    signed = sum((p.quantity * p.average_price for p in positions), Decimal(0))

    return BookSnapshot(
        present=True,
        equity=equity,
        cash=funds.available,
        # Peak, drawdown and day P&L need a history this system does not keep
        # for a live account yet. Null rather than derived from one reading:
        # a drawdown computed against today's equity is always zero, which
        # would report every account as being at its high-water mark.
        peak_equity=None,
        drawdown=None,
        day_pnl=None,
        day_pnl_pct=None,
        gross_exposure=(exposure / equity) if equity > 0 else None,
        net_exposure=(signed / equity) if equity > 0 else None,
    )
