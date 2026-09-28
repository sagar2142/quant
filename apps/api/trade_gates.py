"""Whether this process may send an order at all — MASTER_PLAN §21, §8.

The two-key gate, and the credentials behind it. Live trading needs
`NEUTRON_ENV=live` *and* `NEUTRON_LIVE_ENABLED`, set independently, because one
switch is one mistake away from a real order and two are not. Neither key is
read anywhere else.

**Every gate reports its own state rather than raising at the top.** The
console shows which one is closed -- no credential, wrong environment, kill
switch engaged -- because "trading is disabled" without a reason sends the
operator to turn things on until something works, which is the opposite of
what a gate is for.

**A missing credential is refused, never defaulted.** There is no anonymous
path to a broker: an adapter with no key raises here rather than constructing
itself and failing later, when the failure would arrive mid-order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import HTTPException

from apps.api.trade_models import GateStatus
from core.config import settings
from trading.risk.engine import RiskEngine

if TYPE_CHECKING:  # pragma: no cover - types only; the runtime import is local
    from core.secrets import BrokerCredentials

__all__ = [
    "account_credentials",
    "credential_gate",
    "live_gates",
    "require_armed",
    "require_connected",
]


def account_credentials(session: str | None, broker: str) -> BrokerCredentials | None:
    """The signed-in account's stored broker keys, or None.

    **This is what makes "connect your broker" mean anything.** The console
    encrypts a key and secret into the account document; without a read path
    they were write-only, and the credential gate below reported "not
    connected" to an operator who had just connected. Everything still ran off
    environment variables, which is a different place from the one the screen
    writes to.

    The environment wins where it is set: a machine deliberately pinned to one
    set of credentials should not be overridden by whoever happens to be signed
    in, and `_environment_pins` is the existing expression of that rule.
    """
    from apps.api.accounts import current_account  # noqa: PLC0415 - optional path
    from apps.api.broker_keys import stored_credentials  # noqa: PLC0415
    from core.secrets import BrokerCredentials, SecretValue  # noqa: PLC0415

    account = current_account(session)
    if account is None:
        return None
    try:
        stored = stored_credentials(account.settings, broker)
    except Exception:  # noqa: BLE001 - an unreadable key is not a usable one
        return None
    if stored is None:
        return None
    return BrokerCredentials(
        broker=broker,
        api_key=SecretValue(stored["api_key"]),
        api_secret=SecretValue(stored["api_secret"]),
        access_token=SecretValue(stored["access_token"]),
    )


def credential_gate(session: str | None = None) -> GateStatus:
    """Whether broker credentials load and a usable secret is actually set.

    Probed by loading them, because a key that is present but empty is not a
    key — a distinction that matters at 08:59 when the daily login has not been
    done and every field still looks configured.

    Checks the signed-in account's stored keys first, then the environment.
    """
    broker = settings.broker.capitalize()
    from_account = account_credentials(session, settings.broker.lower())
    if from_account is not None:
        ready = from_account.access_token.is_set or from_account.api_secret.is_set
        return GateStatus(
            name="Broker credentials",
            ready=ready,
            detail=f"{broker} connected" if ready else f"{broker} API key and secret required",
        )

    try:
        from core.secrets import load_broker_credentials  # noqa: PLC0415 - optional path

        credentials = load_broker_credentials(settings.broker.lower())
    except Exception:  # noqa: BLE001 - any failure here means "not ready"
        # Deliberately not the exception text. A `PermissionError` repr on an
        # operations screen is a stack trace wearing a status label: it names
        # the internal guard that fired rather than the thing to do about it,
        # and every gate above already reports that thing.
        return GateStatus(
            name="Broker credentials", ready=False, detail=f"{broker} account not connected"
        )

    # Either a minted token, or the key and secret to mint one with.
    ready = credentials.access_token.is_set or credentials.api_secret.is_set
    return GateStatus(
        name="Broker credentials",
        ready=ready,
        detail=f"{broker} connected" if ready else f"{broker} API key and secret required",
    )


def live_gates(risk: RiskEngine, session: str | None = None) -> list[GateStatus]:
    """Every precondition between a click and the exchange, in failure order."""
    return [
        GateStatus(
            name="Environment",
            ready=settings.env.is_live,
            detail="Live" if settings.env.is_live else f"{settings.env.value.capitalize()} mode",
        ),
        GateStatus(
            name="Live trading",
            ready=bool(settings.live_enabled),
            detail="Enabled" if settings.live_enabled else "Disabled",
        ),
        credential_gate(session),
        GateStatus(
            name="Kill switch",
            ready=not risk.is_killed,
            detail="Engaged — release before trading" if risk.is_killed else "Clear",
        ),
    ]


def require_connected(session: str | None = None) -> None:
    """Refuse unless a broker is connected. For reads, and only reads.

    **Reading is not trading, and the two need different gates.** Order entry
    goes through `require_armed`, which is the whole set: live environment,
    live flag, credentials, kill switch clear. Asking the venue what it holds
    places no order and risks nothing, so the only precondition that bears on
    it is whether there is a broker to ask.

    Every read here used `require_armed`, so funds, positions, the order book
    and the day's fills all required the system to be armed for live trading.
    An operator who had connected a broker and was deliberately in paper mode
    -- the state this system is supposed to sit in -- could not see their own
    balance, and the refusal named the environment, which is a setting they
    should not change to read a number.

    This is the same correction commit 6d3dd00 made for intraday candles, and
    for the same reason: the first gate to fail was deciding an answer it had
    no bearing on.

    Raises:
        HTTPException: 409 when no broker is connected. The gate's own words,
            which distinguish "no keys stored" from "keys present but empty".
    """
    gate = credential_gate(session)
    if not gate.ready:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "no broker is connected",
                "blocked_by": [{"gate": gate.name, "detail": gate.detail}],
            },
        )


def require_armed(risk: RiskEngine, session: str | None = None) -> None:
    """Refuse unless every gate is open, naming the ones that are not.

    For order entry only. Reads use `require_connected`.
    """
    blocked = [g for g in live_gates(risk, session) if not g.ready]
    if blocked:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "live trading is not armed",
                "blocked_by": [{"gate": g.name, "detail": g.detail} for g in blocked],
            },
        )
    risk.raise_if_killed()
