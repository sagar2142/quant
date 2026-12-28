"""Minting a Groww access token — MASTER_PLAN §21.

**Groww issues an API key and a secret; the access token is derived from them.**
Asking an operator to paste a token was asking for the wrong thing: the token
is not something Groww hands out, it is something you mint, and it expires
every morning at 06:00 IST. A console that demands a fresh one daily is a
console nobody uses by Thursday.

The exchange, exactly as Groww's own client performs it:

    POST https://api.groww.in/v1/token/api/access
    Authorization: Bearer <api key>
    {"key_type": "approval",
     "checksum": sha256(secret + str(timestamp)),
     "timestamp": <unix seconds>}

The checksum is what proves possession of the secret without sending it, and
the timestamp is what stops a captured checksum being replayed tomorrow. The
secret never leaves this process.

**There is a hard budget: 150 mints per 24 hours.** So the token is cached
until it expires rather than fetched per request, and a 401 triggers exactly
one re-mint. Minting on every call would exhaust the day's allowance before
lunch and lock the account out of trading — a self-inflicted outage during
market hours.
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

import httpx

from core.clock import UTC, utc_now

__all__ = [
    "DAILY_MINT_BUDGET",
    "REMINT_COOLDOWN_SECONDS",
    "MintedToken",
    "cached_access_token",
    "forget_cached_tokens",
    "groww_expiry",
    "mint_access_token",
    "mint_history",
]

TOKEN_URL = "https://api.groww.in/v1/token/api/access"  # noqa: S105 - a URL, not a secret
REQUEST_TIMEOUT_SECONDS = 15.0

#: Groww invalidates every token at 06:00 IST, which is 00:30 UTC.
EXPIRY_HOUR_UTC = 0
EXPIRY_MINUTE_UTC = 30


class GrowwAuthError(RuntimeError):
    """A token could not be minted. Never swallowed: without one, nothing trades."""


@dataclass(frozen=True)
class MintedToken:
    token: str
    expires_at: datetime


def _checksum(secret: str, timestamp: int) -> str:
    """SHA-256 of the secret concatenated with the timestamp.

    Proves possession of the secret without transmitting it, and is worthless
    tomorrow because the timestamp is part of what was hashed.
    """
    return hashlib.sha256(f"{secret}{timestamp}".encode()).hexdigest()


def groww_expiry(now: datetime | None = None) -> datetime:
    """The next 06:00 IST, as UTC.

    Computed rather than assumed to be "in 24 hours": a token minted at 05:50
    IST is valid for ten minutes, and treating it as a day old is how a
    position gets opened with a credential that expired mid-order.
    """
    moment = now or utc_now()
    expiry = moment.replace(
        hour=EXPIRY_HOUR_UTC, minute=EXPIRY_MINUTE_UTC, second=0, microsecond=0, tzinfo=UTC
    )
    if expiry <= moment:
        expiry += timedelta(days=1)
    return expiry


def _raise_for_status(response: httpx.Response) -> None:
    """Turn a failed mint into a message that says what to do about it."""
    if response.status_code == httpx.codes.BAD_REQUEST:
        # Groww puts the useful part in a nested display message. Surfaced,
        # because "Bad Request" alone does not distinguish a wrong secret from
        # a key whose approval was never granted.
        try:
            detail = response.json().get("error", {}).get("displayMessage", "")
        except ValueError:
            detail = ""
        raise GrowwAuthError(f"Groww rejected the key and secret: {detail or 'bad request'}")
    if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
        raise GrowwAuthError(
            "Groww's token limit is 150 mints per 24 hours and it has been reached. "
            "The existing token stays valid until 06:00 IST."
        )
    if not response.is_success:
        raise GrowwAuthError(f"Groww returned HTTP {response.status_code} minting a token")


def mint_access_token(api_key: str, secret: str, client: httpx.Client | None = None) -> MintedToken:
    """Exchange an API key and secret for a live access token.

    Raises:
        GrowwAuthError: on any failure. Never returns a placeholder — a caller
            holding a fabricated token would send orders that are rejected at
            the venue, one at a time, with no obvious cause.
    """
    if not api_key.strip():
        raise GrowwAuthError("Groww API key is empty")
    if not secret.strip():
        raise GrowwAuthError("Groww API secret is empty")

    timestamp = int(time.time())
    payload = {
        "key_type": "approval",
        "checksum": _checksum(secret.strip(), timestamp),
        "timestamp": timestamp,
    }
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "x-request-id": str(uuid.uuid4()),
        "x-client-id": "growwapi",
        "x-api-version": "1.0",
    }

    http = client or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)
    try:
        response = http.post(TOKEN_URL, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise GrowwAuthError(f"could not reach Groww to mint a token: {exc}") from exc
    finally:
        if client is None:
            http.close()

    _raise_for_status(response)

    try:
        token = response.json()["token"]
    except (ValueError, KeyError, TypeError) as exc:
        raise GrowwAuthError("Groww's token response did not contain a token") from exc
    if not isinstance(token, str) or not token:
        raise GrowwAuthError("Groww returned an empty token")

    return MintedToken(token=token, expires_at=groww_expiry())


#: Minted tokens, by key, for the life of the process.
#:
#: **The budget is 150 mints per 24 hours and it is shared by everything using
#: the key.** Caching on the broker instance was not enough: `broker_for`
#: constructs an adapter per request -- deliberately, so a session notional
#: budget cannot be spent across unrelated requests -- so instance state lives
#: exactly one request and every request minted again. The console polls
#: `/vitals` once a second, which is 150 mints in two and a half minutes and
#: then a locked-out account for the rest of the day, during market hours.
#:
#: Keyed by a digest rather than the key itself, so a dictionary repr in a
#: traceback cannot print a credential.
_TOKENS: dict[str, MintedToken] = {}

#: Sync endpoints run in a threadpool, so two requests can miss the cache at
#: once. The lock makes that one mint rather than two.
_LOCK = threading.Lock()


def forget_cached_tokens() -> None:
    """Drop every cached token and its mint history. For tests."""
    with _LOCK:
        _TOKENS.clear()
        _LAST_FORCED.clear()
        _MINTS.clear()


#: Never mint more often than this, whatever the caller asks for.
#:
#: The 401 retry asked for a forced mint, and `broker_for` builds an adapter
#: per request, so a persistent 401 minted once per request -- at a one-second
#: poll that is the whole day's allowance in two and a half minutes, and then
#: an account that cannot mint until 06:00 IST. A forced mint is now a request,
#: not a command.
REMINT_COOLDOWN_SECONDS = 120.0

#: A local ceiling under Groww's, so the budget is refused here with a message
#: rather than upstream with a lockout. The headroom is for the mints this
#: process cannot see: another process, another machine, the same key.
DAILY_MINT_BUDGET = 100

#: When each fingerprint last minted *under duress*, and every mint in the
#: current window. The two are separate on purpose: the cooldown exists to stop
#: a rejected token being re-minted over and over, and must not stand in the way
#: of the first replacement, which is the one that fixes the ordinary 06:00 IST
#: expiry.
_LAST_FORCED: dict[str, datetime] = {}
_MINTS: dict[str, list[datetime]] = {}


def mint_history(api_key: str) -> int:
    """How many times this key has minted here in the last 24 hours."""
    fingerprint = _fingerprint(api_key)
    with _LOCK:
        return len(_recent(fingerprint))


def _fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.strip().encode()).hexdigest()


def _recent(fingerprint: str) -> list[datetime]:
    """Mints inside the trailing 24 hours, pruned in place. Caller holds the lock."""
    cutoff = utc_now() - timedelta(hours=24)
    kept = [at for at in _MINTS.get(fingerprint, []) if at > cutoff]
    _MINTS[fingerprint] = kept
    return kept


def cached_access_token(
    api_key: str,
    secret: str,
    client: httpx.Client | None = None,
    force: bool = False,
    replacing: str | None = None,
) -> MintedToken:
    """A live token for this key, minting one only when there is no fresh one.

    Shared across broker instances, which is the whole point: a token is a
    property of the credential, not of the object that happens to hold it.

    Args:
        force: Prefer a new token over a cached one. A request rather than a
            command -- see `replacing` and the cooldown.
        replacing: The token the caller just had rejected. Only the caller
            holding the newest token may replace it; anyone still carrying an
            older one is told about the replacement instead of minting another.
            This is what collapses a burst of concurrent 401s into one mint.

    Raises:
        GrowwAuthError: when this process has spent its own budget. Refused
            here, with the count, rather than upstream where the answer is a
            locked-out account until 06:00 IST.
    """
    fingerprint = _fingerprint(api_key)
    with _LOCK:
        held = _TOKENS.get(fingerprint)
        fresh = held is not None and utc_now() < held.expires_at

        if held is not None and fresh and not force:
            return held

        if force and held is not None:
            # Someone already replaced the token this caller was holding, so
            # the retry can use theirs.
            if replacing is not None and held.token != replacing:
                return held
            last = _LAST_FORCED.get(fingerprint)
            if last is not None and (utc_now() - last).total_seconds() < REMINT_COOLDOWN_SECONDS:
                # Too soon. Hand back what there is: a second mint this quickly
                # cannot be answering a different question than the first.
                if fresh:
                    return held
                raise GrowwAuthError(
                    "Groww's token was rejected and one was minted moments ago, so this "
                    f"is not re-minted for another {REMINT_COOLDOWN_SECONDS:.0f}s. "
                    "A token that fails immediately after minting is a credential "
                    "problem rather than an expiry."
                )

        spent = _recent(fingerprint)
        if len(spent) >= DAILY_MINT_BUDGET:
            raise GrowwAuthError(
                f"this process has minted {len(spent)} Groww tokens in 24 hours and will "
                f"not mint more; Groww's own limit is 150 and reaching it locks the "
                "account out until 06:00 IST. Something is re-minting in a loop."
            )

        minted = mint_access_token(api_key, secret, client=client)
        _TOKENS[fingerprint] = minted
        if force:
            _LAST_FORCED[fingerprint] = utc_now()
        spent.append(utc_now())
        return minted
