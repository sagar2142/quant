"""Operator accounts — MASTER_PLAN §13.7, §21.

**What this is, and what it is not.** This identifies which operator is acting
and carries their preferences. It is not, on its own, a security boundary: the
API binds to loopback and anything already on this machine can call it
directly. `NEUTRON_API_TOKEN` is what decides whether the API answers at all
(see `apps.api.auth`), and an account screen in front of an open API would be
theatre — which on a system that can place real orders is worse than nothing.

That distinction is reported honestly by `GET /account/status`, so the console
can say "signed in, and the API is open to anything on this machine" rather
than implying a lock that is not there.

**Passwords are hashed with scrypt from the standard library.** Memory-hard, so
a stolen table cannot be brute-forced at the speed a plain digest allows. The
parameters are stored per row, so they can be raised later without invalidating
every existing password.

**Session tokens are never stored.** What is stored is their SHA-256, so a
leaked `sessions` table cannot be replayed. Comparison is constant-time
throughout: a wrong password and a wrong token both take the same time as a
right one.

**No broker credentials here.** Kite keys stay in the environment. A database
row is backed up, replicated and readable by anyone who can query it, and a key
that can move money should be in none of those places.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Response, status

from apps.api.account_store import AccountRecord, active_store
from apps.api.accounts_models import (
    AccountResponse,
    LoginRequest,
    RegisterRequest,
    SettingsRequest,
    StatusResponse,
)
from apps.api.auth import token_is_configured
from apps.api.credentials import (
    SCRYPT_N,
    SCRYPT_P,
    SCRYPT_R,
    StoredPassword,
    hash_password,
    token_hash,
    verify_password,
)
from apps.api.sessions import (
    SESSION_COOKIE,
    SessionCookie,
    account_from_record,
    account_from_row,
    current_account,
    current_from_token,
    issue_session,
    mongo_session,
    write_settings,
)
from core.clock import utc_now
from ops.db import database_answers, optional_connection

__all__ = [
    "SESSION_COOKIE",
    "SessionCookie",
    "StoredPassword",
    "build_accounts_router",
    "current_account",
    "hash_password",
    "verify_password",
    "write_settings",
]

#: scrypt work factors. `n` dominates both time and memory; 2^14 with r=8 is
#: roughly 16MB per hash, which is slow enough to matter to an attacker and
#: unnoticeable on a single interactive login.


#: not to hold an answer across a meaningful stretch of time.
USER_COUNT_TTL_SECONDS = 2.0


@dataclass
class _UserCount:
    """The last count, and when it stops being trusted."""

    deadline: float = 0.0
    value: int = 0


_count = _UserCount()


def forget_user_count() -> None:
    """Drop the cached count. Called wherever an account is created."""
    _count.deadline = 0.0


def _user_count(store: Any) -> int:
    """How many accounts exist, asked at most once every few seconds.

    **Only the count is cached, and deliberately not availability.** Both were
    at first, and it was wrong twice over. Whether the database is reachable is
    a health signal, and a health signal that reports "up" for two seconds
    after the database went down is worse than a slow one. It is also
    unnecessary: `available()` costs a round trip only when the client has to
    be built, and the client is cached now — measured at 2ms against 60ms for
    the count. There was nothing to win and a true answer to lose.

    **Nothing about the caller is cached.** Whether a particular session is
    signed in is resolved from its own cookie on every request and never stored
    here; a shared cache of that would eventually hand one session's identity
    to another, which is a security bug wearing a performance improvement's
    clothes.

    The count cannot change except through a request this module also serves,
    and that path clears the cache outright, so the two-second window only
    applies to a second browser registering an account elsewhere.
    """
    now = time.monotonic()
    if now < _count.deadline:
        return _count.value
    _count.value = store.count()
    _count.deadline = now + USER_COUNT_TTL_SECONDS
    return _count.value


def account_status(session: str | None) -> StatusResponse:
    """Who is signed in, and whether accounts mean anything on this install."""
    store = active_store()
    if store is not None:
        available = store.available()
        count = _user_count(store) if available else 0
        current = current_from_token(session) if available else None
        return StatusResponse(
            signed_in=current is not None,
            account=current,
            accounts_available=available,
            api_token_configured=token_is_configured(),
            user_count=count,
            backend="mongodb",
        )
    if not database_answers():
        # Asked first because the console cannot draw itself until this
        # returns, and a connection attempt waits five seconds to fail.
        return StatusResponse(
            signed_in=False,
            account=None,
            accounts_available=False,
            api_token_configured=token_is_configured(),
            user_count=0,
            backend="postgres",
        )
    with optional_connection() as connection:
        available = connection is not None
        count = 0
        if connection is not None:
            with connection.cursor() as cur:
                cur.execute("SELECT count(*) FROM users")
                row = cur.fetchone()
                count = int(row[0]) if row else 0
    current = current_from_token(session) if available else None
    return StatusResponse(
        signed_in=current is not None,
        account=current,
        accounts_available=available,
        api_token_configured=token_is_configured(),
        user_count=count,
        backend="postgres",
    )


def createaccount_from_row(request: RegisterRequest, response: Response) -> AccountResponse:
    """Create an account and sign it in."""
    # The user count is about to change, and a status poll a moment later
    # showing the old one would tell a first-time operator their account was
    # not created. Cleared before the write rather than after, so a failure
    # part-way through cannot leave a stale count behind it.
    forget_user_count()
    digest, salt = hash_password(request.password)
    store = active_store()
    if store is not None:
        if not store.available():
            raise HTTPException(
                status_code=503, detail="accounts need the database; start it and retry"
            )
        if store.find_by_email(request.email) is not None:
            raise HTTPException(status_code=409, detail="that email is already registered")
        record = store.create(
            AccountRecord(
                user_id=str(uuid.uuid4()),
                email=request.email,
                display_name=request.display_name,
                settings={},
                created_at=utc_now(),
                last_login_at=None,
                password_hash=digest,
                password_salt=salt,
                scrypt_n=SCRYPT_N,
                scrypt_r=SCRYPT_R,
                scrypt_p=SCRYPT_P,
            )
        )
        mongo_session(store, record.user_id, response)
        return account_from_record(record)
    with optional_connection() as connection:
        if connection is None:
            raise HTTPException(
                status_code=503, detail="accounts need the database; start it and retry"
            )
        with connection.cursor() as cur:
            cur.execute("SELECT 1 FROM users WHERE lower(email) = lower(%s)", [request.email])
            if cur.fetchone():
                raise HTTPException(status_code=409, detail="that email is already registered")
            cur.execute(
                "INSERT INTO users (email, display_name, password_hash, password_salt, "
                "scrypt_n, scrypt_r, scrypt_p) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                "RETURNING user_id, email, display_name, settings, created_at, last_login_at",
                [request.email, request.display_name, digest, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P],
            )
            created = cur.fetchone()
        if created is None:  # pragma: no cover - RETURNING always yields
            raise HTTPException(status_code=500, detail="account was not created")
        connection.commit()
        issue_session(connection, created[0], response)
    return account_from_row(created)


def sign_in(request: LoginRequest, response: Response) -> AccountResponse:
    """Sign in.

    The failure is identical for an unknown email and a wrong password, and
    takes the same time: distinguishing them tells a prober which addresses
    exist, and returning early tells them by the clock instead.
    """
    denied = HTTPException(status_code=401, detail="email or password is incorrect")
    store = active_store()
    if store is not None:
        record = store.find_by_email(request.email)
        if record is None or record.password_hash is None or record.password_salt is None:
            # Hashed anyway, so an unknown address and a wrong password cost
            # the same time. Returning early here tells a prober by the clock
            # what the identical message refuses to tell them in words.
            hash_password(request.password)
            raise denied
        if not verify_password(
            request.password,
            StoredPassword(
                digest=record.password_hash,
                salt=record.password_salt,
                n=record.scrypt_n,
                r=record.scrypt_r,
                p=record.scrypt_p,
            ),
        ):
            raise denied
        store.touch_login(record.user_id)
        mongo_session(store, record.user_id, response)
        return account_from_record(record)
    with optional_connection() as connection:
        if connection is None:
            raise HTTPException(status_code=503, detail="accounts need the database")
        with connection.cursor() as cur:
            cur.execute(
                "SELECT user_id, email, display_name, settings, created_at, last_login_at, "
                "password_hash, password_salt, scrypt_n, scrypt_r, scrypt_p "
                "FROM users WHERE lower(email) = lower(%s)",
                [request.email],
            )
            found = cur.fetchone()
        if found is None:
            hash_password(request.password)
            raise denied
        if not verify_password(
            request.password,
            StoredPassword(
                digest=bytes(found[6]),
                salt=bytes(found[7]),
                n=int(found[8]),
                r=int(found[9]),
                p=int(found[10]),
            ),
        ):
            raise denied

        with connection.cursor() as cur:
            cur.execute(
                "UPDATE users SET last_login_at = now() WHERE user_id = %s", [str(found[0])]
            )
        connection.commit()
        issue_session(connection, found[0], response)
    return account_from_row(found[:6])


def sign_out(response: Response, session: str | None) -> dict[str, bool]:
    """Sign out, deleting the session rather than merely forgetting it."""
    store = active_store()
    if session and store is not None:
        store.end_session(token_hash(session))
    elif session:
        with optional_connection() as connection:
            if connection is not None:
                with connection.cursor() as cur:
                    cur.execute("DELETE FROM sessions WHERE token_hash = %s", [token_hash(session)])
                connection.commit()
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"signed_out": True}


def save_settings(request: SettingsRequest, session: str | None) -> AccountResponse:
    """Merge preferences into the account.

    Merged rather than replaced, so a console that knows about three settings
    does not erase a fourth it has never heard of.
    """
    account = current_from_token(session)
    if account is None:
        raise HTTPException(status_code=401, detail="sign in to change settings")

    supplied = {k: v for k, v in request.model_dump().items() if v is not None}
    merged = {**account.settings, **supplied}
    store = active_store()
    if store is not None:
        record = store.save_settings(account.user_id, merged)
        if record is None:
            raise HTTPException(status_code=503, detail="accounts need the database")
        return account_from_record(record)
    with optional_connection() as connection:
        if connection is None:
            raise HTTPException(status_code=503, detail="accounts need the database")
        with connection.cursor() as cur:
            cur.execute(
                "UPDATE users SET settings = %s WHERE user_id = %s "
                "RETURNING user_id, email, display_name, settings, created_at, last_login_at",
                [json.dumps(merged), account.user_id],
            )
            updated = cur.fetchone()
        connection.commit()
    if updated is None:  # pragma: no cover - the account was just read
        raise HTTPException(status_code=404, detail="account not found")
    return account_from_row(updated)


def build_accounts_router() -> APIRouter:
    """Register, sign in, sign out, and per-operator settings."""
    router = APIRouter(prefix="/account", tags=["account"])

    @router.get("/status", response_model=StatusResponse)
    def status_(session: SessionCookie = None) -> StatusResponse:
        """Who is signed in, and whether accounts mean anything here."""
        return account_status(session)

    @router.post("/register", response_model=AccountResponse, status_code=status.HTTP_201_CREATED)
    def register(request: RegisterRequest, response: Response) -> AccountResponse:
        """Create an account and sign it in."""
        return createaccount_from_row(request, response)

    @router.post("/login", response_model=AccountResponse)
    def login(request: LoginRequest, response: Response) -> AccountResponse:
        """Sign in."""
        return sign_in(request, response)

    @router.post("/logout")
    def logout(response: Response, session: SessionCookie = None) -> dict[str, bool]:
        """Sign out."""
        return sign_out(response, session)

    @router.put("/settings", response_model=AccountResponse)
    def update_settings(request: SettingsRequest, session: SessionCookie = None) -> AccountResponse:
        """Merge preferences into the account."""
        return save_settings(request, session)

    return router
