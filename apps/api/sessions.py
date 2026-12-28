"""Who is signed in, and how that survives a page load — MASTER_PLAN §21.

A session is a random token in an HttpOnly cookie; the server stores only its
hash. That asymmetry is the whole design: a leaked sessions collection cannot
be replayed, because what it holds is not what a browser presents.

**Two stores, one shape.** Accounts live in Mongo where one is configured and
in the local database otherwise, and both paths produce the same
`AccountResponse`. The routes above never learn which one answered.

**An expired or unknown token returns `None`, never raises.** Not being signed
in is the ordinary state of a browser, not an error, and the console renders a
signed-out view rather than an error page.
"""

from __future__ import annotations

import json
import secrets
import uuid
from datetime import timedelta
from typing import Annotated, Any

from fastapi import Cookie, HTTPException, Response

from apps.api.account_store import AccountRecord, MongoAccountStore, active_store
from apps.api.accounts_models import AccountResponse
from apps.api.credentials import token_hash
from core.clock import utc_now
from ops.db import optional_connection

#: Name of the cookie the browser carries. One name, defined once: a mismatch
#: between the setter and the reader signs everyone out silently.
SESSION_COOKIE = "neutron_session"

#: How long a session stays valid. A trading console left open overnight should
#: ask again in the morning.
SESSION_HOURS = 12

#: The signed-in user, as FastAPI reads it off the request.
SessionCookie = Annotated[str | None, Cookie(alias=SESSION_COOKIE)]

__all__ = [
    "SESSION_COOKIE",
    "SESSION_HOURS",
    "SessionCookie",
    "account_from_record",
    "account_from_row",
    "current_account",
    "current_from_token",
    "issue_session",
    "mongo_session",
    "set_session_cookie",
    "write_settings",
]


def account_from_row(row: tuple[Any, ...]) -> AccountResponse:
    return AccountResponse(
        user_id=str(row[0]),
        email=str(row[1]),
        display_name=str(row[2] or ""),
        settings=row[3] or {},
        created_at=row[4].isoformat(),
        last_login_at=row[5].isoformat() if row[5] else None,
    )


def account_from_record(record: AccountRecord) -> AccountResponse:
    """A Mongo document, in the same shape the Postgres path returns.

    One response model for both backends, so the console cannot tell which
    database it is talking to — and so a bug in one backend shows up as a
    difference in behaviour rather than a difference in schema.
    """
    return AccountResponse(
        user_id=record.user_id,
        email=record.email,
        display_name=record.display_name,
        settings=record.settings,
        created_at=record.created_at.isoformat(),
        last_login_at=record.last_login_at.isoformat() if record.last_login_at else None,
    )


def set_session_cookie(response: Response, token: str) -> None:
    """Put the session token in a cookie the page's scripts cannot read."""
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_HOURS * 3600,
        httponly=True,
        samesite="lax",
        # Not `secure`: this is served over http on loopback, and a Secure
        # cookie would simply never be sent. Stated rather than left as an
        # oversight — behind TLS this must become True.
        secure=False,
        path="/",
    )


def mongo_session(store: MongoAccountStore, user_id: str, response: Response) -> None:
    """Mint a session in Mongo and set the cookie. Only the hash is stored."""
    token = secrets.token_urlsafe(32)
    store.start_session(token_hash(token), user_id, utc_now() + timedelta(hours=SESSION_HOURS))
    set_session_cookie(response, token)


def current_from_token(token: str | None) -> AccountResponse | None:
    """The signed-in account, or None. Expired sessions are removed as seen."""
    if not token:
        return None
    store = active_store()
    if store is not None:
        record = store.find_by_session(token_hash(token))
        return account_from_record(record) if record else None
    with optional_connection() as connection:
        if connection is None:
            return None
        with connection.cursor() as cur:
            cur.execute(
                "SELECT u.user_id, u.email, u.display_name, u.settings, u.created_at, "
                "u.last_login_at, s.expires_at FROM sessions s "
                "JOIN users u ON u.user_id = s.user_id WHERE s.token_hash = %s",
                [token_hash(token)],
            )
            found = cur.fetchone()
            if found is None:
                return None
            if found[6] <= utc_now():
                cur.execute("DELETE FROM sessions WHERE token_hash = %s", [token_hash(token)])
                connection.commit()
                return None
            cur.execute(
                "UPDATE sessions SET last_seen_at = now() WHERE token_hash = %s",
                [token_hash(token)],
            )
            connection.commit()
    return account_from_row(found[:6])


def issue_session(connection: Any, user_id: uuid.UUID, response: Response) -> None:
    """Mint a session in Postgres, store only its hash, and set the cookie."""
    token = secrets.token_urlsafe(32)
    expires = utc_now() + timedelta(hours=SESSION_HOURS)
    with connection.cursor() as cur:
        cur.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
            [token_hash(token), str(user_id), expires],
        )
    connection.commit()
    set_session_cookie(response, token)


#: The session cookie, as FastAPI reads it off a request.


def current_account(session: str | None) -> AccountResponse | None:
    """The signed-in account, for other routers that need it."""
    return current_from_token(session)


def write_settings(user_id: str, settings: dict[str, Any]) -> None:
    """Replace an account's settings blob.

    Used by the broker-key router, which owns a slice of the same document.
    Replacement rather than merge, because the caller has already merged what
    it wanted to keep — merging twice would make a deletion impossible.
    """
    store = active_store()
    if store is not None:
        if store.save_settings(user_id, settings) is None:
            raise HTTPException(status_code=503, detail="accounts need the database")
        return
    with optional_connection() as connection:
        if connection is None:
            raise HTTPException(status_code=503, detail="accounts need the database")
        with connection.cursor() as cur:
            cur.execute(
                "UPDATE users SET settings = %s WHERE user_id = %s",
                [json.dumps(settings), user_id],
            )
        connection.commit()


#: How long the account count is trusted without asking again.
#:
#: Short on purpose. This exists to collapse a burst of polls into one query,
