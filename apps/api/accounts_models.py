"""What an account looks like on the wire — MASTER_PLAN §21.

Request and response shapes, with their validation. Separated from the routes
because the constraints here are the contract: a password length, an email
shape, a settings key that is allowed to exist. Reading them should not mean
reading the handlers that enforce everything else.

**No secret is ever a response field.** An account is returned with its email
and its preferences; the password hash, the salt and the broker credentials are
not on `AccountResponse` at all, so no handler can leak one by returning the
wrong object.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from apps.api.credentials import MIN_PASSWORD_LENGTH

#: Enough to reject a typo, not enough to reject a real address.
#:
#: Deliberately not `EmailStr`: that needs `email-validator`, which is not in
#: this project's dependencies, and adding a package so a single-operator
#: console can pedantically parse an address it will never send mail to is a
#: poor trade. Anything with a local part, an @ and a dot in the domain passes.
EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

__all__ = [
    "EMAIL_PATTERN",
    "AccountResponse",
    "LoginRequest",
    "RegisterRequest",
    "SettingsRequest",
    "StatusResponse",
]


class RegisterRequest(BaseModel):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=254)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=256)
    display_name: str = Field(default="", max_length=80)


class LoginRequest(BaseModel):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class SettingsRequest(BaseModel):
    """Display and workflow preferences.

    Nothing here decides money. Position limits and the kill switch belong to
    the risk engine, not to a per-user blob an account could quietly widen.
    """

    #: Which exchange every screen opens on.
    default_venue: str | None = Field(default=None, pattern="^(NSE|BSE)$")
    #: Capital the order ticket sizes against. A string, because it is money
    #: and money is never a float (§14.1.2).
    default_capital: str | None = None
    #: Sessions of history a chart loads by default. 0 is everything.
    default_sessions: int | None = Field(default=None, ge=0, le=10_000)
    #: Candle size charts open at.
    default_interval: str | None = Field(default=None, pattern="^(1m|5m|10m|1h|4h|1d|1w)$")
    #: Moving averages drawn over price. Empty means none.
    chart_overlays: list[int] | None = None
    #: Logarithmic price axis by default — right for multi-year spans, where a
    #: linear axis makes an old 10% move look smaller than a recent one.
    default_log_scale: bool | None = None
    #: Order type the ticket opens on.
    default_order_type: str | None = Field(default=None, pattern="^(MARKET|LIMIT)$")
    #: Names the watchlist starts with.
    watchlist: list[str] | None = None
    #: Seconds between vitals polls. Zero stops polling entirely.
    refresh_seconds: int | None = Field(default=None, ge=0, le=3600)


class AccountResponse(BaseModel):
    user_id: str
    email: str
    display_name: str
    settings: dict[str, Any]
    created_at: str
    last_login_at: str | None


class StatusResponse(BaseModel):
    signed_in: bool
    account: AccountResponse | None
    #: Whether accounts can be used at all — they need the database.
    accounts_available: bool
    #: Whether the API itself requires a token. False means an account is
    #: identification, not protection, and the console says so.
    api_token_configured: bool
    #: How many accounts exist. A fresh install shows "register", not "sign in".
    user_count: int
    #: Which database holds accounts: "mongodb" or "postgres". Reported so the
    #: console can name the right thing to start. It used to tell every
    #: operator to start Postgres, which is wrong advice on a Mongo install and
    #: sends them to debug a database the system is not using.
    backend: str = "postgres"
