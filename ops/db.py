"""Database connections — MASTER_PLAN §13.7.

One place that knows how to reach Postgres, so no module builds a connection
string of its own and none of them disagree about the port.

**A missing database is not a crash.** Research runs on a laptop with the
container stopped are normal, and a validation run that dies because Postgres
is down teaches nothing. `optional_connection` returns None and says why; the
caller decides whether that is fatal. The one thing it must never do is fail
silently, because a run that quietly skipped recording is a trial that never
got counted (§5.2).
"""

from __future__ import annotations

import logging
import socket
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from core.config import settings

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["connection_url", "database_answers", "optional_connection"]

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 5

#: Long enough for a database on this machine or its own network to accept a
#: connection. Windows spends two seconds deciding that a closed local port is
#: closed, and a screen that asks on every load cannot.
ANSWER_TIMEOUT_SECONDS = 0.6


def connection_url() -> str:
    """libpq URL. psycopg does not want SQLAlchemy's driver suffix."""
    return settings.db_url.replace("postgresql+psycopg://", "postgresql://")


def database_answers(timeout: float = ANSWER_TIMEOUT_SECONDS) -> bool:
    """Whether anything is listening where the database should be.

    **For a screen deciding what to show, never for a run deciding whether to
    record.** A slow database fails this and is still a database, and a trial
    skipped for that reason is one the counter never hears of (§5.2). Those use
    `optional_connection`, which waits.
    """
    target = urlsplit(connection_url())
    try:
        with socket.create_connection((target.hostname or "", target.port or 5432), timeout):
            return True
    except (OSError, ValueError):
        return False


@contextmanager
def optional_connection() -> Iterator[Any | None]:
    """Yield a connection, or None when Postgres cannot be reached.

    Yields:
        An open psycopg connection, closed on exit, or None. The reason is
        printed rather than logged quietly: a caller that silently skipped
        recording would leave the trial counter understated, which is the exact
        failure the counter exists to prevent.
    """
    try:
        import psycopg  # noqa: PLC0415 - optional at runtime, not at import
    except ImportError:
        print("  psycopg is not installed; this run will not be recorded")
        yield None
        return

    try:
        conn = psycopg.connect(connection_url(), connect_timeout=CONNECT_TIMEOUT_SECONDS)
    except psycopg.Error as exc:
        print(f"  Postgres unreachable ({exc.__class__.__name__}); this run will not be recorded")
        print("  start it with: docker compose up -d postgres")
        yield None
        return

    try:
        yield conn
    finally:
        conn.close()
