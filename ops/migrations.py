"""Applying schema changes to a database that already exists -- MASTER_PLAN §13.7.

Postgres runs `db/migrations/` once, when the container's volume is first
created. A file added afterwards never reaches a database that is already
running, and the first sign of it is a query failing on a missing column.

**Only files listed here are ever replayed.** The first six create types and
tables unconditionally, so running one twice is an error; they are applied as a
set or not at all. Later files are written to be additive and repeatable, and
each names the table that proves it ran.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["MIGRATIONS", "apply_pending", "pending"]

MIGRATIONS = Path(__file__).resolve().parent.parent / "db" / "migrations"

#: Present once the base set has run.
BASE_SENTINEL = "hypotheses"

#: Later files, and the table each one creates.
ADDITIVE = {"007_live_orders.sql": "account_marks"}


def _exists(conn: Any, table: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", [table])
        return cur.fetchone()[0] is not None


def pending(conn: Any) -> list[Path]:
    """Migration files this database has not had, in order."""
    files = sorted(MIGRATIONS.glob("*.sql"))
    if not _exists(conn, BASE_SENTINEL):
        return files
    return [p for p in files if p.name in ADDITIVE and not _exists(conn, ADDITIVE[p.name])]


def apply_pending(conn: Any) -> list[str]:
    """Apply what is missing and commit. Returns the file names applied."""
    todo = pending(conn)
    for path in todo:
        with conn.cursor() as cur:
            cur.execute(path.read_text(encoding="utf-8"))
    conn.commit()
    return [p.name for p in todo]
