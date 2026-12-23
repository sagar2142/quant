"""The kill switch, kept where a restart cannot clear it -- MASTER_PLAN §8.

`RiskEngine` holds the halt in memory. The API runs under a reloader, so saving
any source file restarted the process and released the switch with nobody
deciding to. A halt that a restart undoes is not a halt; the `kill_switch` table
was created for exactly this and nothing read or wrote it.

SQL only. When to consult it, and what to do when it cannot be reached, belong
to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["KillState", "read_kill", "write_engaged", "write_released"]


@dataclass(frozen=True)
class KillState:
    engaged: bool
    reason: str = ""
    engaged_by: str = ""


def read_kill(conn: Any) -> KillState:
    """The recorded state. A missing row reads as engaged.

    The migration inserts the single row, so its absence means the table was
    altered by hand. Guessing "not halted" from that is the expensive direction.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT engaged, reason, engaged_by FROM kill_switch WHERE id")
        row = cur.fetchone()
    if row is None:
        return KillState(True, "the kill_switch row is missing", "system")
    return KillState(bool(row[0]), str(row[1] or ""), str(row[2] or ""))


def write_engaged(conn: Any, reason: str, engaged_by: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO kill_switch (id, engaged, engaged_by, reason, engaged_at)
            VALUES (TRUE, TRUE, %(by)s, %(reason)s, now())
            ON CONFLICT (id) DO UPDATE
            SET engaged = TRUE, engaged_by = EXCLUDED.engaged_by, reason = EXCLUDED.reason,
                engaged_at = now(), released_by = NULL, released_at = NULL
            """,
            {"by": engaged_by, "reason": reason},
        )


def write_released(conn: Any, released_by: str) -> None:
    """Clear the halt, keeping who engaged it and why."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE kill_switch SET engaged = FALSE, released_by = %s, released_at = now()",
            [released_by],
        )
