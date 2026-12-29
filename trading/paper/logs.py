"""The paper account's append-only logs: one JSON object per line -- MASTER_PLAN §20.

Beside the state file and not in it. The state is current and small; these are
history and grow, and rewriting them on every cycle would put all of it at risk
each time.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

__all__ = ["append_row", "read_rows"]


def append_row(path: Path, row: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def read_rows(path: Path) -> list[dict[str, str]]:
    """Every row, oldest first.

    A malformed line is skipped rather than raising: a blotter missing one row
    is worth more than a screen that will not render.
    """
    if not path.is_file():
        return []
    rows: list[dict[str, str]] = []
    for line in filter(str.strip, path.read_text(encoding="utf-8").splitlines()):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows
