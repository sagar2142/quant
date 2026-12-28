"""Bring an existing database up to the current schema.

python -m apps.cli.migrate            # say what is missing
python -m apps.cli.migrate --apply    # and apply it
"""

from __future__ import annotations

import argparse
import sys

from ops.db import optional_connection
from ops.migrations import apply_pending, pending


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply missing schema migrations")
    parser.add_argument("--apply", action="store_true", help="Apply them, not just list them")
    args = parser.parse_args(argv)

    with optional_connection() as conn:
        if conn is None:
            return 1
        missing = [p.name for p in pending(conn)]
        if not missing:
            print("schema is current")
            return 0
        if not args.apply:
            print("missing: " + ", ".join(missing))
            print("apply with: python -m apps.cli.migrate --apply")
            return 1
        print("applied: " + ", ".join(apply_pending(conn)))
    return 0


if __name__ == "__main__":
    sys.exit(run())
