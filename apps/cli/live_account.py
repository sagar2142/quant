"""The live account's record, and the two things only a person can settle.

    python -m apps.cli.live_account
    python -m apps.cli.live_account --rebase "moved 50,000 to savings" --operator NAME
    python -m apps.cli.live_account --close-unknown <order id> --reason "not in Groww" --operator NAME

**Rebase** is for money taken out. A withdrawal and a loss are the same number to
the drawdown ladder, so it halts on both, and this says which it was. It also
clears a halt that was earned, so it is written to the audit log.

**Close-unknown** is for an order that was sent, never answered, and is too old
for today's order book to settle. Check the broker's own history first: closing
one that did fill hides a real position.
"""

from __future__ import annotations

import argparse
import sys
import uuid

from core.clock import utc_now
from ops.db import optional_connection
from ops.migrations import pending
from trading.execution.live_ledger import UNRESOLVED, LiveLedger
from trading.execution.live_reconcile import close_unknown


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect or settle the live order record")
    parser.add_argument("--rebase", metavar="REASON", default=None)
    parser.add_argument("--close-unknown", metavar="ORDER_ID", type=uuid.UUID, default=None)
    parser.add_argument("--reason", default="")
    parser.add_argument("--operator", default="")
    return parser.parse_args(argv)


def show(ledger: LiveLedger) -> None:
    usage = ledger.usage(utc_now())
    print(f"traded today      : {usage.notional:,.2f}")
    print(f"unresolved orders : {usage.unresolved}")
    for order_id, symbol, side, quantity, sent in ledger.rows(
        "SELECT o.order_id, i.symbol, o.side::text, o.quantity, o.submitted_at "  # noqa: S608 - constant
        f"FROM orders o JOIN instruments i USING (instrument_id) WHERE mode = 'LIVE' AND {UNRESOLVED}"
    ):
        print(f"  {order_id}  {side} {quantity.normalize():f} {symbol}  sent {sent:%Y-%m-%d %H:%M}")
    for day, opening, last, peak in ledger.rows(
        "SELECT session_date, opening_equity, last_equity, peak_equity FROM account_marks "
        "WHERE mode = 'LIVE' ORDER BY session_date DESC LIMIT 5"
    ):
        print(f"  {day}  open {opening:,.2f}  last {last:,.2f}  peak {peak:,.2f}")


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with optional_connection() as conn:
        if conn is None:
            return 1
        if pending(conn):
            print("schema is behind; run: python -m apps.cli.migrate --apply")
            return 1
        ledger = LiveLedger(conn)
        try:
            if args.rebase is not None:
                changed = ledger.rebase(args.rebase, args.operator)
                print("rebased" if changed else "no balance recorded yet; nothing to rebase")
            elif args.close_unknown is not None:
                closed = close_unknown(ledger, args.close_unknown, args.reason, args.operator)
                print("closed" if closed else "that order is not unresolved; nothing changed")
        except ValueError as exc:
            print(exc)
            return 1
        conn.commit()
        show(ledger)
    return 0


if __name__ == "__main__":
    sys.exit(run())
