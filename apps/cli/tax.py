"""Realised gains by financial year, and what is close to turning long-term.

    python -m apps.cli.tax                 # the paper account
    python -m apps.cli.tax --live          # recorded live fills

An estimate to plan with. See `engine.tax_lots` for what it leaves out.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

from core.calendars import IST
from core.clock import utc_now
from core.instruments import InstrumentId
from core.orders import Side
from engine.tax_lots import Lot, TaxRates, Trade, match_lots, summarise_years
from ops.db import optional_connection
from trading.paper.state import PaperStateStore

__all__ = ["run", "turning_long_term"]

#: Selling inside this many days of the twelve-month mark is worth a second look.
NEAR_DAYS = 45


def paper_trades(root: Path) -> list[Trade]:
    """The paper account's trades, in the shares it holds now.

    A purchase before a 1:1 bonus becomes twice the shares at half the price, so
    that a sale after it can be matched to what those shares cost.
    """
    store = PaperStateStore(root)
    trades = [
        Trade(
            instrument_id=InstrumentId(row["instrument_id"]),
            side=Side(row["side"]),
            quantity=Decimal(row["quantity"]),
            price=Decimal(row["price"]),
            day=date.fromisoformat(row["session"][:10]),
        )
        for row in store.fill_history()
    ]
    for change in store.change_history():
        old, new = Decimal(change["old_quantity"]), Decimal(change["quantity"])
        ratio, name = new / old, InstrumentId(change["before"])
        trades = [
            replace(
                trade,
                instrument_id=InstrumentId(change["after"]),
                quantity=trade.quantity * ratio,
                price=trade.price / ratio,
            )
            if trade.instrument_id == name and trade.day < date.fromisoformat(change["session"])
            else trade
            for trade in trades
        ]
    return trades


def live_trades() -> list[Trade] | None:
    """Fills recorded for the live account, or None if they cannot be read."""
    with optional_connection() as conn:
        if conn is None:
            return None
        with conn.cursor() as cur:
            cur.execute(
                "SELECT o.instrument_id, o.side::text, f.quantity, f.price, f.event_time "
                "FROM fills f JOIN orders o USING (order_id) WHERE o.mode = 'LIVE'"
            )
            return [
                Trade(InstrumentId(str(i)), Side(side), quantity, price, at.astimezone(IST).date())
                for i, side, quantity, price, at in cur.fetchall()
            ]


def turning_long_term(lots: list[Lot], today: date) -> list[tuple[Lot, int]]:
    """Lots that become long-term soon, with the days left. Soonest first."""
    left = [(lot, (lot.long_term_from - today).days) for lot in lots]
    return sorted([(lot, days) for lot, days in left if 0 < days <= NEAR_DAYS], key=lambda x: x[1])


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Realised gains by financial year")
    parser.add_argument("--live", action="store_true", help="Use recorded live fills")
    parser.add_argument("--state-dir", type=Path, default=Path("paper"))
    args = parser.parse_args(argv)

    trades = live_trades() if args.live else paper_trades(args.state_dir)
    if trades is None:
        return 1
    if not trades:
        print("no fills recorded")
        return 0

    sales, lots = match_lots(trades)
    rates = TaxRates()
    print(f"  {'year':<9}{'short-term':>14}{'long-term':>14}{'est. tax':>12}")
    for year in summarise_years(sales):
        print(
            f"  {year.label:<9}{year.short_term:>14,.2f}{year.long_term:>14,.2f}"
            f"{year.tax(rates):>12,.2f}"
        )
        if year.unmatched:
            print(f"    {year.unmatched} sale(s) left out: no purchase on record")
    print(f"\n  {len(lots)} lot(s) still held")
    for lot, days in turning_long_term(lots, utc_now().astimezone(IST).date()):
        print(f"    {lot.instrument_id} x{lot.quantity} turns long-term in {days} day(s)")
    print("\n  An estimate: before charges, cess, surcharge and anything held elsewhere.")
    if args.live:
        print("  Bonus issues and splits are not applied.")
    print("  Not a basis for a tax return.")
    return 0


if __name__ == "__main__":
    sys.exit(run())
