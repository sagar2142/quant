"""The paper books side by side -- MASTER_PLAN §35.

    python -m apps.cli.paper_compare

One number for each over the sessions they all traded, so a book that started
later is not credited with a rise it was not there for. A few weeks of this
settles nothing: it is a record being kept, not a result.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from trading.paper.state import PaperStateStore, StateCorruptError

__all__ = ["BookLine", "compare", "find_books"]

#: Fewer shared sessions than this and a difference is one good day.
MIN_SHARED = 60


@dataclass(frozen=True)
class BookLine:
    name: str
    growth: Decimal
    worst_fall: Decimal
    fees: Decimal


def find_books(root: Path) -> list[PaperStateStore]:
    """The main account and every one kept in a folder beneath it."""
    folders = [root, *sorted(p for p in root.glob("*") if p.is_dir())]
    return [store for store in map(PaperStateStore, folders) if store.log_path.is_file()]


def _curve(store: PaperStateStore) -> dict[date, tuple[Decimal, Decimal]]:
    return {
        date.fromisoformat(str(row["session"])[:10]): (
            Decimal(str(row["equity"])),
            Decimal(str(row["fees_paid"])),
        )
        for row in store.equity_history()
    }


def _name(store: PaperStateStore) -> str:
    try:
        return store.restore().strategy_id
    except (StateCorruptError, OSError):
        return store.root.name


def compare(stores: list[PaperStateStore]) -> tuple[list[date], list[BookLine]]:
    """Each book over the sessions every one of them traded."""
    curves = [(_name(store), _curve(store)) for store in stores]
    if not curves:
        return [], []
    shared = sorted(set.intersection(*(set(curve) for _, curve in curves)))
    if not shared:
        return [], []
    lines = []
    for name, curve in curves:
        equity = [curve[day][0] for day in shared]
        peak, worst = equity[0], Decimal(0)
        for value in equity:
            peak = max(peak, value)
            worst = min(worst, value / peak - 1)
        fees = curve[shared[-1]][1] - curve[shared[0]][1]
        lines.append(BookLine(name, equity[-1] / equity[0] - 1, worst, fees))
    return shared, lines


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the paper books")
    parser.add_argument("--state-dir", type=Path, default=Path("paper"))
    args = parser.parse_args(argv)

    shared, lines = compare(find_books(args.state_dir))
    if not lines:
        print("no two books have traded the same session yet")
        return 1
    print(f"{len(shared)} shared session(s), {shared[0]} to {shared[-1]}\n")
    print(f"  {'book':<24}{'growth':>9}{'worst fall':>12}{'fees':>12}")
    for line in lines:
        print(f"  {line.name:<24}{line.growth:>+9.2%}{line.worst_fall:>12.2%}{line.fees:>12,.0f}")
    if len(shared) < MIN_SHARED:
        print(f"\n  Too few to conclude from; {MIN_SHARED} would be a start.")
    return 0


if __name__ == "__main__":
    sys.exit(run())
