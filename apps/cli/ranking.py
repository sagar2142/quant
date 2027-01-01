"""Test the evening algorithm's own ranking -- MASTER_PLAN §5.4, §5.5.

    python -m apps.cli.ranking                              # the full numbers
    python -m apps.cli.resolve --only "Past return over"    # the verdict

The first command only prints. The verdict is worked out from the criteria the
question was registered with, and is recorded by adding `--commit` to the
second. Both stop before the locked final year.

**Two lists are shown and one is judged.** The question is about the 200 most
traded shares, where there are enough of them for the ranking to mean something.
The paper account chooses from 30. That list is printed beside it because it is
what is being traded, and has no say in the verdict.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace

import polars as pl

from apps.cli.backtest import ENTRY, load_panel
from apps.cli.factor import ROUND_TRIP_COST
from apps.cli.resolve_studies import CADENCE_WINDOWS, MIN_T_STAT, Verdict, threshold
from core.config import settings
from data.store.bars import NoDataError
from data.store.panel import PanelStore
from data.universe.moving import members_by_session
from engine.experiments.registry import HypothesisStatus
from quant.research.factors import FORWARD_HORIZONS
from quant.research.ic import FactorReport, ICSummary, analyse_factor
from quant.research.ranking import HeldBook, RankingRule, held_book, score_ranking

__all__ = [
    "JUDGED_LIST",
    "PAPER_LIST",
    "RULE",
    "Measured",
    "judge_ranking",
    "measure",
    "run_ranking_study",
]

#: What the question was registered about. Written out and not read from the
#: evening run's settings: changing those must not change what a verdict that
#: is already recorded was about.
RULE = RankingRule(lookback=60, skip=5, top_fraction=0.3)
JUDGED_LIST = 200
PAPER_LIST = 30

HORIZON = 21


@dataclass(frozen=True)
class Measured:
    """One list, ranked and followed."""

    report: FactorReport
    held: HeldBook

    @property
    def ranking(self) -> ICSummary:
        found = self.report.primary
        assert found is not None, "the judged horizon is always among those scored"
        return found

    @property
    def net_spread(self) -> float:
        """Top fifth less bottom fifth over a month, after its own turnover."""
        traded = min(1.0, self.report.turnover * HORIZON)
        return self.report.spread - traded * ROUND_TRIP_COST


def measure(history: pl.DataFrame, names: int) -> Measured | None:
    """Rank the most-traded `names` shares every session. None if too short."""
    members = members_by_session(history, replace(ENTRY, top_n=names))
    scored = score_ranking(history, members, RULE, FORWARD_HORIZONS)
    held = held_book(scored, RULE, ROUND_TRIP_COST)
    if held is None:
        return None
    label = f"past return {RULE.lookback}/{RULE.skip}, {names} most traded each session"
    return Measured(analyse_factor(scored, label, FORWARD_HORIZONS, HORIZON), held)


def judge_ranking(found: Measured, success: dict[str, object], kill: dict[str, object]) -> Verdict:
    """Apply the registered criteria. Any one kill criterion closes the question."""
    ranking, key = found.ranking, f"ic_{HORIZON}d"
    reason = (
        f"200 most traded, chosen every session: IC({HORIZON}d) {ranking.mean:+.4f} "
        f"t {ranking.t_stat:+.2f} net {found.net_spread:+.3%}, held less list "
        f"{found.held.net_excess:+.1%} a year after costs, t {found.held.t_stat:+.2f}"
    )
    if (
        ranking.mean < threshold(kill, key, 0.005)
        or found.net_spread <= 0
        or found.held.net_excess <= 0
    ):
        return Verdict(HypothesisStatus.REJECTED, reason)
    if ranking.mean >= threshold(success, key, 0.02) and ranking.t_stat >= MIN_T_STAT:
        return Verdict(HypothesisStatus.OPEN, f"{reason} — clears stage 3, needs the gauntlet")
    return Verdict(HypothesisStatus.OPEN, f"{reason} — neither killed nor cleared")


def run_ranking_study(
    history: pl.DataFrame, success: dict[str, object], kill: dict[str, object]
) -> Verdict:
    """The verdict on the algorithm's ranking, from history up to validation's end."""
    found = measure(history, JUDGED_LIST)
    if found is None:
        return Verdict(HypothesisStatus.OPEN, "not enough history to rank on")
    return judge_ranking(found, success, kill)


def show(found: Measured) -> None:
    held = found.held
    print(f"\n{found.report.format()}")
    print(f"  after costs {found.net_spread:+.3%} over {HORIZON} sessions\n")
    print(f"  HOLDING THE TOP {RULE.top_fraction:.0%}, against the average of the list")
    print(f"  before costs {held.gross_excess:+.1%} a year")
    print(f"  after costs  {held.net_excess:+.1%} a year   t {held.t_stat:+.2f}")
    print(
        f"  {held.names:.0f} shares held, {held.replaced:.1%} swapped each session, "
        f"{held.sessions:,} sessions, {held.vanished} left with no later price"
    )


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test the evening algorithm's ranking")
    parser.add_argument("--lake", default=None)
    args = parser.parse_args(argv)
    end = CADENCE_WINDOWS["val"][1]
    try:
        history = load_panel(PanelStore(args.lake if args.lake is not None else settings.lake))
    except NoDataError as exc:
        print(f"{exc}\nRun: python -m apps.cli.ingest_nse --start 2019-01-01")
        return 1
    history = history.filter(pl.col("event_time").dt.date() <= end)

    print(f"up to {end:%d %B %Y}; the locked final year is left out")
    for names, role in ((JUDGED_LIST, "JUDGED"), (PAPER_LIST, "WHAT THE PAPER ACCOUNT USES")):
        found = measure(history, names)
        print(f"\n{role}")
        if found is None:
            print("  not enough history to rank on")
        else:
            show(found)
    print(
        "\nNothing recorded. For the verdict: python -m apps.cli.resolve --only 'Past return over'"
    )
    return 0


if __name__ == "__main__":
    sys.exit(run())
