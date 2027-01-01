"""Test a crash brake for the evening algorithm -- MASTER_PLAN §5.4, §12.7.

    python -m apps.cli.brake                                # the full numbers
    python -m apps.cli.resolve --only "Not buying a share"  # the verdict

The first command only prints. The verdict is worked out from the criteria the
question was registered with, and is recorded by adding `--commit` to the
second. Both stop before the locked final year.

**Each half is measured where it can be.** Nine shares are too few to learn
what follows a fall: in six years the brake would have been on for one of them
on a hundred evenings. That is counted on the 200 most traded shares. The
account is the one that runs in the evening, with 30, because only there is a
holding large enough to be topped up after a fall.

Dividends are left out of both accounts alike.

**What it found, on 1 January 2027: not proven.** Shares that had just fallen
earned 0.32% less the next day than the others held, with a t of -2.28 where
-3 was asked for, and less clearly since 2024 than before. In the evening
account it stopped 141 purchases and moved the yearly return from 4.6% to 4.8%,
which is too little to tell from luck. So the brake is not switched on, and the
question stays open. Another fall or another length is another question: trying
them on these years until one clears would prove nothing.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal

import numpy as np
import numpy.typing as npt
import polars as pl

from apps.cli.backtest import ENTRY, load_panel
from apps.cli.panels import Panel, build_panel
from apps.cli.ranking import JUDGED_LIST, PAPER_LIST, RULE
from apps.cli.resolve_studies import CADENCE_WINDOWS, MIN_T_STAT, Verdict
from apps.cli.runs import build_market
from core.config import settings
from core.instruments import InstrumentId
from data.corpactions.continuity import follow_companies
from data.store.bars import NoDataError
from data.store.panel import PanelStore
from data.universe.moving import members_by_session
from engine.backtest import BacktestConfig, BacktestEngine
from engine.experiments.registry import HypothesisStatus
from quant.math.metrics.performance import cagr, max_drawdown, returns_from_equity, sharpe_ratio
from quant.research.brake import AfterFalls, BrakeRule, after_falls, braked
from quant.research.ranking import mark_held, score_ranking
from quant.strategies.baselines import CrossSectionalMomentum

__all__ = ["BRAKE", "Account", "Measured", "evening_rule", "judge_brake", "measure"]

#: What the question was registered about. Written out, like the ranking's own
#: settings, so that a later change cannot alter what a verdict was about.
BRAKE = BrakeRule(fall=0.10, sessions=5)
GROSS = Decimal("0.9")
LARGEST_HOLDING = Decimal("0.10")
CASH = Decimal(1_000_000)


@dataclass(frozen=True)
class Account:
    """One run of the evening account."""

    returns: npt.NDArray[np.float64]
    fees: Decimal
    #: Purchases the brake stopped.
    held_back: int

    @property
    def sharpe(self) -> float:
        return sharpe_ratio(self.returns)

    def format(self) -> str:
        return (
            f"{cagr(self.returns):+7.1%} a year   Sharpe {self.sharpe:+.3f}   "
            f"worst fall {max_drawdown(self.returns):.1%}   fees {self.fees:,.0f}"
        )


@dataclass(frozen=True)
class Measured:
    after: AfterFalls
    #: The same over part of the period. Printed, and no part of the verdict.
    parts: dict[str, AfterFalls | None]
    plain: Account
    with_brake: Account

    @property
    def sharpe_gain(self) -> float:
        return self.with_brake.sharpe - self.plain.sharpe


def evening_rule() -> CrossSectionalMomentum:
    """The evening algorithm, as it stood when the question was asked."""
    return CrossSectionalMomentum(
        lookback_bars=RULE.lookback,
        skip_bars=RULE.skip,
        top_fraction=Decimal(str(RULE.top_fraction)),
        gross=GROSS,
        max_position=LARGEST_HOLDING,
    )


def run_account(
    panel: Panel, no_buys: dict[datetime, frozenset[InstrumentId]] | None = None
) -> Account:
    engine = BacktestEngine(
        strategy=evening_rule(),
        market=build_market(panel),
        config=BacktestConfig(initial_cash=CASH),
    )
    result = engine.run(panel.history, universe=panel.universe, shown=panel.shown, no_buys=no_buys)
    return Account(
        returns=returns_from_equity(result.equity_curve["equity"].to_list()),
        fees=result.final_portfolio.fees_paid,
        held_back=result.orders_held_back,
    )


def _by_session(on: pl.DataFrame) -> dict[datetime, frozenset[InstrumentId]]:
    names: dict[datetime, set[InstrumentId]] = defaultdict(set)
    for moment, name in on.select("event_time", "instrument_id").iter_rows():
        names[moment].add(InstrumentId(name))
    return {moment: frozenset(found) for moment, found in names.items()}


def measure(history: pl.DataFrame) -> Measured | None:
    """Both halves of the question. None if there is too little history."""
    on = braked(follow_companies(history).adjusted, BRAKE)

    # The ranking looks a share up by the identifier it had at the time.
    as_listed = on.select("event_time", pl.col("listed_as").alias("instrument_id"))
    members = members_by_session(history, replace(ENTRY, top_n=JUDGED_LIST))
    held = mark_held(score_ranking(history, members, RULE, (1,)), RULE).filter("held")
    after = after_falls(held, as_listed, BRAKE)
    panel = build_panel(history, PAPER_LIST)
    if after is None or panel is None:
        return None

    day = pl.col("event_time").dt.date()
    parts = {
        f"{start:%Y} to {end:%B %Y}": after_falls(
            held.filter(day.is_between(start, end)), as_listed, BRAKE
        )
        for start, end in CADENCE_WINDOWS.values()
    }
    return Measured(after, parts, run_account(panel), run_account(panel, _by_session(on)))


def judge_brake(found: Measured) -> Verdict:
    """Apply the registered criteria. Either kill criterion closes the question."""
    after, gain = found.after, found.sharpe_gain
    reason = (
        f"chosen shares within {BRAKE.sessions} sessions of a fall: next day "
        f"{after.excess:+.3%} against the others, t {after.t_stat:+.2f}, {after.sessions} sessions; "
        f"evening account sharpe {found.with_brake.sharpe:+.3f} with the brake, "
        f"{found.plain.sharpe:+.3f} without, {found.with_brake.held_back} purchases stopped"
    )
    if after.excess >= 0 or gain <= 0:
        return Verdict(HypothesisStatus.REJECTED, reason)
    if after.t_stat <= -MIN_T_STAT:
        return Verdict(HypothesisStatus.OPEN, f"{reason} — clears its criteria, earns an account")
    return Verdict(HypothesisStatus.OPEN, f"{reason} — neither killed nor cleared")


def run_brake_study(history: pl.DataFrame) -> Verdict:
    """The verdict on the brake, from history up to validation's end."""
    found = measure(history)
    if found is None:
        return Verdict(HypothesisStatus.OPEN, "not enough history to measure")
    return judge_brake(found)


def _line(label: str, after: AfterFalls | None) -> str:
    if after is None:
        return f"  {label:<24} too few to compare"
    return (
        f"  {label:<24} {after.excess:+.3%} a day   t {after.t_stat:+.2f}   "
        f"{after.sessions} sessions, {after.share_days:,} share-days"
    )


def show(found: Measured) -> None:
    print(f"\nAFTER A FALL OF {BRAKE.fall:.0%}, against the other shares held ({JUDGED_LIST} list)")
    print(_line("JUDGED", found.after))
    for label, part in found.parts.items():
        print(_line(label, part))
    print(f"\nTHE EVENING ACCOUNT ({PAPER_LIST} list), after costs")
    print(f"  as it is        {found.plain.format()}")
    print(f"  with the brake  {found.with_brake.format()}")
    print(f"  {found.with_brake.held_back} purchases stopped, Sharpe {found.sharpe_gain:+.3f}")


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test a crash brake for the evening algorithm")
    parser.add_argument("--lake", default=None)
    args = parser.parse_args(argv)
    end = CADENCE_WINDOWS["val"][1]
    try:
        history = load_panel(PanelStore(args.lake if args.lake is not None else settings.lake))
    except NoDataError as exc:
        print(f"{exc}\nRun: python -m apps.cli.ingest_nse --start 2019-01-01")
        return 1

    print(f"up to {end:%d %B %Y}; the locked final year is left out")
    found = measure(history.filter(pl.col("event_time").dt.date() <= end))
    if found is None:
        print("not enough history to measure")
        return 1
    show(found)
    print(
        "\nNothing recorded. For the verdict: python -m apps.cli.resolve --only 'Not buying a share'"
    )
    return 0


if __name__ == "__main__":
    sys.exit(run())
