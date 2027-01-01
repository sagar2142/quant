"""Paper against backtest, on the sessions both actually traded — §M9, §35.

**The one comparison where reality gets a vote.** Every other number this
system produces is computed from the panel twice: a backtest and its statistics
read the same history, so an error in the history is invisible to both. Paper
trading is the first measurement taken forward, against sessions nobody chose,
through the code path that will place real orders. The gap between the two is
the only evidence that the model describes the world rather than itself.

**The strategy is rebuilt from the log, never from today's defaults.** Each
cycle writes its full spec beside its equity, and this reads that spec back. A
drift number computed against whatever the flags happen to be this morning is
not a small error — it is a comparison between two different strategies,
reported as a property of one.

**A spec that changed mid-run splits the log, and the newest half is measured.**
The curve either side of a parameter change is two experiments, and splicing
them produces a tracking error that describes the change rather than the model.
Refusing the whole log for it was worse: the cycles on disk predate `gross` and
`max_position` being recorded, so the first cycle written afterwards would have
put a second spec in the log and switched this metric off permanently. The
trailing run is compared and the earlier cycles are reported as excluded.

**The comparison opens where the paper book opened.** The model runs over the
whole panel, because it needs the lookback, but only sessions the paper book
also traded are compared — and the model's cash is set to the paper book's
equity at that first shared session, so the two are the same size when the
window opens. A model carrying a different book into the comparison produces a
gap that is arithmetic rather than execution.

What the gap means: the two run the same strategy over the same sessions, so
they should differ only in what the backtest models rather than observes —
fees, slippage, the assumed fill against the real one, and the order a risk
limit blocked. A small negative gap is the cost of being real. A positive one
is worse than a large negative one: it means the model was pessimistic in a way
nobody designed, which usually means the two are not running the same strategy.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import polars as pl

from apps.cli.backtest import load_actions, load_panel
from apps.cli.panels import build_panel, with_dividends
from core.config import settings
from data.store.bars import NoDataError
from data.store.panel import PanelStore
from engine.backtest import BacktestConfig, BacktestEngine
from engine.backtest.context import MarketModel
from engine.backtest.fills import NextOpenFill
from engine.costs.india import NseEquityCostModel
from quant.math.metrics.drift import DriftReport, compare_curves
from quant.strategies.baselines import CrossSectionalMomentum
from trading.paper.state import PaperStateStore

__all__ = ["DEFAULT_TOP", "SpecMismatchError", "format_report", "measure_drift", "run"]

#: Universe size the paper cycle runs with, and so the one the model must use.
#: A model ranking a different number of names holds different weights.
DEFAULT_TOP = 30

#: Sessions the model is given before the comparison opens: sixty for the list,
#: the longest look back in use, and room to buy its first holding.
SESSIONS_BEFORE = 140

#: Fields a rebuild needs before it is the same strategy.
#:
#: `gross` and `max_position` are on the list because they size the book, and a
#: rebuild that falls back to their defaults holds different weights on every
#: session. Rows written before those were logged ran under the old uncapped
#: weighting — which was rejecting nearly every order — so they are refused
#: with a reason rather than compared against a model that never had the
#: problem.
REQUIRED_SPEC = ("lookback_bars", "skip_bars", "top_fraction", "gross", "max_position")


class SpecMismatchError(RuntimeError):
    """The cycles were not all run under one rebuildable strategy."""


def paper_curve(store: PaperStateStore) -> dict[date, float]:
    """Session to closing equity, from the cycle log.

    float64 because this is about to become a statistic (§14.1.2). The money on
    disk stays a decimal string, which is what it is read from.

    A malformed row is skipped rather than guessed at: one missing session costs
    one point of overlap, where an invented one corrupts the comparison.
    """
    curve: dict[date, float] = {}
    for row in store.equity_history():
        session = str(row.get("session") or "")
        if not session:
            continue
        try:
            curve[date.fromisoformat(session)] = float(str(row["equity"]))
        except (KeyError, ValueError):
            continue
    return curve


def _spec_key(row: dict[str, object]) -> str:
    """The strategy and every parameter it was run with, as one comparable key."""
    parameters = row.get("parameters")
    fields = dict(parameters) if isinstance(parameters, dict) else {}
    return json.dumps({"strategy": row["strategy"], **fields}, sort_keys=True, default=str)


def current_experiment(store: PaperStateStore) -> tuple[dict[str, object], set[date], int]:
    """The newest run of cycles sharing one spec, and how many came before it.

    **A parameter change splits one log into two experiments**, and a tracking
    error measured across the join describes the change rather than the model.
    That much was always right. Refusing the whole log because of it was not:
    the cycles on disk predate `gross` and `max_position` being recorded, so
    the first cycle written after that fix would have put a second spec in the
    log and made drift unmeasurable *permanently* -- the metric M9 turns on,
    switched off by the commit that made it correct.

    So the trailing run is measured and the earlier ones are dropped with a
    count, which is the honest reading: this is the experiment currently
    running, and that many sessions belong to a different one.

    Returns:
        The spec, the sessions it covers, and the number of earlier cycles
        excluded because they were run under something else.

    Raises:
        SpecMismatchError: when no cycle carries a spec at all.
    """
    rows = [row for row in store.equity_history() if row.get("strategy")]
    if not rows:
        raise SpecMismatchError(
            "the cycle log carries no strategy spec, so there is nothing to "
            "rebuild — the parameters would have to be guessed, and a drift "
            "number against guessed parameters describes a different strategy"
        )

    # Backwards from the newest cycle, stopping at the first row run under
    # anything else. That row and everything before it is the previous
    # experiment, whatever its own history looks like.
    newest = _spec_key(rows[-1])
    sessions: set[date] = set()
    matched = 0
    for row in reversed(rows):
        if _spec_key(row) != newest:
            break
        matched += 1
        try:
            sessions.add(date.fromisoformat(str(row.get("session") or "")))
        except ValueError:
            continue
    return dict(json.loads(newest)), sessions, len(rows) - matched


def strategy_from(spec: dict[str, object]) -> CrossSectionalMomentum:
    """Rebuild the strategy the paper cycles ran.

    Every field comes from the log. Nothing falls back to a default, because a
    default that silently differs from what was traded is exactly the failure
    this module exists to detect — and it would be invisible in the result.
    """
    name = str(spec.get("strategy") or "")
    if name != "xs_momentum":
        raise SpecMismatchError(
            f"no rebuild is defined for strategy {name!r}; add one here rather "
            "than comparing against an approximation of it"
        )
    missing = [field for field in REQUIRED_SPEC if field not in spec]
    if missing:
        raise SpecMismatchError(
            f"the recorded spec is missing {missing}; cycles written before "
            "those were logged cannot be rebuilt exactly"
        )
    return CrossSectionalMomentum(
        lookback_bars=int(str(spec["lookback_bars"])),
        skip_bars=int(str(spec["skip_bars"])),
        top_fraction=Decimal(str(spec["top_fraction"])),
        gross=Decimal(str(spec["gross"])),
        long_only=bool(spec.get("long_only", True)),
        max_position=Decimal(str(spec["max_position"])),
    )


def backtest_curve(
    history: pl.DataFrame, spec: dict[str, object], initial_cash: Decimal, top: int
) -> dict[date, float]:
    """The same strategy over the same sessions, as the model said it would go.

    It chooses from the list that stood each evening, as the paper book did.
    Handing it today's list throughout made part of the gap the difference
    between two lists.
    """
    strategy = strategy_from(spec)
    panel = build_panel(history, top)
    if panel is None:
        return {}
    panel = with_dividends(panel, load_actions(panel.instruments, panel.symbols))
    costs = NseEquityCostModel()

    engine = BacktestEngine(
        strategy=strategy,
        market=MarketModel(
            cost_model=costs,
            fill_model=NextOpenFill(costs),
            instruments=panel.instruments,
            actions=panel.actions,
        ),
        config=BacktestConfig(initial_cash=initial_cash),
    )
    curve = engine.run(panel.history, universe=panel.universe, shown=panel.shown).equity_curve
    if curve.is_empty():
        return {}
    return {
        stamp.date(): float(equity)
        for stamp, equity in zip(
            curve["event_time"].to_list(), curve["equity"].to_list(), strict=True
        )
    }


def _from_before(history: pl.DataFrame, first: date) -> pl.DataFrame:
    """Sessions from far enough back for the model to be invested by `first`.

    Not the whole panel. The model is given the paper book's cash as of
    `first`, and years of trading before then would leave it a different size
    by the time the two are compared.
    """
    days = history["event_time"].dt.date()
    earlier = days.filter(days < first).unique().sort().tail(SESSIONS_BEFORE)
    return history if earlier.is_empty() else history.filter(days >= earlier[0])


def measure_drift(
    store: PaperStateStore,
    lake: Path | None = None,
    top: int = DEFAULT_TOP,
) -> DriftReport:
    """Compare the paper book against a backtest of the same strategy.

    Returns:
        A report, which may carry no numbers. Check `measurable` before reading
        them: an unmeasured drift and a drift of zero are opposite findings, and
        `reason` says which one this is.
    """
    paper = paper_curve(store)
    if not paper:
        return DriftReport(sessions=0, reason="no paper cycles have been recorded")

    try:
        spec, covered, excluded = current_experiment(store)
    except SpecMismatchError as exc:
        return DriftReport(sessions=len(paper), reason=str(exc))

    # Only the sessions run under the spec being rebuilt. Cycles from before
    # the last parameter change are a different experiment, and a curve
    # spanning the join measures the change.
    paper = {session: equity for session, equity in paper.items() if session in covered}
    if not paper:
        return DriftReport(
            sessions=0,
            reason=f"no cycle carries a session date under the current spec ({excluded} earlier)",
        )

    panel = PanelStore(lake if lake is not None else settings.lake, venue="NSE")
    try:
        history = load_panel(panel)
    except NoDataError as exc:
        return DriftReport(sessions=len(paper), reason=str(exc))
    if history.is_empty():
        return DriftReport(sessions=len(paper), reason="the panel is empty")

    # The model opens the comparison window the same size as the paper book.
    # Its own earlier sessions are the lookback it needs and describe a book the
    # paper one never held, so they are dropped below rather than compared.
    opening = Decimal(str(paper[min(paper)]))

    try:
        model = backtest_curve(_from_before(history, min(paper)), spec, opening, top)
    except SpecMismatchError as exc:
        return DriftReport(sessions=len(paper), reason=str(exc))
    if not model:
        return DriftReport(
            sessions=len(paper),
            reason="the backtest produced no curve — not enough history for the lookback",
        )

    first = min(paper)
    report = compare_curves(paper, {d: v for d, v in model.items() if d >= first})
    if excluded and not report.measurable:
        # Say which experiment is short, not just that something is. "6 of 10"
        # reads very differently when six earlier cycles were set aside.
        return replace(
            report,
            reason=(
                f"{report.reason}; {excluded} earlier cycle(s) ran under a "
                "different spec and are not part of this experiment"
            ),
        )
    return report


def format_report(report: DriftReport) -> str:
    """The report, as the CLI prints it."""
    if not report.measurable:
        return f"  not measurable — {report.reason}"

    lines = [
        f"  sessions compared : {report.sessions}",
        f"  paper return      : {report.paper_return:+.2%}",
        f"  backtest return   : {report.backtest_return:+.2%}",
        f"  gap               : {report.gap:+.2%}",
        f"  tracking error    : {report.tracking_error:.2%} annualised",
        f"  mean drift        : {report.mean_drift:+.2%} annualised",
    ]
    if report.worst_session is not None:
        lines.append(f"  worst session     : {report.worst_session}  {report.worst_gap:+.2%}")
    if report.missed:
        lines.append(f"  evenings missed   : {report.missed}, and the backtest traded them all")
        lines.append("")
        lines.append("  The two chose at different times, so this gap says more about the")
        lines.append("  evenings the machine was off than about the backtest.")
    elif report.gap > 0:
        lines.append("")
        lines.append("  The paper book beat the model, which is worse than trailing it.")
        lines.append("  The backtest was pessimistic in a way nobody designed, and that")
        lines.append("  usually means the two are not running the same strategy.")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper against backtest — the drift that decides M9 (MASTER_PLAN 35)"
    )
    parser.add_argument("--state-dir", type=Path, default=Path("paper"))
    parser.add_argument("--lake", default=None)
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help="Universe size")
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = PaperStateStore(args.state_dir)
    report = measure_drift(store, Path(args.lake) if args.lake else None, args.top)

    print("")
    print("PAPER vs BACKTEST")
    print("")
    print(format_report(report))
    print("")
    # Not measurable is not a failure. It is the honest state of a run that has
    # not produced enough sessions yet, and a non-zero exit would make the
    # scheduler treat waiting as breakage.
    return 0


if __name__ == "__main__":
    sys.exit(run())
