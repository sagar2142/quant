"""The final test of earnings surprise -- MASTER_PLAN §5.3, §5.4, §12.7.

    python -m apps.cli.final_verdict

It can be run once. It measures the idea again on the repaired filings, then the
account on everything up to June 2025, and only if both pass does it open the
locked final year. Each verdict is recorded, and a rejection is final.

**The order is the protection.** The one access the locked year allows is
written down before anything is worked out from it, so a run that fails half way
has still used it. And it will not start on code that is not committed: the verdict
names a commit, and that commit has to be what ran.

Checks 3 and 4 of the old test are worked out and printed without counting. Why
is in `questions_sixth`, where the rules were registered.

**It was run on 2 January 2027, at commit 40aa670, and passed.**

- The idea on the repaired filings: 21-day IC +0.0460, t 4.75.
- The account to June 2025: 7.9% a year more than its list after costs, and ahead
  of 98 of 100 accounts dealt the same scores at random. Checks 3 and 4, which
  did not count, both failed.
- The locked year: IC +0.0309 at a t of 3.30, and the account 0.6% ahead.

The two halves of that last line say different things. The score went on telling
better shares from worse. The account made next to nothing of it: 0.6%, with a
Sharpe of 0.09, cannot be told from luck. So what is confirmed is the idea, and
whether an account this size can earn from it is for the paper account to show.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import numpy as np
import numpy.typing as npt
import polars as pl

from apps.cli.backtest import load_panel
from apps.cli.fair_account import (
    CHOICES,
    EVERY,
    TOP,
    Stretch,
    first_evening,
    run_top_scores,
    scores_by_share,
    stretch,
)
from apps.cli.panels import Panel, build_panel
from apps.cli.pool import JobSpec, Workload, run_jobs
from apps.cli.question import TEST, VAL
from apps.cli.questions_second import SECOND_ROUND
from apps.cli.questions_sixth import SIXTH_ROUND
from apps.cli.resolve import judge, unlocked
from apps.cli.runs import COMPARE_FRACTION, NSE_SESSIONS, SEED, SWEEP_TOP_FRACTION, corrupt_future
from core.config import settings
from data.store.panel import PanelStore
from engine.experiments.contracts import Connection
from engine.experiments.recording import RunInputs, record_run
from engine.experiments.registry import DataPeriod, Hypothesis, HypothesisStatus, Rejection
from engine.experiments.repository import ExperimentRepository
from engine.validation.checks import (
    check_cost_sensitivity,
    check_deflated_sharpe,
    check_look_ahead,
    check_monte_carlo_drawdown,
    check_parameter_plateau,
    check_pbo,
    check_placebo,
    check_regimes,
    check_universe_dropout,
    check_walk_forward,
)
from engine.validation.generators import SamplingSpec, dropout_subsets, regime_slices
from engine.validation.report import GauntletInputs, GauntletReport, GauntletResult
from ops.db import optional_connection
from quant.math.metrics.performance import sharpe_ratio
from quant.research.factors import Factor, FactorSpec, build_factor
from quant.research.ic import analyse_factor

__all__ = ["judge_locked_year", "judge_stage_one", "run", "strength_in"]

FACTOR = Factor.EARNINGS_SURPRISE
(QUESTION,) = SIXTH_ROUND
#: The question the idea's first score belongs to.
(EARLIER,) = (q for q in SECOND_ROUND if q.statement.startswith("Prices keep drifting"))

#: What the locked year is opened under. One name, one access, for good.
STRATEGY = "earnings_surprise"

#: The locked year's marks, as agreed.
STRENGTH_T = 1.5
GAIN = 0.0

#: The earlier question's own, and the size of share it was asked about.
HORIZON = 21
MIN_ADV = 1e7

DROPOUTS = 30
DEALS = 100

FloatArray = npt.NDArray[np.float64]


def _job(panel: Panel, kind: str, *, top: Decimal = TOP, seed: int = 0) -> JobSpec:
    return JobSpec(
        kind=kind,
        lookback=1,
        skip=0,
        universe=panel.universe,
        seed=seed,
        factor_top_fraction=str(top),
    )


def _sharpe(gain: FloatArray) -> float:
    return sharpe_ratio(gain, periods_per_year=NSE_SESSIONS)


def _on_a_changed_future(history: pl.DataFrame, ran: Stretch, factor: Factor) -> FloatArray:
    """The same account where later prices are different, worked out from scratch."""
    changed = build_panel(corrupt_future(history), CHOICES)
    assert changed is not None, "the same shares trade"
    other = stretch(changed, ran.sessions[1])
    returns = run_top_scores(other.panel, scores_by_share(changed, factor))
    return other.gain(returns, other.average())


@dataclass(frozen=True)
class StageOne:
    report: GauntletReport
    #: Worked out and printed, and no part of the verdict.
    unjudged: tuple[GauntletResult, ...]
    gain: FloatArray
    panel: Panel


def judge_stage_one(
    history: pl.DataFrame, factor: Factor = FACTOR, *, deals: int = DEALS, workers: int = 0
) -> StageOne:
    """The account against the average of its list, on everything before the lock."""
    whole = build_panel(history, CHOICES)
    assert whole is not None, "the panel holds years of prices"
    scores = scores_by_share(whole, factor)
    ran = stretch(whole, first_evening(whole, scores))
    panel, average = ran.panel, ran.average()
    members = panel.shown.members
    assert members is not None, "the list moves"

    subsets = dropout_subsets(panel.universe, SamplingSpec(SEED, DROPOUTS, NSE_SESSIONS))
    parts = [panel.only(names) for names in subsets]
    sweep = [_job(panel, "scores", top=top) for top in SWEEP_TOP_FRACTION]
    jobs = [
        *sweep,
        *(_job(part, "scores") for part in parts),
        *(_job(panel, "dealt_scores", seed=SEED + deal) for deal in range(deals)),
    ]
    done = run_jobs(jobs, Workload(panel=panel, scores=scores), workers=workers)
    swept = [ran.gain(returns, average) for returns in done[: len(sweep)]]
    dropped = [
        _sharpe(ran.gain(returns, ran.average(members.only(names))))
        for names, returns in zip(subsets, done[len(sweep) :][:DROPOUTS], strict=True)
    ]
    at_random = [_sharpe(ran.gain(r, average)) for r in done[len(sweep) + DROPOUTS :]]

    gain = swept[SWEEP_TOP_FRACTION.index(TOP)]
    early = int(gain.size * COMPARE_FRACTION)
    changed = _on_a_changed_future(history, ran, factor)
    inputs = GauntletInputs(
        returns=gain,
        n_trials=len(swept),
        seed=SEED,
        shuffled_future_returns=np.concatenate([changed[:early], gain[early:]]),
        sweep_returns=np.column_stack(swept),
        in_sample_returns=gain[: gain.size // 2],
        out_of_sample_returns=gain[gain.size // 2 :],
        parameter_neighbourhood=np.array([_sharpe(one) for one in swept]),
        tripled_cost_returns=ran.gain(run_top_scores(panel, scores, cost=Decimal(3)), average),
        universe_dropout_sharpes=np.array(dropped),
        regime_returns=dict(regime_slices(gain, average)) or None,
        placebo_sharpes=np.array(at_random),
        trade_returns=gain[gain != 0],
        periods_per_year=NSE_SESSIONS,
    )
    judged = (
        check_look_ahead,
        check_placebo,
        check_cost_sensitivity,
        check_walk_forward,
        check_parameter_plateau,
        check_regimes,
        check_universe_dropout,
        check_monte_carlo_drawdown,
    )
    report = GauntletReport([_above_average(gain), *(check(inputs) for check in judged)])
    # A report passes over what it could not work out. Here that is no answer.
    unasked = [result.test for result in report.results if result.skipped]
    if unasked:
        raise ValueError(f"not worked out, so nothing is judged: {', '.join(unasked)}")
    return StageOne(
        report=report,
        unjudged=(check_deflated_sharpe(inputs), check_pbo(inputs)),
        gain=gain,
        panel=panel,
    )


def _above_average(gain: FloatArray, test: str = "gain_over_average") -> GauntletResult:
    yearly = float(gain.mean()) * NSE_SESSIONS
    return GauntletResult(
        test=test,
        passed=yearly > GAIN,
        statistic=yearly,
        threshold=GAIN,
        reason=f"{yearly:+.1%} a year after costs, Sharpe of the gain {_sharpe(gain):+.2f}",
    )


def strength_in(history: pl.DataFrame, window: tuple[date, date], factor: Factor) -> GauntletResult:
    """How well the score ranked the next 21 sessions, for scores in `window`."""
    day = pl.col("event_time").dt.date()
    # Everything up to the window's end goes in, as it did when the idea was first
    # measured: a share needs a year of prices behind it before it is scored.
    scored = build_factor(history.filter(day <= window[1]), FactorSpec(factor, min_adv=MIN_ADV))
    scored = scored.filter(day.is_between(*window))
    found = analyse_factor(scored, factor.value, (HORIZON,), HORIZON).horizons[0]
    return GauntletResult(
        test="12_strength",
        passed=found.t_stat >= STRENGTH_T,
        statistic=found.t_stat,
        threshold=STRENGTH_T,
        reason=f"t of a {HORIZON}-day IC of {found.mean:+.4f} over {found.sessions} sessions",
    )


def judge_locked_year(
    history: pl.DataFrame, window: tuple[date, date] = TEST, factor: Factor = FACTOR
) -> GauntletReport:
    """Both of the locked year's marks. Reads nothing after `window`."""
    day = pl.col("event_time").dt.date()
    history = history.filter(day <= window[1])
    whole = build_panel(history, CHOICES)
    assert whole is not None, "the panel holds years of prices"
    evening = whole.history.filter(day < window[0])["event_time"].max()
    ran = stretch(whole, evening)  # type: ignore[arg-type]
    returns = run_top_scores(ran.panel, scores_by_share(whole, factor))
    gain = ran.gain(returns, ran.average())
    return GauntletReport(
        [strength_in(history, window, factor), _above_average(gain, "12_gain_over_average")]
    )


def _run_inputs(panel: Panel, period: DataPeriod) -> RunInputs:
    return RunInputs(
        hypothesis=QUESTION,
        strategy_name=STRATEGY,
        parameters={"choices": CHOICES, "top": TOP, "every": EVERY, "deals": DEALS},
        universe=[str(name) for name in panel.universe],
        history=panel.history,
        storage_uri=str(settings.lake),
        seed=SEED,
        cost_model="NSE_EQUITY_DELIVERY",
        period=period,
        strategy_id=STRATEGY if period.is_locked else None,
    )


def _close(connection: Connection, stage: str, reason: str) -> int:
    """Record a rejection, for good."""
    repository = ExperimentRepository(connection)
    repository.resolve_hypothesis(QUESTION.hypothesis_id, HypothesisStatus.REJECTED)
    repository.record_rejection(Rejection(QUESTION.hypothesis_id, stage, reason))
    connection.commit()
    print(f"\nREJECTED at {stage}. The question is closed.")
    return 0


def _say_why(report: GauntletReport) -> str:
    return "; ".join(f"{r.test} {r.statistic:.4g}: {r.reason}" for r in report.failures)


def uncommitted() -> bool:
    """Whether tracked code differs from the commit a verdict would name."""
    found = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],  # noqa: S607 - git from PATH
        capture_output=True,
        text=True,
        check=False,
    )
    return found.returncode != 0 or bool(found.stdout.strip())


def _ready(connection: Connection) -> Hypothesis | None:
    """The question as registered, or None having said why it cannot be run."""
    with connection.cursor() as cur:
        cur.execute("SELECT status FROM hypotheses WHERE statement = %s", [QUESTION.statement])
        row = cur.fetchone()
    if row is None:
        print("not registered yet: python -m apps.cli.preregister --register")
        return None
    if str(row[0]) != HypothesisStatus.OPEN.value:
        print(f"already answered: {row[0]}. It is asked once.")
        return None
    return QUESTION


def examine(connection: Connection, history: pl.DataFrame) -> int:
    """Every stage in order, each recorded before the next begins."""
    before = unlocked(history)
    print("THE IDEA, on the repaired filings, to June 2025")
    success, kill = EARLIER.success_criteria, EARLIER.kill_criteria
    verdict = judge(before, FACTOR, success, kill, MIN_ADV, 0)
    print(f"  {verdict.reason}", flush=True)
    if "clears stage 3" not in verdict.reason:
        return _close(connection, "repaired filings", verdict.reason)

    print("\nSTAGE 1, the account against the average of its list, to June 2025", flush=True)
    first = judge_stage_one(before)
    record_run(connection, _run_inputs(first.panel, DataPeriod.VALIDATION), gauntlet=first.report)
    print(first.report.format())
    print("  printed, not judged:")
    print("\n".join(result.format() for result in first.unjudged), flush=True)
    if not first.report.passed:
        return _close(connection, "stage 1", _say_why(first.report))

    print(f"\nSTAGE 2, the locked year, {TEST[0]} to {TEST[1]}. Opened now, once.", flush=True)
    repository = ExperimentRepository(connection)
    repository.ensure_strategy(STRATEGY, QUESTION.hypothesis_id, "fundamental")
    opened = record_run(connection, _run_inputs(first.panel, DataPeriod.LOCKED_TEST))
    second = judge_locked_year(history)
    for result in second.results:
        repository.record_gauntlet(opened.experiment_id, result)
    connection.commit()
    print(second.format())
    if not second.passed:
        return _close(connection, "locked year", _say_why(second))
    repository.resolve_hypothesis(QUESTION.hypothesis_id, HypothesisStatus.CONFIRMED)
    connection.commit()
    print("\nCONFIRMED. It earns a paper account of its own, not real money.")
    return 0


def run() -> int:
    assert TEST[0] > VAL[1], "the locked year starts after everything else"
    if uncommitted():
        print("commit the code first: the verdict names the commit it came from")
        return 1
    with optional_connection() as connection:
        if connection is None:
            print("database unreachable: a test that cannot be recorded is not run")
            return 1
        if _ready(connection) is None:
            return 1
        connection.commit()
        return examine(connection, load_panel(PanelStore(settings.lake, venue="NSE")))


if __name__ == "__main__":
    sys.exit(run())
