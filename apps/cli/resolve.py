"""Resolve pre-registered hypotheses against their own criteria — §5.1, §5.5.

    python -m apps.cli.resolve
    python -m apps.cli.resolve --commit

**A hypothesis is closed by the criteria it was registered with, not by
judgement afterwards.** That is the entire point of writing kill criteria down
before the answer is known, and it only means something if closing is
mechanical. This applies each registered hypothesis's own `kill_criteria` and
`success_criteria` to the measured result and writes the verdict.

**Cheapest question first (§5.5).** Stage 3 — the factor lab — answers most of
them: a signal whose IC is below its kill threshold, or whose spread does not
survive its own turnover, is rejected without a backtest ever running. Only what
clears stage 3 is worth the gauntlet, which is the ordering the whole research
loop is built around.

**Stage 3 can reject and cannot confirm.** Clearing it is permission to build a
strategy, not evidence one works, and the gauntlet disagrees often enough to
matter: `ma200_distance` met every stage-3 threshold in this catalogue and was
then rejected at walk-forward. Confirmation is recorded by whoever runs the
gauntlet, against the run that produced it.

**Some questions this cannot answer yet**, and it says so rather than guessing.
Four of the fifteen need machinery the factor lab does not have — a same-session
gap study, a conditional double sort, a timing rather than selection claim.
Those stay OPEN. An unresolved hypothesis is honest; a hypothesis resolved on a
test that was never run is not, and it is exactly the corruption the M6/M7 gate
exists to detect.
"""

from __future__ import annotations

import argparse
import sys
import uuid

import polars as pl

from apps.cli.backtest import load_panel
from apps.cli.brake import run_brake_study
from apps.cli.factor import ROUND_TRIP_COST
from apps.cli.questions_fifth import BRAKE_QUESTION
from apps.cli.questions_fourth import ALGORITHM_QUESTION
from apps.cli.questions_sixth import FAIR_QUESTION
from apps.cli.ranking import run_ranking_study
from apps.cli.resolve_studies import (
    CADENCE_WINDOWS,
    HORIZON_KEYS,
    MIN_T_STAT,
    Verdict,
    run_cadence_study,
    run_sizing_study,
    run_study,
    threshold,
)
from core.config import settings
from data.store.bars import NoDataError
from data.store.panel import PanelStore
from engine.experiments.registry import HypothesisStatus, Rejection
from engine.experiments.repository import ExperimentRepository
from ops.db import optional_connection
from quant.research.factors import (
    FORWARD_HORIZONS,
    Factor,
    FactorSpec,
    build_factor,
)
from quant.research.ic import analyse_factor

RULE = "─" * 78

#: What the register calls the stage this module judges at.
STAGE = "signal test"

#: Which factor tests which registered question, keyed by the opening words of
#: the statement so a reworded mechanism does not silently unmap it.
#:
#: A `None` means the question is real and the factor lab cannot answer it.
#: Those are left OPEN: the alternative is resolving a hypothesis against a test
#: that was never run, which would put a verdict in the record with nothing
#: behind it.
#: The four questions the factor lab cannot express, and the study that can.
#: Each returns the statistic its hypothesis committed to, plus the direction
#: the hypothesis predicted, so the verdict is read off the same way.
STUDIED_BY: dict[str, tuple[str, str]] = {
    "Opening gaps mean-revert": ("gap_reversion", "negative"),
    "Short-term reversal is stronger": ("conditional_ic", "positive"),
    "Cross-sectional return dispersion times": ("dispersion_timing", "positive"),
    "The illiquidity premium survives": ("double_sorted_ic", "positive"),
}

#: The two questions that are about *portfolio construction* rather than about
#: ranking, and the cadence each one committed to.
#:
#: Neither can be answered by a cross-sectional IC, because neither is a claim
#: about which names to hold — both hold exactly the same names as a daily book
#: and differ only in how often that book is re-decided. Judging them on a
#: factor score would return the same number for both arms and resolve nothing.
#:
#: The window matters and is part of the mapping. The 63-session question was
#: registered before anything had been measured, so development data is
#: legitimate evidence for it. The 21-session question was not: it came out of
#: an exploratory sweep, its dev result is already known, and it was registered
#: as confirmatory on that basis. Judging it on dev data would be scoring an
#: answer against the data that produced it.
CADENCE_BY: dict[str, tuple[int, str]] = {
    "A signal is best traded on the horizon": (63, "dev"),
    "A monthly rebalance is the horizon": (21, "val"),
}

TESTED_BY: dict[str, Factor | None] = {
    "Overnight returns and intraday returns": Factor.OVERNIGHT_MOMENTUM,
    "Average trade size predicts": Factor.AVG_TRADE_SIZE,
    "Trade-count shocks signal": Factor.TRADE_COUNT_SHOCK,
    "Divergence between range volatility": Factor.RANGE_VOL_RATIO,
    "Opening gaps mean-revert": None,  # same-session; the lab scores forward horizons
    "Momentum consistency predicts": Factor.MOMENTUM_CONSISTENCY,
    "Price acceleration predicts": Factor.MOMENTUM_ACCELERATION,
    "Distance from the 200-day": Factor.MA200_DISTANCE,
    "Volatility of volatility carries": Factor.VOL_OF_VOL,
    "Short-term reversal computed on residual": Factor.RESIDUAL_REVERSAL,
    "Short-term reversal is stronger": None,  # conditional on turnover, not a sort
    "Cross-sectional return dispersion times": None,  # a timing claim, not selection
    "The illiquidity premium survives": None,  # double sort on size
    "Downside-to-upside volatility asymmetry": Factor.SEMI_DEVIATION_RATIO,
    "Proximity to the 52-week low": Factor.LOW_52W_PROXIMITY,
    "A signal is best traded on the horizon": None,  # cadence, not selection
    "A monthly rebalance is the horizon": None,  # cadence, not selection
    "Quarterly earnings yield predicts": Factor.EARNINGS_YIELD,
    "Net margin predicts": Factor.NET_MARGIN,
    "Prices keep drifting in the direction": Factor.EARNINGS_SURPRISE,
    "A rise in the share of volume taken": Factor.DELIVERY_SHIFT,
    "Holding less of a momentum book": None,  # sizing, not selection
    ALGORITHM_QUESTION: None,  # a list chosen again every session
    BRAKE_QUESTION: None,  # when not to buy, not what to hold
    FAIR_QUESTION: None,  # asked once, by apps.cli.final_verdict
}

#: The question about how much to hold, and the window it committed to.
SIZING_BY: dict[str, str] = {"Holding less of a momentum book": "dev"}

#: The evening algorithm's own ranking, on the list as it stood each session.
RANKING_BY: frozenset[str] = frozenset({ALGORITHM_QUESTION})

#: What the same algorithm should not buy.
BRAKE_BY: frozenset[str] = frozenset({BRAKE_QUESTION})

#: Questions this command leaves alone, and what answers them.
ELSEWHERE_BY: dict[str, str] = {FAIR_QUESTION: "asked once, by python -m apps.cli.final_verdict"}


#: The momentum configuration both cadence questions were registered about:
#: twelve-month lookback, one-month skip. Fixed rather than swept, because a
#: cadence question that also swept the lookback would be two questions.
def factor_for(statement: str) -> tuple[Factor | None, bool]:
    """The factor testing this statement, and whether it is mapped at all."""
    for prefix, factor in TESTED_BY.items():
        if statement.startswith(prefix):
            return factor, True
    return None, False


def committed_horizon(criteria: dict[str, object]) -> int:
    """The forward horizon this hypothesis committed to being judged on."""
    for key, horizon in HORIZON_KEYS.items():
        if key in criteria:
            return horizon
    return 21


def judge(  # noqa: PLR0913, PLR0917 - a hypothesis, its criteria, and the data to test it
    history: pl.DataFrame,
    factor: Factor,
    success: dict[str, object],
    kill: dict[str, object],
    min_adv: float,
    sessions: int,
) -> Verdict:
    """Measure the factor and apply this hypothesis's own thresholds.

    Kill criteria are checked as written: below the IC floor, or a spread that
    does not survive its own turnover, or a sign opposite to the prediction.
    Any one of them closes the question — which is what makes closing
    mechanical rather than a matter of opinion after the fact.
    """
    horizon = committed_horizon(success)
    horizons = tuple(sorted({*FORWARD_HORIZONS, horizon}))
    scored = build_factor(history, FactorSpec(factor, min_adv=min_adv, window=sessions), horizons)
    if scored.is_empty():
        return Verdict(HypothesisStatus.OPEN, "no names survived the filters")

    report = analyse_factor(scored, factor.value, horizons, horizon, 5)
    measured = next((h for h in report.horizons if h.horizon == horizon), None)
    if measured is None:
        return Verdict(HypothesisStatus.OPEN, f"horizon {horizon}d not measured")

    ic = measured.mean
    per_rebalance = min(1.0, report.turnover * report.quantile_horizon)
    net = report.spread - per_rebalance * ROUND_TRIP_COST
    reason = f"{factor.value}: IC({horizon}d) {ic:+.4f} t {measured.t_stat:+.2f} net {net:+.3%}"

    if abs(ic) < threshold(kill, f"ic_{horizon}d", 0.005) or net <= 0 or ic < 0:
        return Verdict(HypothesisStatus.REJECTED, reason)

    # **Stage 3 rejects; it does not confirm.** Meeting the success criteria
    # here means the signal predicts and clears its own costs, which is
    # permission to build a strategy rather than evidence one works (§5.5).
    # The gauntlet disagrees often enough to matter: `ma200_distance` cleared
    # every stage-3 threshold in this catalogue and was then rejected at
    # walk-forward, in-sample 2.77 collapsing to 0.69 out-of-sample. Confirming
    # here would have written a verdict the next stage contradicts.
    if (
        ic >= threshold(success, f"ic_{horizon}d", 0.02)
        and abs(measured.t_stat) >= MIN_T_STAT
        and net > 0
    ):
        return Verdict(HypothesisStatus.OPEN, f"{reason} — clears stage 3, needs the gauntlet")
    return Verdict(HypothesisStatus.OPEN, reason)


#: The registered split (§5.3). Duplicated from the pre-registration catalogue
#: rather than imported, because the windows a hypothesis was registered under
#: must not follow a later edit to that file — the whole point of §5.1 is that
#: the goalposts cannot move after the fact.


def unlocked(history: pl.DataFrame) -> pl.DataFrame:
    """History up to the end of validation (§5.3).

    Signals were scored on everything in the lake, which included the final
    year every hypothesis registers as locked. A year looked at by each of
    them on the way past is not one that can be used once at the end.
    """
    end = CADENCE_WINDOWS["val"][1]
    return history.filter(pl.col("event_time").dt.date() <= end)


def resolve_one(
    history: pl.DataFrame,
    statement: str,
    success: dict[str, object],
    kill: dict[str, object],
    args: argparse.Namespace,
) -> Verdict | None:
    """The verdict for one statement, or None if it is not a catalogue entry.

    Two routes, because the catalogue asks two shapes of question: eleven are
    cross-sectional signals the factor lab scores, and four are claims that
    need a study of their own. Both are judged against what the hypothesis
    committed to; neither is judged by reading the number and deciding.
    """
    factor, mapped = factor_for(statement)
    if not mapped:
        return None
    if factor is not None:
        return judge(unlocked(history), factor, success, kill, args.min_adv, args.sessions)

    if statement.startswith(tuple(RANKING_BY)):
        return run_ranking_study(unlocked(history), success, kill)
    if statement.startswith(tuple(BRAKE_BY)):
        return run_brake_study(unlocked(history))

    sizing = next((v for k, v in SIZING_BY.items() if statement.startswith(k)), None)
    if sizing is not None:
        return run_sizing_study(history, sizing)

    cadence = next((v for k, v in CADENCE_BY.items() if statement.startswith(k)), None)
    if cadence is not None:
        return run_cadence_study(history, *cadence, success, kill)

    study = next((v for k, v in STUDIED_BY.items() if statement.startswith(k)), None)
    if study is None:
        where = (v for k, v in ELSEWHERE_BY.items() if statement.startswith(k))
        return Verdict(HypothesisStatus.OPEN, next(where, "no test exists for this"))
    return run_study(history, *study)


def record_verdict(
    repository: ExperimentRepository, hypothesis_id: uuid.UUID, verdict: Verdict
) -> None:
    """Close the question, keeping the numbers a rejection was made on.

    Without them the register says no and cannot say why, and the next person
    to have the idea has to run it again to find out.
    """
    repository.resolve_hypothesis(hypothesis_id, verdict.status)
    if verdict.status is HypothesisStatus.REJECTED:
        repository.record_rejection(
            Rejection(hypothesis_id=hypothesis_id, killed_at_stage=STAGE, reason=verdict.reason)
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Close hypotheses against their own criteria")
    parser.add_argument(
        "--commit",
        action="store_true",
        help="Write the verdicts. Without it, nothing is recorded.",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="WORDS",
        help="Resolve only statements beginning with these words. Repeatable.",
    )
    parser.add_argument("--min-adv", type=float, default=1e7)
    parser.add_argument("--sessions", type=int, default=0)
    parser.add_argument("--lake", default=None)
    parser.add_argument(
        "--venue",
        choices=["NSE", "BSE"],
        default="NSE",
        help="Exchange to read. BSE history begins 2024-01-01; NSE begins 2019.",
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    store = PanelStore(args.lake if args.lake is not None else settings.lake, venue=args.venue)
    try:
        history = load_panel(store)
    except NoDataError as exc:
        print(f"{exc}\nRun: python -m apps.cli.ingest_nse --start 2019-01-01")
        return 1

    with optional_connection() as connection:
        if connection is None:
            print("database unreachable — nothing to resolve against")
            return 1
        repository = ExperimentRepository(connection)
        with connection.cursor() as cur:
            cur.execute(
                "SELECT hypothesis_id, statement, success_criteria, kill_criteria "
                "FROM hypotheses WHERE status = 'OPEN' ORDER BY created_at"
            )
            open_rows = cur.fetchall()
        if args.only:
            open_rows = [r for r in open_rows if str(r[1]).startswith(tuple(args.only))]

        print()
        print(RULE)
        print(f"RESOLVING {len(open_rows)} OPEN HYPOTHESES against their own criteria")
        print(RULE)
        print("\n  Stage 3 first. A signal below its kill threshold is rejected without")
        print("  a backtest ever running — which is the ordering the loop is built on.\n")

        verdicts: list[tuple[uuid.UUID, str, HypothesisStatus, str]] = []
        for hypothesis_id, statement, success, kill in open_rows:
            verdict = resolve_one(history, str(statement), success, kill, args)
            if verdict is None:
                print(f"  [ SKIP  ] {str(statement)[:52]:<54} not a pre-registered question")
                continue
            # Every status the enum carries, not the three the judge usually
            # returns. A missing key crashed the whole run part way through --
            # after printing verdicts for the hypotheses ahead of it and
            # writing none of them -- because one judge path returns ABANDONED
            # and this dict did not know the word.
            mark = {
                HypothesisStatus.CONFIRMED: "CONFIRM",
                HypothesisStatus.REJECTED: "REJECT ",
                HypothesisStatus.OPEN: " OPEN  ",
                HypothesisStatus.ABANDONED: "ABANDON",
            }[verdict.status]
            print(f"  [{mark}] {str(statement)[:52]:<54} {verdict.reason}")
            if verdict.status is not HypothesisStatus.OPEN:
                verdicts.append((hypothesis_id, str(statement), verdict.status, verdict.reason))

        print()
        print(RULE)
        rejected = sum(1 for _, _, s, _ in verdicts if s is HypothesisStatus.REJECTED)
        confirmed = sum(1 for _, _, s, _ in verdicts if s is HypothesisStatus.CONFIRMED)
        print(
            f"  {rejected} rejected, {confirmed} confirmed, {len(open_rows) - len(verdicts)} left open"
        )
        if verdicts:
            rate = rejected / len(verdicts)
            print(f"  rejection rate {rate:.0%} of those resolved — the M6/M7 gate wants 90%")

        if not args.commit:
            print("\n  Nothing written. Re-run with --commit to record these.")
            print()
            return 0

        for hypothesis_id, _, status, reason in verdicts:
            record_verdict(repository, hypothesis_id, Verdict(status, reason))
        connection.commit()
        print(f"\n  recorded {len(verdicts)} verdicts")
        print()
        return 0


if __name__ == "__main__":
    sys.exit(run())
