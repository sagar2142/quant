"""Assembling what the twelve-check gauntlet needs — MASTER_PLAN §5.4.

The gauntlet takes a bundle of return series: the strategy's own, a parameter
sweep around it, a placebo drawn from randomised names, and a corrupted-future
control. Building that bundle is most of the work and none of the judgement,
so it lives here and the decisions live next door.

**The sweep is the trial count.** Every configuration run is a trial, and the
Deflated Sharpe the gauntlet computes is only honest if the number handed to it
is the number actually tried (§5.2). Assembling the sweep and counting it are
therefore the same act, which is why they are not in separate places.

**The placebo must be the same shape as the real thing.** A control drawn from
a different number of names, or a different span, tests a different question
and would pass for reasons that have nothing to do with the signal.
"""

from __future__ import annotations

import argparse
import uuid
from decimal import Decimal

import numpy as np
import numpy.typing as npt

from apps.cli.panels import Panel, build_panel
from apps.cli.pool import JobSpec, Workload, auto_workers, run_jobs
from apps.cli.runners import Runners, build_runners, sweep_configurations
from apps.cli.runs import (
    COMPARE_FRACTION,
    MOMENTUM_TOP_FRACTION,
    NSE_SESSIONS,
    SEED,
    SWEEP_TOP_FRACTION,
    SweepTooShortError,
    corrupt_future,
    factor_scores,
)
from core.instruments import InstrumentId
from engine.experiments.recording import exploratory_hypothesis
from engine.experiments.repository import (
    ExperimentRepository,
    UnregisteredHypothesisError,
)
from engine.validation import GauntletInputs
from engine.validation.generators import (
    SamplingSpec,
    dropout_subsets,
    market_proxy,
    placebo_seeds,
    regime_slices,
    sharpes_from,
)
from ops.db import optional_connection
from quant.math.metrics.performance import summarise
from quant.research.factors import Factor


def strategy_name_for(args: argparse.Namespace) -> str:
    """What this run is called, for the experiment row and the standing bucket.

    Derived in one place because it is used twice, in `resolve_trials` (which
    *reads* the trial count) and in `record_gauntlet_run` (which *writes* it).
    Two independent copies of this expression would let the two drift, and the
    result would be a run counted against one hypothesis and deflated against
    another — a discrepancy that shows up as a DSR that never quite moves.
    """
    return f"factor:{args.factor}" if args.factor else "xs_momentum"


def resolve_trials(
    hypothesis: str | None, sweep_size: int, strategy_name: str = "xs_momentum"
) -> tuple[int, bool]:
    """Cumulative trials behind this candidate, and whether that is verified.

    The durable count lives in `hypotheses.n_trials`, incremented by a database
    trigger on every recorded experiment so that no code path can forget it.
    The sweep about to run has not been recorded yet, so it is added on top.

    Args:
        hypothesis: The pre-registered hypothesis id, or None for an
            exploratory run.
        sweep_size: Configurations this run is about to try.
        strategy_name: Identifies the standing exploratory bucket when no
            hypothesis was registered.

    Returns:
        `(n_trials, verified)`. `verified` is False for an exploratory run and
        whenever the count cannot be read — a number the report still prints,
        but one the DSR check refuses to pass on. Falling back silently to the
        sweep size is what made the deflation cosmetic in the first place.

    Note:
        An exploratory run still reads the standing bucket's accumulated count
        rather than starting from zero. It cannot make the DSR *pass*, but a
        larger count deflates harder, and the tenth unregistered attempt at a
        strategy should not be scored as though it were the first.
    """
    if hypothesis is None:
        identifier = exploratory_hypothesis(strategy_name).hypothesis_id
        print("trials: no --hypothesis given; DSR cannot pass on an unverified count")
    else:
        try:
            identifier = uuid.UUID(hypothesis)
        except ValueError:
            print(f"trials: {hypothesis!r} is not a UUID; DSR cannot pass")
            return sweep_size, False

    with optional_connection() as connection:
        if connection is None:
            print("trials: database unreachable; DSR cannot pass on an unverified count")
            return sweep_size, False
        try:
            prior = ExperimentRepository(connection).trials_for(identifier)
        except UnregisteredHypothesisError:
            # An exploratory bucket that has never been written to is simply
            # empty, not an error — it is created when this run is recorded.
            if hypothesis is None:
                return sweep_size, False
            print(f"trials: hypothesis {identifier} is not registered; DSR cannot pass")
            return sweep_size, False

    total = prior + sweep_size
    verified = hypothesis is not None
    print(
        f"trials: {prior} recorded + {sweep_size} in this sweep = {total}"
        f" ({'verified' if verified else 'exploratory, unverified'})"
    )
    return total, verified


__all__ = ["assemble_inputs", "resolve_trials", "strategy_name_for"]


def _base_job(
    args: argparse.Namespace,
    universe: tuple[InstrumentId, ...],
    top_fraction: str | None = None,
) -> JobSpec:
    """One job in the shape this run's strategy takes.

    Explicit parameters rather than `**overrides`: a job is the record of what
    was run, and a typo'd keyword silently becoming a default is exactly the
    kind of thing that makes two runs differ for a reason nobody can find.
    """
    return JobSpec(
        kind="factor" if args.factor else "momentum",
        lookback=args.lookback,
        skip=args.skip,
        universe=universe,
        factor_top_fraction=top_fraction or str(args.top_fraction),
    )


def _sweep_jobs(
    args: argparse.Namespace, universe: tuple[InstrumentId, ...]
) -> list[tuple[str, JobSpec]]:
    """The parameter sweep, as jobs plus the labels they carry.

    Mirrors `Runners.sweep` exactly — same configurations, same order, same
    labels — because the neighbourhood plot and the PBO matrix are built from
    it and a different order would rank a different thing.
    """
    if args.factor:
        return [
            (f"top {frac:.0%}", _base_job(args, universe, top_fraction=str(frac)))
            for frac in SWEEP_TOP_FRACTION
        ]
    return [
        (
            f"{lookback}/{skip}",
            JobSpec(kind="momentum", lookback=lookback, skip=skip, universe=universe),
        )
        for lookback, skip in sweep_configurations()
    ]


def _placebo_n_names(args: argparse.Namespace, choices: int) -> int:
    """How many names the control holds — matched to the strategy under test."""
    fraction = float(args.top_fraction) if args.factor else float(MOMENTUM_TOP_FRACTION)
    return max(1, int(choices * fraction))


def _run_on_a_changed_future(panel: Panel, args: argparse.Namespace) -> npt.NDArray[np.float64]:
    """The same strategy, in a market whose later prices are different.

    Everything is worked out again from the changed prices: the list, the
    splits and a factor's scores. Changing the prices alone would leave those
    as they were, and a list that knew the future would pass.
    """
    changed = build_panel(corrupt_future(panel.history), panel.choices)
    if changed is None:
        return np.array([], dtype=np.float64)
    return build_runners(changed, args).once(changed, Decimal(1))


def assemble_inputs(
    panel: Panel,
    args: argparse.Namespace,
    baseline: npt.NDArray[np.float64],
    runners: Runners,
) -> tuple[GauntletInputs, list[float], list[str]]:
    """Re-run the backtest under every condition the twelve checks require.

    Returns the inputs, the parameter-neighbourhood Sharpes, and their labels.
    The last two are returned rather than recomputed because plotting the
    neighbourhood from a second sweep would risk plotting a different sweep
    than the one that was judged.
    """
    corrupted = _run_on_a_changed_future(panel, args)
    size = int(min(baseline.size, corrupted.size) * COMPARE_FRACTION)
    shuffled = np.concatenate([corrupted[:size], baseline[size:]])

    # The sweep, the dropout subsets and the placebo seeds are sixty-odd
    # independent backtests that share only the panel. They are dispatched
    # together so the pool is started once rather than three times, and the
    # results are sliced back apart in submission order.
    shared = Workload(
        panel=panel,
        scores=factor_scores(panel, Factor(args.factor), args.sessions) if args.factor else None,
    )
    sweep_plan = _sweep_jobs(args, panel.universe)
    subsets = dropout_subsets(
        panel.universe,
        SamplingSpec(seed=SEED, samples=args.dropout_samples, periods_per_year=NSE_SESSIONS),
    )
    seeds = placebo_seeds(
        SamplingSpec(seed=SEED, samples=args.placebo_samples, periods_per_year=NSE_SESSIONS)
    )
    n_names = _placebo_n_names(args, panel.choices)

    jobs = (
        [job for _, job in sweep_plan]
        + [_base_job(args, subset) for subset in subsets]
        + [
            JobSpec(
                kind="placebo",
                lookback=args.lookback,
                skip=args.skip,
                universe=panel.universe,
                seed=seed,
                n_names=n_names,
            )
            for seed in seeds
        ]
    )
    workers = auto_workers(len(jobs), args.workers)
    print(
        f"running {len(jobs)} backtests"
        + (f" across {workers} processes..." if workers > 1 else " one at a time...")
    )
    outcomes = run_jobs(jobs, shared, workers=args.workers)

    cut_sweep = len(sweep_plan)
    cut_dropout = cut_sweep + len(subsets)
    sweep_returns = outcomes[:cut_sweep]
    dropout_returns = outcomes[cut_sweep:cut_dropout]
    placebo_returns = outcomes[cut_dropout:]

    sweep: list[npt.NDArray[np.float64]] = []
    neighbourhood: list[float] = []
    labels: list[str] = []
    for (label, _), rets in zip(sweep_plan, sweep_returns, strict=True):
        if rets.size:
            sweep.append(rets)
            neighbourhood.append(summarise(rets, periods_per_year=NSE_SESSIONS).sharpe)
            labels.append(label)

    if not sweep:
        raise SweepTooShortError

    width = min(r.size for r in sweep)
    sweep_matrix = np.column_stack([r[:width] for r in sweep])
    split = baseline.size // 2

    dropout_spec = SamplingSpec(
        seed=SEED, samples=args.dropout_samples, periods_per_year=NSE_SESSIONS
    )
    dropout = sharpes_from(dropout_returns, dropout_spec)
    print(f"universe dropout: {dropout.size}/{len(subsets)} subsets scored")

    placebo_spec = SamplingSpec(
        seed=SEED, samples=args.placebo_samples, periods_per_year=NSE_SESSIONS
    )
    placebo = sharpes_from(placebo_returns, placebo_spec)
    print(f"placebo: {placebo.size}/{len(seeds)} random-entry runs scored")

    market = market_proxy(panel.signals, panel.universe)
    regimes = regime_slices(baseline, market["market_return"].to_numpy())
    print(f"regimes found: {', '.join(sorted(regimes)) if regimes else 'none — sample too short'}")

    n_trials, trials_verified = resolve_trials(args.hypothesis, len(sweep), strategy_name_for(args))

    inputs = GauntletInputs(
        returns=baseline,
        n_trials=n_trials,
        trials_verified=trials_verified,
        seed=SEED,
        shuffled_future_returns=shuffled,
        sweep_returns=sweep_matrix,
        in_sample_returns=baseline[:split],
        out_of_sample_returns=baseline[split:],
        parameter_neighbourhood=np.array(neighbourhood),
        tripled_cost_returns=runners.once(panel, Decimal(3)),
        universe_dropout_sharpes=dropout,
        regime_returns=dict(regimes) if regimes else None,
        placebo_sharpes=placebo,
        trade_returns=baseline[baseline != 0],
        periods_per_year=NSE_SESSIONS,
    )
    return inputs, neighbourhood, labels
