"""The measurements a registered hypothesis is resolved against — §5.1, §5.4.

Separated from the resolution itself because they answer different questions.
A study produces numbers; resolution compares those numbers to criteria that
were written down *before* anyone saw them. Keeping the two apart is what
makes the second one auditable: nothing here knows what verdict it is feeding,
so nothing here can be tuned toward one.

Three studies, because the register holds three shapes of claim:

**A signal study** scores a factor against forward returns at the horizon the
hypothesis committed to, and charges the round trip before calling a spread
real.

**A cadence study** asks at what interval a signal should be traded rather than
whether it predicts at all -- the two are different claims, and a factor that
predicts at 63 sessions can still lose money rebalanced daily.

**A conditioned study** splits the panel into buckets and asks whether the
effect survives inside each, which is how an effect that is really a proxy for
something else gets caught.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date

import polars as pl

from apps.cli.backtest import build_universe, nse_instrument
from apps.cli.factor import ROUND_TRIP_COST
from apps.cli.runs import MOMENTUM_TOP_FRACTION, Panel, run_cadence, run_strategy
from core.config import settings
from core.instruments import InstrumentId
from data.store.panel import PanelStore
from engine.experiments.registry import HypothesisStatus
from quant.math.metrics.performance import cagr, max_drawdown, sharpe_ratio
from quant.research.factors import (
    FORWARD_HORIZONS,
    Factor,
    FactorSpec,
    build_factor,
    prepare_panel,
)
from quant.research.ic import analyse_factor
from quant.strategies.baselines import CrossSectionalMomentum
from quant.strategies.overlays import VolatilityTarget

LOOKBACK = 252
SKIP = 21

#: Below this, a window is too short for a 21- or 63-session cadence to have
#: rebalanced enough times to mean anything. Reported as OPEN rather than
#: rejected: too little data is not evidence against a claim.
MIN_CADENCE_SESSIONS = 250

#: How many names the cadence comparison trades. Matched to the gauntlet's
#: default so a hypothesis that clears here is handed to a stage that measures
#: the same book, not a wider or narrower one.
CADENCE_UNIVERSE = 200

#: Significance floor every hypothesis in the catalogue committed to. Uniform
#: on purpose: a threshold tuned per idea is a threshold tuned to the answer.
MIN_T_STAT = 3.0

#: The horizon each hypothesis committed to, read from its own success criteria.
#: A 5-day claim judged on a 21-day IC is unfalsifiable either way.
HORIZON_KEYS = {"ic_1d": 1, "ic_5d": 5, "ic_21d": 21, "ic_63d": 63}

#: What the sizing hypothesis said it would add.
MIN_SHARPE_GAIN = 0.1

CADENCE_WINDOWS: dict[str, tuple[date, date]] = {
    "dev": (date(2019, 1, 1), date(2023, 12, 31)),
    "val": (date(2024, 1, 1), date(2025, 6, 30)),
}


@dataclass(frozen=True)
class Verdict:
    """One hypothesis, judged against the criteria it carries."""

    status: HypothesisStatus
    reason: str


__all__ = [
    "CADENCE_WINDOWS",
    "CONDITION_BUCKETS",
    "HORIZON_KEYS",
    "LOOKBACK",
    "MIN_CADENCE_SESSIONS",
    "MIN_T_STAT",
    "SKIP",
    "Verdict",
    "cadence_panel",
    "conditioned_net_spread",
    "run_cadence_study",
    "run_sizing_study",
    "run_study",
    "threshold",
]


def threshold(criteria: dict[str, object], key: str, fallback: float) -> float:
    """Numeric bound from a criterion written as text, e.g. `">= 0.02"`."""
    raw = str(criteria.get(key, "")).replace(">=", "").replace("<", "").strip()
    try:
        return float(raw)
    except ValueError:
        return fallback


def cadence_panel(span: pl.DataFrame, args: argparse.Namespace) -> Panel | None:
    """A tradable panel over one registered window.

    The universe is built from the whole store rather than from the window, so
    membership stays point-in-time correct: restricting it to names that traded
    inside the window would select on having survived it.
    """
    store = PanelStore(args.lake if args.lake is not None else settings.lake, venue=args.venue)
    universe = build_universe(store, CADENCE_UNIVERSE)
    if not universe:
        return None
    symbols = dict(span.select("instrument_id", "symbol").unique().iter_rows())
    instruments = {InstrumentId(i): nse_instrument(i, symbols.get(i, i)) for i in universe}
    return Panel(history=span, instruments=instruments, universe=universe)


def run_cadence_study(  # noqa: PLR0913, PLR0917 - a hypothesis, its cadence, and the data
    history: pl.DataFrame,
    every: int,
    window: str,
    success: dict[str, object],
    kill: dict[str, object],
    args: argparse.Namespace,
) -> Verdict:
    """Two backtests, identical but for how often the book is re-decided.

    The comparison is the measurement. Sharpe alone would not resolve either
    hypothesis, because both predicted a fee saving *and* an improvement — a
    cadence that halved fees while halving return has not beaten a daily book,
    and one that improved Sharpe while paying the same fees did not do it for
    the reason claimed.

    Rejection is the default. A cadence that fails either arm of its own
    prediction is closed, and one that merely ties is closed too: "no worse
    than daily" was not what was registered, and treating a tie as support is
    how a null result becomes a finding.
    """
    start, end = CADENCE_WINDOWS[window]
    span = history.filter(
        (pl.col("event_time").dt.date() >= start) & (pl.col("event_time").dt.date() <= end)
    )
    sessions = span["event_time"].n_unique()
    if sessions < MIN_CADENCE_SESSIONS:
        return Verdict(HypothesisStatus.OPEN, f"{window} window has only {sessions} sessions")

    panel = cadence_panel(span, args)
    if panel is None:
        return Verdict(HypothesisStatus.OPEN, "universe is empty in this window")

    daily = run_cadence(panel, LOOKBACK, SKIP, 1)
    tested = run_cadence(panel, LOOKBACK, SKIP, every)
    if daily.returns.size == 0 or tested.returns.size == 0:
        return Verdict(HypothesisStatus.OPEN, "no equity curve — nothing traded")

    d_sharpe, t_sharpe = sharpe_ratio(daily.returns), sharpe_ratio(tested.returns)
    d_cagr, t_cagr = cagr(daily.returns), cagr(tested.returns)
    reason = (
        f"{every}d vs daily on {window} ({sessions} sessions): "
        f"sharpe {t_sharpe:+.2f} vs {d_sharpe:+.2f}, "
        f"cagr {t_cagr:+.2%} vs {d_cagr:+.2%}, "
        f"fees {tested.fees:,.0f} vs {daily.fees:,.0f}"
    )

    beat_sharpe = t_sharpe > d_sharpe
    beat_cagr = t_cagr > d_cagr
    halved_fees = tested.fees < daily.fees / 2

    if not (beat_sharpe and beat_cagr):
        return Verdict(HypothesisStatus.REJECTED, f"{reason} — did not beat daily")
    if not halved_fees:
        return Verdict(
            HypothesisStatus.REJECTED, f"{reason} — beat daily, but not by saving fees as claimed"
        )

    # Beating a daily book on one window is not permission to trade it. The
    # gauntlet is the next stage, exactly as for a factor that clears stage 3.
    _ = (success, kill)
    return Verdict(HypothesisStatus.OPEN, f"{reason} — clears its own criteria, needs the gauntlet")


def run_sizing_study(history: pl.DataFrame, window: str, args: argparse.Namespace) -> Verdict:
    """The same momentum book, at full size and scaled to steady volatility.

    Both arms hold the same names on the same days. Both claims have to hold:
    a scale that raises Sharpe and deepens the worst loss has not done what it
    was for, and one that only softens the loss could be had by holding cash.
    """
    start, end = CADENCE_WINDOWS[window]
    span = history.filter(pl.col("event_time").dt.date().is_between(start, end))
    panel = cadence_panel(span, args)
    if panel is None or span["event_time"].n_unique() < MIN_CADENCE_SESSIONS:
        return Verdict(HypothesisStatus.OPEN, f"not enough of the {window} window to measure")

    book = CrossSectionalMomentum(
        lookback_bars=LOOKBACK, skip_bars=SKIP, top_fraction=MOMENTUM_TOP_FRACTION
    )
    plain = run_strategy(panel, book)
    # Capped at one: the claim is about holding less, and this is a cash account.
    scaled = run_strategy(panel, VolatilityTarget(book, target_vol=0.15, max_leverage=1.0))
    if plain.size == 0 or scaled.size == 0:
        return Verdict(HypothesisStatus.OPEN, "no equity curve — nothing traded")

    gain = sharpe_ratio(scaled) - sharpe_ratio(plain)
    before, after = max_drawdown(plain), max_drawdown(scaled)
    reason = (
        f"scaled vs plain on {window}: sharpe {sharpe_ratio(scaled):+.2f} vs "
        f"{sharpe_ratio(plain):+.2f}, worst fall {after:.1%} vs {before:.1%}, "
        f"cagr {cagr(scaled):+.2%} vs {cagr(plain):+.2%}"
    )
    if gain <= 0 or abs(after) >= abs(before):
        return Verdict(HypothesisStatus.REJECTED, reason)
    if gain < MIN_SHARPE_GAIN:
        return Verdict(HypothesisStatus.OPEN, f"{reason} — better, by less than it claimed")
    return Verdict(HypothesisStatus.OPEN, f"{reason} — clears its own criteria, needs the gauntlet")


#: Terciles, matching the studies. The conditioned bucket is the top one.
CONDITION_BUCKETS = 3


def conditioned_net_spread(history: pl.DataFrame, factor: Factor, horizon: int) -> float:
    """Net spread of a factor inside the top tercile of traded volume.

    The conditional hypotheses claim an effect is *stronger* somewhere. Being
    stronger is not the same as being tradeable, and both registered kill
    criteria say so: `or_net_spread: "<= 0"`. A larger IC inside a bucket whose
    spread still cannot pay its own turnover has not found a strategy, and
    high-turnover names are precisely where costs are highest — so the question
    has to be asked of the bucket rather than of the panel.
    """
    horizons = tuple(sorted({*FORWARD_HORIZONS, horizon}))
    scored = build_factor(history, FactorSpec(factor, min_adv=1e7), horizons)
    volume = history.select("event_time", "instrument_id", "volume")
    joined = (
        scored.join(volume, on=["event_time", "instrument_id"], how="left")
        .drop_nulls("volume")
        .with_columns(
            (
                (pl.col("volume").rank("ordinal").over("event_time") - 1)
                * CONDITION_BUCKETS
                // pl.len().over("event_time")
            ).alias("bucket")
        )
    )
    top = joined.filter(pl.col("bucket") == CONDITION_BUCKETS - 1).drop("volume", "bucket")
    if top.is_empty():
        return 0.0
    report = analyse_factor(top, factor.value, horizons, horizon, 5)
    per_rebalance = min(1.0, report.turnover * report.quantile_horizon)
    return float(report.spread - per_rebalance * ROUND_TRIP_COST)


def run_study(history: pl.DataFrame, name: str, predicted: str) -> Verdict:
    """Run one of the four studies and judge it against its own prediction.

    A study answers a claim rather than producing a signal, so the verdict is
    read off the direction and significance the hypothesis committed to. A
    result that is significant in the *opposite* direction is a rejection, not
    a near miss — the prediction was wrong, and saying so is the point.
    """
    from quant.research.studies import (  # noqa: PLC0415 - keeps the import local
        conditional_ic,
        dispersion_timing,
        double_sorted_ic,
        gap_reversion,
    )

    if name == "gap_reversion":
        prepped = prepare_panel(history, FactorSpec(Factor.REVERSAL_5D))
        result = gap_reversion(prepped)
    elif name == "conditional_ic":
        result = conditional_ic(history, FactorSpec(Factor.REVERSAL_5D), 5, "volume")
    elif name == "dispersion_timing":
        result = dispersion_timing(history, FactorSpec(Factor.MOMENTUM_12_1), 21)
    else:
        result = double_sorted_ic(history, FactorSpec(Factor.ILLIQUIDITY), 21, "volume")

    reason = f"{name}: {result.statistic:+.4f} t {result.t_stat:+.2f} n {result.observations}"
    if not result.is_significant:
        return Verdict(HypothesisStatus.REJECTED, f"{reason} — not significant")

    right_way = result.statistic < 0 if predicted == "negative" else result.statistic > 0
    if not right_way:
        return Verdict(HypothesisStatus.REJECTED, f"{reason} — sign opposite to the prediction")

    # **A significant gap reversion is not evidence, because the statistic is
    # not identified from daily bars.** `open` enters the gap positively and
    # the intraday return negatively, so pricing error in the recorded open
    # appears in both with opposite signs and manufactures exactly this result.
    # A market simulated with zero reversion and 1% noise on the open alone
    # reproduces a statistic past the -0.2180 measured here.
    #
    # Abandoned rather than rejected: the claim was not shown false, it was
    # shown untestable with the data this system has. Separating the two needs
    # intraday quotes. A null would still have been informative — the noise only
    # pushes negative — which is why an insignificant result above is a genuine
    # rejection and this one is not.
    if name == "gap_reversion":
        return Verdict(
            HypothesisStatus.ABANDONED,
            f"{reason} — unidentified: opening-print noise reproduces this exactly",
        )

    # A conditional claim commits to a net spread as well as a direction, so
    # ask the bucket it named. Reversal is stronger in high-turnover names —
    # IC 0.0383 against 0.0295 — and the bucket still cannot pay its turnover,
    # which is the hypothesis's own kill criterion rather than a new standard.
    if name == "conditional_ic":
        net = conditioned_net_spread(history, Factor.REVERSAL_5D, 5)
        if net <= 0:
            return Verdict(
                HypothesisStatus.REJECTED,
                f"{reason} — stronger, but the bucket nets {net:+.3%} after costs",
            )
        return Verdict(HypothesisStatus.OPEN, f"{reason} — nets {net:+.3%}, needs the gauntlet")

    # A claim that survives its own test is not yet a strategy: none of these
    # produces a tradeable signal on its own, and confirming here would skip
    # every stage between a finding and a book.
    return Verdict(HypothesisStatus.OPEN, f"{reason} — holds, but is not yet a signal")
