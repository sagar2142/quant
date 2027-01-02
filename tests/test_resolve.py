"""Closing hypotheses against their own criteria — MASTER_PLAN §5.1, §5.5.

Pre-registration is worth nothing if closing is a matter of opinion afterwards,
so these test that the verdict follows mechanically from the criteria the
hypothesis carries — and, more importantly, that stage 3 cannot confirm.

The first version of the resolver marked `ma200_distance` CONFIRMED on
stage-3 evidence while the gauntlet had already rejected it at walk-forward.
That would have written a verdict the next stage contradicts into the very
audit trail the M6/M7 gate exists to protect.
"""

from __future__ import annotations

import argparse
import uuid
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from apps.cli.panels import Panel
from apps.cli.resolve import (
    MIN_T_STAT,
    TESTED_BY,
    committed_horizon,
    factor_for,
    judge,
    record_verdict,
    run_study,
    threshold,
)
from apps.cli.resolve_studies import Verdict
from core.clock import UTC
from engine.experiments.registry import HypothesisStatus, Rejection
from quant.research.factors import Factor
from tests.test_research import panel


class TestCriteriaParsing:
    def test_a_threshold_is_read_from_the_text_it_was_written_as(self):
        assert threshold({"ic_21d": ">= 0.02"}, "ic_21d", 0.0) == pytest.approx(0.02)
        assert threshold({"ic_5d": "< 0.005"}, "ic_5d", 0.0) == pytest.approx(0.005)

    def test_an_unreadable_criterion_falls_back(self):
        assert threshold({"ic_21d": "somewhat positive"}, "ic_21d", 0.02) == pytest.approx(0.02)

    def test_a_missing_criterion_falls_back(self):
        assert threshold({}, "ic_21d", 0.02) == pytest.approx(0.02)

    def test_the_committed_horizon_is_read_not_assumed(self):
        """A 5-day claim judged on a 21-day IC is unfalsifiable either way."""
        assert committed_horizon({"ic_5d": ">= 0.02"}) == 5
        assert committed_horizon({"ic_1d": ">= 0.02"}) == 1
        assert committed_horizon({"ic_21d": ">= 0.02"}) == 21

    def test_an_unspecified_horizon_defaults_to_the_common_one(self):
        assert committed_horizon({"t_stat": ">= 3.0"}) == 21


class TestMapping:
    def test_a_registered_question_maps_to_its_factor(self):
        factor, mapped = factor_for("Distance from the 200-day moving average is distinct")
        assert mapped
        assert factor is Factor.MA200_DISTANCE

    def test_an_untestable_question_maps_to_nothing_but_is_still_recognised(self):
        """Distinguished from an unknown statement: this one was registered and
        the factor lab genuinely cannot express it."""
        factor, mapped = factor_for("Opening gaps mean-revert intraday on NSE equities")
        assert mapped
        assert factor is None

    def test_an_unknown_statement_is_not_mapped(self):
        factor, mapped = factor_for("exploratory runs of demo_strategy")
        assert not mapped
        assert factor is None

    def test_every_catalogue_question_is_accounted_for(self):
        """A question nobody mapped would be silently skipped forever."""
        from apps.cli.preregister import ALL_QUESTIONS

        for hypothesis in ALL_QUESTIONS:
            _, mapped = factor_for(hypothesis.statement)
            assert mapped, hypothesis.statement

    def test_the_untestable_ones_are_declared_rather_than_guessed(self):
        """A `None` says the factor lab cannot express the question — it does
        not say the question goes unanswered.

        Asserting the route rather than a count. The count was four when four
        studies existed and became stale the moment a cadence comparison was
        added; what actually has to hold is that every question the lab cannot
        score is picked up by something that can, or it is silently OPEN for
        ever.
        """
        from apps.cli.resolve import (
            BRAKE_BY,
            CADENCE_BY,
            ELSEWHERE_BY,
            RANKING_BY,
            SIZING_BY,
            STUDIED_BY,
        )

        unmappable = [k for k, v in TESTED_BY.items() if v is None]
        assert unmappable, "the marker is load-bearing; something should be using it"
        for prefix in unmappable:
            own = (*STUDIED_BY, *CADENCE_BY, *SIZING_BY, *RANKING_BY, *BRAKE_BY)
            studies = (*own, *ELSEWHERE_BY)
            routed = any(prefix.startswith(k) for k in studies)
            assert routed, f"{prefix} has no test at all"

    def test_a_question_asked_once_is_left_open_and_says_what_answers_it(self):
        """`resolve` runs as often as anyone likes, so it must not answer one
        whose whole worth is that it is asked a single time."""
        from apps.cli.questions_sixth import SIXTH_ROUND
        from apps.cli.resolve import parse_args, resolve_one

        (question,) = SIXTH_ROUND
        verdict = resolve_one(pl.DataFrame(), question.statement, {}, {}, parse_args([]))
        assert verdict is not None
        assert verdict.status is HypothesisStatus.OPEN
        assert "apps.cli.final_verdict" in verdict.reason


class TestJudgement:
    """Whether a verdict follows from the numbers, not from the reader."""

    def market(self, drift: float = 0.0009, seed: int = 3) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        series = {}
        for i in range(30):
            step = (i - 15) * drift
            series[f"N{i:02d}"] = list(100.0 * np.exp(np.cumsum(rng.normal(step, 0.004, 400))))
        return panel(series)

    def criteria(self, horizon: int = 21) -> tuple[dict, dict]:
        success = {f"ic_{horizon}d": ">= 0.02", "t_stat": ">= 3.0"}
        kill = {f"ic_{horizon}d": "< 0.005"}
        return success, kill

    def test_stage_three_never_confirms(self):
        """Clearing stage 3 is permission to build a strategy, not evidence one
        works. `ma200_distance` cleared every threshold here and was then
        rejected by the gauntlet at walk-forward."""
        success, kill = self.criteria()
        verdict = judge(self.market(), Factor.MOMENTUM_1M, success, kill, 0.0, 0)
        assert verdict.status is not HypothesisStatus.CONFIRMED

    def test_a_signal_below_its_kill_threshold_is_rejected(self):
        success, kill = self.criteria()
        # Pure noise: no cross-sectional drift for the signal to find.
        verdict = judge(self.market(drift=0.0), Factor.MOMENTUM_1M, success, kill, 0.0, 0)
        assert verdict.status is HypothesisStatus.REJECTED

    def test_a_clearing_signal_stays_open_and_says_why(self):
        success, kill = self.criteria()
        verdict = judge(self.market(), Factor.MOMENTUM_1M, success, kill, 0.0, 0)
        if verdict.status is HypothesisStatus.OPEN and "clears stage 3" in verdict.reason:
            assert "gauntlet" in verdict.reason

    def test_the_reason_carries_the_numbers_it_judged_on(self):
        """A verdict nobody can audit is a verdict nobody should trust."""
        success, kill = self.criteria()
        verdict = judge(self.market(), Factor.MOMENTUM_1M, success, kill, 0.0, 0)
        assert "IC(" in verdict.reason
        assert "net" in verdict.reason

    def test_an_unscoreable_factor_stays_open(self):
        """No names surviving the filters is not evidence against the idea."""
        success, kill = self.criteria()
        empty = self.market().head(0)
        verdict = judge(empty, Factor.MOMENTUM_1M, success, kill, 0.0, 0)
        assert verdict.status is HypothesisStatus.OPEN

    def test_the_significance_floor_is_uniform(self):
        """A threshold tuned per idea is a threshold tuned to the answer."""
        assert MIN_T_STAT == 3.0


class TestGapReversionIsAbandonedNotConfirmed:
    """A statistic that noise reproduces is not a finding — MASTER_PLAN §5.1.

    `gap = open / prev_close - 1` and `intraday = close / open - 1` share the
    open with opposite signs, so error in the recorded open manufactures
    negative correlation in a market with none. The registered hypothesis was
    therefore closed as untestable with daily bars rather than confirmed —
    and, importantly, rather than rejected: the claim was never shown false.
    """

    def reverting(self, names: int = 30, sessions: int = 400) -> pl.DataFrame:
        """Long enough to survive `prepare_panel`, which the resolver applies
        before the study runs and which drops names without enough history."""
        from tests.test_studies import TestGapReversion

        return TestGapReversion().reverting(names, sessions)

    def test_a_significant_result_is_abandoned_rather_than_left_open(self):
        verdict = run_study(self.reverting(), "gap_reversion", "negative")
        assert verdict.status is HypothesisStatus.ABANDONED
        assert "unidentified" in verdict.reason

    def test_it_is_not_recorded_as_a_rejection(self):
        """Rejecting would put "this claim is false" on the record, which the
        evidence does not support. The claim is untested, not disproved."""
        verdict = run_study(self.reverting(), "gap_reversion", "negative")
        assert verdict.status is not HypothesisStatus.REJECTED

    def test_an_insignificant_result_is_still_a_genuine_rejection(self):
        """The confound only pushes negative, so finding nothing despite it is
        informative — that path must stay a rejection."""
        rng = np.random.default_rng(7)
        flat = panel({f"N{i:02d}": list(100.0 + rng.normal(0, 1, 10)) for i in range(30)})
        verdict = run_study(flat, "gap_reversion", "negative")
        assert verdict.status is HypothesisStatus.REJECTED


class TestTheLockedYearStaysLocked:
    def test_a_signal_is_not_scored_on_it(self):
        """It was: every signal was judged on the whole lake, so the year kept
        back for one final look had been looked at by each of them."""
        from apps.cli.question import TEST
        from apps.cli.resolve import unlocked

        days = [date(2025, 6, 27), date(2025, 6, 30), date(2025, 7, 1), date(2026, 5, 4)]
        frame = pl.DataFrame({"event_time": [datetime(d.year, d.month, d.day) for d in days]})
        assert unlocked(frame)["event_time"].max().date() < TEST[0]
        assert unlocked(frame).height == 2

    @pytest.mark.parametrize(("hypothesis", "last_seen"), [("some-id", 0), (None, 1)])
    def test_nor_is_a_registered_gauntlet_run(self, monkeypatch, hypothesis, last_seen):
        """Nor may the year choose which names the rest is tested on."""
        from apps.cli import validate

        days = [datetime(2025, 6, 30, 10, tzinfo=UTC), datetime(2026, 5, 4, 10, tzinfo=UTC)]
        history = pl.DataFrame({"event_time": days, "instrument_id": "X:A", "symbol": "A"})
        asked: list[object] = []

        class Engine:
            def __init__(self, **_: object) -> None: ...

            def run(self, frame: pl.DataFrame, **_: object) -> argparse.Namespace:
                asked.append(frame["event_time"].max())
                return argparse.Namespace(equity_curve=pl.DataFrame({"equity": [1.0]}))

        def panel(frame: pl.DataFrame, _top: int) -> Panel:
            asked.append(frame["event_time"].max())
            return Panel(history=frame, instruments={}, universe=("X:A",))

        monkeypatch.setattr(validate, "load_panel", lambda _: history)
        monkeypatch.setattr(validate, "build_panel", panel)
        monkeypatch.setattr(validate, "BacktestEngine", Engine)
        args = validate.parse_args([])
        args.hypothesis = hypothesis
        assert validate.load_market(args) is not None
        assert asked == [days[last_seen], days[last_seen]]


class TestSizing:
    """Is the scaled book judged on both things it promised?"""

    @pytest.fixture
    def study(self, monkeypatch):
        from apps.cli import resolve_studies

        days = [datetime(2020, 1, 1) + timedelta(days=n) for n in range(300)]
        monkeypatch.setattr(resolve_studies, "build_panel", lambda *_: object())

        def run(plain, scaled):
            books = iter((np.array(plain), np.array(scaled)))
            monkeypatch.setattr(resolve_studies, "run_strategy", lambda *_: next(books))
            return resolve_studies.run_sizing_study(pl.DataFrame({"event_time": days}), "dev")

        return run

    def test_a_better_sharpe_and_a_smaller_fall_goes_on(self, study):
        calm = [0.01, 0.002, -0.004, 0.006] * 50
        rough = [0.01, 0.002, -0.03, 0.025] * 50
        verdict = study(rough, calm)
        assert verdict.status is HypothesisStatus.OPEN
        assert "needs the gauntlet" in verdict.reason

    def test_a_smaller_fall_alone_is_what_holding_cash_does(self, study):
        """Half the book: half the fall, the same Sharpe, nothing learned."""
        plain = np.array([0.01, 0.002, -0.03, 0.025] * 50)
        assert study(plain, plain * 0.5).status is HypothesisStatus.REJECTED

    def test_a_better_sharpe_with_a_deeper_fall_is_rejected(self, study):
        plain = [0.002, -0.004] * 100
        scaled = [0.02, -0.01, 0.02, -0.01] * 40 + [-0.05] * 5
        assert study(plain, scaled).status is HypothesisStatus.REJECTED

    def test_too_short_a_window_settles_nothing(self, monkeypatch):
        from apps.cli import resolve_studies

        monkeypatch.setattr(resolve_studies, "build_panel", lambda *_: object())
        frame = pl.DataFrame({"event_time": [datetime(2020, 1, 1)]})
        verdict = resolve_studies.run_sizing_study(frame, "dev")
        assert verdict.status is HypothesisStatus.OPEN


@pytest.mark.parametrize(
    ("status", "kept"), [(HypothesisStatus.REJECTED, True), (HypothesisStatus.ABANDONED, False)]
)
def test_a_rejection_keeps_the_numbers_it_was_made_on(status, kept):
    """They were printed and lost: the register said no and could not say why."""

    class Register:
        def __init__(self) -> None:
            self.closed: list[object] = []
            self.reasons: list[str] = []

        def resolve_hypothesis(self, question: uuid.UUID, verdict: HypothesisStatus) -> None:
            self.closed.append((question, verdict))

        def record_rejection(self, rejection: Rejection) -> None:
            self.reasons.append(rejection.reason)

    register, question = Register(), uuid.uuid4()
    record_verdict(register, question, Verdict(status, "IC(21d) +0.0010"))
    assert register.closed == [(question, status)]
    assert register.reasons == (["IC(21d) +0.0010"] if kept else [])


def test_the_second_round_says_enough_to_be_wrong():
    """§5.1 at the point of writing: the database checks these too, but only
    once somebody runs --register."""
    from apps.cli.preregister import ALL_QUESTIONS

    assert len({q.statement for q in ALL_QUESTIONS}) == len(ALL_QUESTIONS)
    for question in ALL_QUESTIONS:
        assert len(question.economic_mechanism.strip()) >= 80
        assert question.kill_criteria
