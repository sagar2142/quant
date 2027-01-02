"""The final test, run once -- MASTER_PLAN §5.3, §5.4, §12.7.

What is tested here is the order. Nothing may come out of the locked year
before everything else has passed and its one access has been written down.
"""

from __future__ import annotations

import subprocess
import uuid
from contextlib import nullcontext
from dataclasses import replace
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from apps.cli import final_verdict as fv
from apps.cli.question import TEST, VAL
from apps.cli.resolve_studies import Verdict
from core.clock import UTC
from data.universe.moving import MovingList
from engine.backtest import Shown
from engine.experiments.registry import UNSET_ID, DataPeriod, HypothesisStatus
from engine.experiments.repository import ExperimentRepository, LockedTestReusedError
from engine.validation.report import (
    MIN_DROPOUT_SAMPLES,
    MIN_PLACEBO_SAMPLES,
    GauntletReport,
    GauntletResult,
)
from quant.research.factors import Factor
from tests.test_pool import workload  # noqa: F401 - a fixture

CLEARED = Verdict(HypothesisStatus.OPEN, "IC +0.0300 at t 5.00; clears stage 3")
MISSED = Verdict(HypothesisStatus.REJECTED, "IC +0.0040 at t 0.90")


def result(test: str, passed: bool) -> GauntletResult:
    return GauntletResult(test, passed, 1.0, 0.0, "because")


def report(passed: bool) -> GauntletReport:
    return GauntletReport([result("one", True), result("two", passed)])


class Run:
    """Everything `examine` does, in the order it does it."""

    def __init__(self, monkeypatch, idea=CLEARED, first=True, second=True) -> None:
        self.did: list[str] = []
        self.years: list[date] = []
        self.closed: list[tuple[HypothesisStatus, str]] = []
        self.why: list[str] = []
        panel = SimpleNamespace(universe=("NSE:A",), history=pl.DataFrame())

        def judge(history, *_):
            self.did.append("idea")
            self.years.append(history["event_time"].max().date())
            return idea

        def stage_one(history):
            self.did.append("stage 1")
            self.years.append(history["event_time"].max().date())
            return fv.StageOne(report(first), (result("3", False),), np.zeros(3), panel)

        def stage_two(history):
            self.did.append("locked year read")
            self.years.append(history["event_time"].max().date())
            return report(second)

        def record_run(_connection, inputs, gauntlet=None):
            self.did.append(f"recorded {inputs.period.value} {inputs.strategy_id}")
            assert (gauntlet is None) == inputs.period.is_locked
            return SimpleNamespace(experiment_id=uuid.uuid4())

        outer = self

        class Repository:
            def __init__(self, _connection) -> None: ...

            def ensure_strategy(self, name, *_):
                outer.did.append(f"named {name}")

            def record_gauntlet(self, *_): ...

            def resolve_hypothesis(self, hypothesis_id, status):
                assert hypothesis_id == fv.QUESTION.hypothesis_id
                outer.did.append(status.value)

            def record_rejection(self, rejection):
                outer.why.append(f"{rejection.killed_at_stage}: {rejection.reason}")

        monkeypatch.setattr(fv, "judge", judge)
        monkeypatch.setattr(fv, "judge_stage_one", stage_one)
        monkeypatch.setattr(fv, "judge_locked_year", stage_two)
        monkeypatch.setattr(fv, "record_run", record_run)
        monkeypatch.setattr(fv, "ExperimentRepository", Repository)
        days = [date(2025, 6, 30), date(2025, 7, 1), date(2026, 7, 31)]
        history = pl.DataFrame(
            {"event_time": [datetime(d.year, d.month, d.day, 10, tzinfo=UTC) for d in days]}
        )
        assert fv.examine(SimpleNamespace(commit=lambda: None), history) == 0


VALIDATION = f"recorded {DataPeriod.VALIDATION.value} None"
OPENED = f"recorded {DataPeriod.LOCKED_TEST.value} {fv.STRATEGY}"


class TestTheOrder:
    def test_the_access_is_written_down_before_the_year_is_read(self, monkeypatch) -> None:
        ran = Run(monkeypatch)
        assert ran.did == [
            "idea",
            "stage 1",
            VALIDATION,
            f"named {fv.STRATEGY}",
            OPENED,
            "locked year read",
            HypothesisStatus.CONFIRMED.value,
        ]
        assert ran.why == []

    def test_nothing_before_it_is_shown_the_locked_year(self, monkeypatch) -> None:
        assert Run(monkeypatch).years == [VAL[1], VAL[1], TEST[1]]

    def test_an_idea_that_fails_on_the_repaired_filings_goes_no_further(self, monkeypatch) -> None:
        ran = Run(monkeypatch, idea=MISSED)
        assert ran.did == ["idea", HypothesisStatus.REJECTED.value]
        assert ran.why == [f"repaired filings: {MISSED.reason}"]

    def test_an_account_that_fails_leaves_the_year_locked(self, monkeypatch) -> None:
        ran = Run(monkeypatch, first=False)
        assert ran.did == ["idea", "stage 1", VALIDATION, HypothesisStatus.REJECTED.value]
        assert ran.why == ["stage 1: two 1: because"]

    def test_a_year_that_fails_closes_the_question(self, monkeypatch) -> None:
        ran = Run(monkeypatch, second=False)
        assert ran.did[-2:] == ["locked year read", HypothesisStatus.REJECTED.value]
        assert ran.why == ["locked year: two 1: because"]


class TestItWillNotStart:
    @pytest.fixture(autouse=True)
    def _nothing_runs(self, monkeypatch) -> None:
        def never(*_):
            raise AssertionError("it started")

        monkeypatch.setattr(fv, "examine", never)
        monkeypatch.setattr(fv, "load_panel", never)
        monkeypatch.setattr(fv, "uncommitted", lambda: False)

    def connected(self, monkeypatch, row) -> None:
        cursor = SimpleNamespace(execute=lambda *_: None, fetchone=lambda: row)
        connection = SimpleNamespace(cursor=lambda: nullcontext(cursor), commit=lambda: None)
        monkeypatch.setattr(fv, "optional_connection", lambda: nullcontext(connection))

    def test_on_code_no_commit_describes(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(fv, "uncommitted", lambda: True)
        assert fv.run() == 1
        assert "commit the code first" in capsys.readouterr().out

    def test_without_somewhere_to_record_the_answer(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(fv, "optional_connection", lambda: nullcontext(None))
        assert fv.run() == 1
        assert "not run" in capsys.readouterr().out

    def test_before_the_question_is_registered(self, monkeypatch, capsys) -> None:
        self.connected(monkeypatch, None)
        assert fv.run() == 1
        assert "--register" in capsys.readouterr().out

    @pytest.mark.parametrize("status", ["REJECTED", "CONFIRMED", "ABANDONED"])
    def test_a_second_time(self, monkeypatch, capsys, status) -> None:
        self.connected(monkeypatch, (HypothesisStatus[status].value,))
        assert fv.run() == 1
        assert "asked once" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("code", "printed", "expected"),
        [(0, "", False), (0, " M apps/cli/pool.py\n", True), (128, "", True)],
    )
    def test_what_counts_as_uncommitted(self, monkeypatch, code, printed, expected) -> None:
        monkeypatch.undo()
        answer = subprocess.CompletedProcess([], code, stdout=printed)
        monkeypatch.setattr(fv.subprocess, "run", lambda *_, **__: answer)
        assert fv.uncommitted() is expected


class TestTheMarks:
    def test_they_are_the_ones_registered(self) -> None:
        """An edit here after the run would change what it meant."""
        marks = fv.QUESTION.success_criteria
        assert marks["stage_2_strength_t"] == f">= {fv.STRENGTH_T}" == ">= 1.5"
        assert (fv.GAIN, fv.HORIZON, fv.DROPOUTS, fv.DEALS) == (0.0, 21, 30, 100)
        assert marks["stage_2"].startswith(f"{TEST[0]} to {TEST[1]}")
        assert "checks 3 and 4" in fv.QUESTION.kill_criteria["not_judged"]

    def test_the_earlier_question_is_the_one_about_earnings_surprise(self) -> None:
        assert "IC" in str(fv.QUESTION.success_criteria["first"])
        assert fv.EARLIER.success_criteria["ic_21d"] == ">= 0.02"
        assert fv.EARLIER.success_criteria["t_stat"] == ">= 3.0"

    @pytest.mark.parametrize(("daily", "passed"), [(0.0001, True), (0.0, False), (-0.0001, False)])
    def test_an_account_has_to_be_ahead_of_the_average(self, daily, passed) -> None:
        gain = np.array([daily + 0.001, daily - 0.001] * 50)
        assert fv._above_average(gain).passed is passed

    @pytest.mark.parametrize(("t_stat", "passed"), [(1.5, True), (1.49, False), (-4.0, False)])
    def test_the_strength_needed(self, monkeypatch, t_stat, passed) -> None:
        found = SimpleNamespace(t_stat=t_stat, mean=0.02, sessions=250)
        monkeypatch.setattr(fv, "build_factor", lambda history, _spec: history)
        monkeypatch.setattr(fv, "analyse_factor", lambda *_: SimpleNamespace(horizons=[found]))
        history = pl.DataFrame({"event_time": [datetime(2025, 7, 1, 10, tzinfo=UTC)]})
        assert fv.strength_in(history, TEST, Factor.EARNINGS_SURPRISE).passed is passed


class TestTheYearItself:
    def test_strength_is_of_the_scores_inside_it_with_everything_before_to_go_on(
        self, monkeypatch
    ) -> None:
        """A share needs a year of prices behind it to be scored. Given only the
        window, a rehearsal scored nothing and would have been a rejection."""
        seen: dict[str, list[date]] = {}

        def remember(key):
            def look(frame, *_):
                seen[key] = [frame["event_time"].min().date(), frame["event_time"].max().date()]
                return (
                    frame
                    if key == "given"
                    else SimpleNamespace(
                        horizons=[SimpleNamespace(t_stat=0.0, mean=0.0, sessions=0)]
                    )
                )

            return look

        monkeypatch.setattr(fv, "build_factor", remember("given"))
        monkeypatch.setattr(fv, "analyse_factor", remember("scored"))
        start = datetime(2024, 1, 1, 10, tzinfo=UTC)
        history = pl.DataFrame({"event_time": [start + timedelta(days=i) for i in range(1100)]})
        fv.strength_in(history, TEST, Factor.EARNINGS_SURPRISE)
        assert seen["given"] == [start.date(), TEST[1]]
        assert seen["scored"] == [TEST[0], TEST[1]]


class TestACheckThatCouldNotBeMade:
    def test_it_is_not_taken_for_a_pass(self, monkeypatch, workload) -> None:  # noqa: F811
        """`GauntletReport` passes over a skipped check."""
        days = workload.panel.history["event_time"].unique().len()
        everyone = MovingList((datetime(2024, 1, 1, tzinfo=UTC),), (workload.panel.universe,))
        ran = SimpleNamespace(
            panel=replace(workload.panel, shown=Shown(members=everyone)),
            sessions=(),
            average=lambda *_: np.full(days, 0.0001),
            gain=lambda returns, _average: np.asarray(returns),
        )
        noise = np.random.default_rng(3).normal(0.001, 0.01, (200, days))
        monkeypatch.setattr(fv, "build_panel", lambda *_: workload.panel)
        monkeypatch.setattr(fv, "scores_by_share", lambda *_: pl.DataFrame())
        monkeypatch.setattr(fv, "first_evening", lambda *_: None)
        monkeypatch.setattr(fv, "stretch", lambda *_: ran)
        monkeypatch.setattr(fv, "run_top_scores", lambda *_, **__: noise[0])
        monkeypatch.setattr(fv, "run_jobs", lambda jobs, *_, **__: list(noise[: len(jobs)]))
        monkeypatch.setattr(fv, "_on_a_changed_future", lambda *_: noise[0])
        monkeypatch.setattr(fv, "regime_slices", lambda *_: {})
        with pytest.raises(ValueError, match="nothing is judged"):
            fv.judge_stage_one(pl.DataFrame())

    def test_the_real_run_is_large_enough_for_every_check(self) -> None:
        """A rehearsal with eight random accounts was refused, as it should be."""
        assert fv.DROPOUTS >= MIN_DROPOUT_SAMPLES
        assert fv.DEALS >= MIN_PLACEBO_SAMPLES


@pytest.mark.integration
class TestInTheDatabase:
    """The one-access rule lives in the database, so it is asked there."""

    def test_the_second_opening_is_refused(self, db, monkeypatch, workload) -> None:  # noqa: F811
        mine = f"test-{uuid.uuid4().hex[:8]}"
        asked = replace(fv.QUESTION, statement=f"{mine} is asked", hypothesis_id=UNSET_ID)
        monkeypatch.setattr(fv, "STRATEGY", mine)
        monkeypatch.setattr(fv, "QUESTION", asked)
        # Nothing here may outlive the test, so what it commits is not committed.
        connection = SimpleNamespace(
            cursor=db.cursor, transaction=db.transaction, commit=lambda: None
        )
        repository = ExperimentRepository(connection)
        inputs = fv._run_inputs(workload.panel, DataPeriod.LOCKED_TEST)
        repository.ensure_hypothesis(asked)
        for _ in range(2):  # naming it twice is not an error
            repository.ensure_strategy(mine, asked.hypothesis_id, "fundamental")
        fv.record_run(connection, inputs)
        with pytest.raises(LockedTestReusedError):
            fv.record_run(connection, inputs)
        with db.cursor() as cur:
            cur.execute("SELECT count(*) FROM test_set_access WHERE strategy_id = %s", [mine])
            assert cur.fetchone()[0] == 1
