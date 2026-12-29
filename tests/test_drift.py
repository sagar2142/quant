"""Paper against backtest, and whether the cycle is running — §M9, §35.

Two failures matter here and both are silent:

  - a drift number computed from **misaligned sessions**, which is a plausible
    tracking error from a comparison of unrelated days
  - a stalled scheduler that looks exactly like a **quiet market**, because
    "no cycle ran" and "a cycle ran and did nothing" render identically unless
    something separates them
"""

from __future__ import annotations

import tempfile
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from apps.api.paper_status import paper_status_of
from apps.cli.drift import format_report
from quant.math.metrics.drift import MIN_SESSIONS, compare_curves
from trading.paper.state import PaperStateStore

START = date(2026, 8, 3)


def curve(values: list[float], start: date = START) -> dict[date, float]:
    return {start + timedelta(days=i): v for i, v in enumerate(values)}


def flat(n: int, base: float = 1_000_000.0, step: float = 1000.0) -> dict[date, float]:
    return curve([base + i * step for i in range(n)])


class TestDriftRefusesShortSamples:
    def test_no_overlap_is_unmeasurable(self) -> None:
        far = curve([1_000_000.0] * 12, START + timedelta(days=365))
        found = compare_curves(flat(12), far)
        assert not found.measurable
        assert found.sessions == 0

    def test_below_the_minimum_is_unmeasurable(self) -> None:
        """A tracking error from three points is noise wearing a decimal point."""
        found = compare_curves(flat(4), flat(4))
        assert not found.measurable
        assert str(MIN_SESSIONS) in found.reason

    def test_unmeasurable_is_not_zero_drift(self) -> None:
        """Absence is not agreement. It has not looked."""
        found = compare_curves(flat(3), flat(3))
        assert found.tracking_error == 0.0
        assert not found.measurable

    def test_at_the_minimum_it_measures(self) -> None:
        assert compare_curves(flat(MIN_SESSIONS), flat(MIN_SESSIONS)).measurable


class TestDriftAlignment:
    """Sessions are matched by date, never by position."""

    def test_a_missed_cycle_costs_one_session_not_the_rest(self) -> None:
        model = flat(14)
        paper = {d: v for d, v in model.items() if d != START + timedelta(days=3)}
        found = compare_curves(paper, model)
        assert found.sessions == 13
        assert found.measurable

    def test_identical_curves_have_no_drift(self) -> None:
        found = compare_curves(flat(14), flat(14))
        assert found.tracking_error == pytest.approx(0.0, abs=1e-12)
        assert found.gap == pytest.approx(0.0, abs=1e-12)

    def test_offset_dates_never_silently_compare(self) -> None:
        """Same shape, different dates. Zipping by position would compare them
        happily and report a tracking error from unrelated days."""
        aligned = compare_curves(flat(12), flat(12))
        shifted = compare_curves(flat(12), curve([1_000_000.0] * 12, START + timedelta(days=60)))
        assert aligned.measurable
        assert not shifted.measurable
        assert shifted.sessions == 0


class TestDriftDirection:
    def test_paper_trailing_the_model_is_a_negative_gap(self) -> None:
        """The expected direction: paper pays costs the backtest estimated."""
        found = compare_curves(flat(14, step=900.0), flat(14, step=1000.0))
        assert found.gap < 0
        assert found.mean_drift < 0

    def test_paper_ahead_of_the_model_is_reported_not_hidden(self) -> None:
        """Worse than trailing — it usually means they are different strategies."""
        found = compare_curves(flat(14, step=1200.0), flat(14, step=1000.0))
        assert found.gap > 0

    def test_curves_can_agree_at_the_end_and_disagree_throughout(self) -> None:
        """Why tracking error is the headline rather than total return."""
        model = flat(14)
        noisy = dict(model)
        for i, day in enumerate(sorted(noisy)[1:-1], start=1):
            noisy[day] = model[day] + (5000.0 if i % 2 else -5000.0)
        found = compare_curves(noisy, model)
        assert found.gap == pytest.approx(0.0, abs=1e-9)
        assert found.tracking_error > 0.01

    def test_evenings_only_the_model_traded_are_counted(self) -> None:
        """Half were missed, and the gap that left was blamed on the backtest."""
        days = [date(2026, 9, 1) + timedelta(days=n) for n in range(24)]
        model = {day: 100.0 + n for n, day in enumerate(days)}
        paper = {day: 100.0 + 2 * n for n, day in enumerate(days) if n % 2 == 0}
        report = compare_curves(paper, model)
        assert report.missed == 11
        told = format_report(report)
        assert "evenings missed   : 11" in told
        assert "pessimistic" not in told

    def test_the_worst_session_is_named(self) -> None:
        """A level shift from one session onward, so exactly one return differs
        and the reported session is unambiguous. Depressing a single point
        instead would produce two large differences — the drop and the rebound —
        and the rebound is the larger of them, which is correct and is not what
        a reader means by "the worst session"."""
        model = flat(14)
        days = sorted(model)
        bad = days[7]
        paper = {d: (v * 0.9 if d >= bad else v) for d, v in model.items()}
        found = compare_curves(paper, model)
        assert found.worst_session == bad
        assert found.worst_gap < 0

    def test_a_zero_start_is_refused(self) -> None:
        found = compare_curves(curve([0.0] * 12), flat(12))
        assert not found.measurable
        assert "zero" in found.reason


class TestPaperStatus:
    """Whether the cycle is running — the question no screen could answer."""

    def store(self, cycles: int = 0, strategy: str = "CrossSectionalMomentum"):
        store = PaperStateStore(Path(tempfile.mkdtemp()))
        for i in range(cycles):
            store.append_equity(
                START + timedelta(days=i),
                Decimal(1_000_000 + i * 900),
                Decimal(50_000),
                Decimal(120 + i),
                strategy=strategy,
                parameters={"lookback_bars": 60},
            )
        return store

    def test_nothing_run_is_not_started(self) -> None:
        """Distinct from a cycle that ran and did nothing."""
        found = paper_status_of(self.store(0))
        assert not found.started
        assert found.cycles == 0
        assert found.last_session is None

    def test_a_running_clock_reports_its_progress(self) -> None:
        found = paper_status_of(self.store(12))
        assert found.started
        assert found.cycles == 12
        assert found.sessions_required == 30
        assert found.first_session == START.isoformat()

    def test_the_strategy_comes_from_the_log(self) -> None:
        assert paper_status_of(self.store(12)).strategies == ["CrossSectionalMomentum"]

    def test_a_changed_strategy_mid_run_is_visible(self) -> None:
        """Two experiments, not one — and the curve should not be read as one."""
        store = self.store(6)
        for i in range(6, 12):
            store.append_equity(
                START + timedelta(days=i),
                Decimal(1_000_000),
                Decimal(0),
                Decimal(0),
                strategy="MeanReversion",
                parameters={"lookback_bars": 5},
            )
        assert len(paper_status_of(store).strategies) == 2

    def test_days_since_last_is_reported(self) -> None:
        """The number that says a scheduler stopped firing."""
        found = paper_status_of(self.store(3))
        assert found.days_since_last is not None
        assert found.days_since_last > 0

    def test_drift_is_refused_below_the_minimum(self) -> None:
        found = paper_status_of(self.store(3))
        assert found.drift_reason
        assert str(MIN_SESSIONS) in found.drift_reason

    def test_drift_becomes_computable_with_enough_cycles(self) -> None:
        assert paper_status_of(self.store(MIN_SESSIONS)).drift_reason == ""

    def test_cycles_without_a_spec_cannot_be_compared(self) -> None:
        """A drift number against guessed parameters is a different strategy."""
        found = paper_status_of(self.store(MIN_SESSIONS, strategy=""))
        assert "no strategy spec" in found.drift_reason


class TestRebuildingTheStrategyFromTheLog:
    """A drift number is only a comparison if both sides ran the same strategy.

    Each cycle writes its full spec beside its equity for exactly this. The
    failure to guard against is not a crash -- it is a rebuild that quietly
    falls back to today's defaults and reports the difference between two
    strategies as a property of one.
    """

    @staticmethod
    def _log(tmp_path: Path, rows: list[dict]) -> PaperStateStore:
        import json

        store = PaperStateStore(tmp_path)
        tmp_path.mkdir(parents=True, exist_ok=True)
        with (tmp_path / "paper_equity.ndjson").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        return store

    @staticmethod
    def _row(session: str, equity: str, **spec_over: object) -> dict:
        spec = {
            "lookback_bars": 60,
            "skip_bars": 5,
            "top_fraction": "0.3",
            "long_only": True,
            "gross": "0.9",
            "max_position": "0.10",
        }
        spec.update(spec_over)
        return {
            "at": f"{session}T12:00:00+00:00",
            "session": session,
            "equity": equity,
            "cash": "1000.00",
            "fees_paid": "10.00",
            "strategy": "xs_momentum",
            "parameters": spec,
        }

    def test_the_spec_is_read_back_verbatim(self, tmp_path) -> None:
        from apps.cli.drift import current_experiment, strategy_from

        store = self._log(tmp_path, [self._row("2026-08-03", "1000000.00")])
        rebuilt = strategy_from(current_experiment(store)[0])
        assert rebuilt.lookback_bars == 60
        assert rebuilt.skip_bars == 5
        # The two that size the book. A rebuild taking the class defaults here
        # would hold 11.25% positions against a 10% book and call the gap
        # execution.
        assert rebuilt.gross == Decimal("0.9")
        assert rebuilt.spec.max_position == Decimal("0.10")

    def test_a_spec_change_measures_the_newest_run(self, tmp_path) -> None:
        """Refusing the whole log would have switched this metric off for good.

        The cycles on disk predate `gross` and `max_position` being recorded,
        so the first cycle after that fix puts a second spec in the log. If a
        second spec meant "unmeasurable", the commit that made drift correct
        would have made it permanently unavailable.
        """
        from apps.cli.drift import current_experiment

        store = self._log(
            tmp_path,
            [
                self._row("2026-08-03", "1000000.00", lookback_bars=60),
                self._row("2026-08-04", "1001000.00", lookback_bars=120),
                self._row("2026-08-05", "1002000.00", lookback_bars=120),
            ],
        )
        spec, sessions, excluded = current_experiment(store)
        assert spec["lookback_bars"] == 120
        assert sessions == {date(2026, 8, 4), date(2026, 8, 5)}
        assert excluded == 1

    def test_one_unbroken_run_excludes_nothing(self, tmp_path) -> None:
        from apps.cli.drift import current_experiment

        store = self._log(
            tmp_path,
            [self._row("2026-08-03", "1000000.00"), self._row("2026-08-04", "1001000.00")],
        )
        _spec, sessions, excluded = current_experiment(store)
        assert len(sessions) == 2
        assert excluded == 0

    def test_only_the_trailing_run_counts_even_if_the_spec_returns(self, tmp_path) -> None:
        """A spec that comes back after a change does not rejoin the earlier
        cycles to it: the sessions in between were a different book."""
        from apps.cli.drift import current_experiment

        store = self._log(
            tmp_path,
            [
                self._row("2026-08-03", "1000000.00", lookback_bars=60),
                self._row("2026-08-04", "1001000.00", lookback_bars=120),
                self._row("2026-08-05", "1002000.00", lookback_bars=60),
            ],
        )
        _spec, sessions, excluded = current_experiment(store)
        assert sessions == {date(2026, 8, 5)}
        assert excluded == 2

    def test_a_log_with_no_spec_is_refused(self, tmp_path) -> None:
        from apps.cli.drift import SpecMismatchError
        from apps.cli.drift import current_experiment as recorded_spec

        store = self._log(
            tmp_path,
            [{"at": "x", "session": "2026-08-03", "equity": "1000000.00"}],
        )
        with pytest.raises(SpecMismatchError, match="nothing to rebuild"):
            recorded_spec(store)

    def test_an_incomplete_spec_is_named_not_defaulted(self, tmp_path) -> None:
        """Cycles predating the sizing fields ran under the uncapped weighting.

        Rebuilding them at the defaults would compare a book that was
        rejecting nearly every order against a model that never had the
        problem, and report the difference as drift.
        """
        from apps.cli.drift import SpecMismatchError, current_experiment, strategy_from

        row = self._row("2026-08-03", "1000000.00")
        del row["parameters"]["gross"]
        del row["parameters"]["max_position"]
        store = self._log(tmp_path, [row])
        with pytest.raises(SpecMismatchError, match="gross"):
            strategy_from(current_experiment(store)[0])

    def test_an_unknown_strategy_is_refused(self, tmp_path) -> None:
        from apps.cli.drift import SpecMismatchError, current_experiment, strategy_from

        row = self._row("2026-08-03", "1000000.00")
        row["strategy"] = "something_else"
        store = self._log(tmp_path, [row])
        with pytest.raises(SpecMismatchError, match="no rebuild is defined"):
            strategy_from(current_experiment(store)[0])


class TestTheCurveReadFromTheLog:
    def test_equity_is_read_as_a_number_per_session(self, tmp_path) -> None:
        from apps.cli.drift import paper_curve

        store = TestRebuildingTheStrategyFromTheLog._log(
            tmp_path,
            [
                TestRebuildingTheStrategyFromTheLog._row("2026-08-03", "1000000.00"),
                TestRebuildingTheStrategyFromTheLog._row("2026-08-04", "1002500.50"),
            ],
        )
        assert paper_curve(store) == {
            date(2026, 8, 3): 1_000_000.0,
            date(2026, 8, 4): 1_002_500.50,
        }

    def test_a_malformed_row_is_skipped_not_guessed(self, tmp_path) -> None:
        """One lost session costs a point of overlap; an invented one corrupts
        every comparison after it."""
        from apps.cli.drift import paper_curve

        good = TestRebuildingTheStrategyFromTheLog._row("2026-08-03", "1000000.00")
        bad = TestRebuildingTheStrategyFromTheLog._row("not-a-date", "1002500.00")
        store = TestRebuildingTheStrategyFromTheLog._log(tmp_path, [good, bad])
        assert list(paper_curve(store)) == [date(2026, 8, 3)]


class TestMeasureDriftReportsWhyNot:
    def test_an_empty_log_says_so(self, tmp_path) -> None:
        from apps.cli.drift import measure_drift

        found = measure_drift(PaperStateStore(tmp_path))
        assert not found.measurable
        assert "no paper cycles" in found.reason

    def test_an_unmeasurable_report_carries_no_numbers(self, tmp_path) -> None:
        """`measurable` is the field to read. A tracking error of zero on an
        unmeasured report is not agreement -- nothing looked."""
        from apps.cli.drift import measure_drift

        found = measure_drift(PaperStateStore(tmp_path))
        assert found.tracking_error == 0.0
        assert found.reason


class TestTheDriftEndpoint:
    """Its own route because it runs a backtest, and cached on the log."""

    @staticmethod
    def _client(state_dir: Path):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from apps.api.drift import build_drift_router, forget_drift

        forget_drift()
        app = FastAPI()
        app.include_router(build_drift_router(state_dir))
        return TestClient(app)

    def test_an_empty_log_reports_why_not_a_zero(self, tmp_path) -> None:
        """A tracking error of zero would read as the curves agreeing. They
        were never compared."""
        body = self._client(tmp_path).get("/paper/drift").json()
        assert body["measurable"] is False
        assert body["reason"]
        assert body["tracking_error"] is None
        assert body["sessions_required"] == MIN_SESSIONS

    def test_the_result_is_cached_against_the_cycle_log(self, tmp_path, monkeypatch) -> None:
        """The console must not pay for a backtest twice for one log."""
        import apps.cli.drift as drift_module
        from quant.math.metrics.drift import DriftReport

        calls = {"n": 0}

        def counted(*_args: object, **_kwargs: object) -> DriftReport:
            calls["n"] += 1
            return DriftReport(sessions=0, reason="stub")

        monkeypatch.setattr(drift_module, "measure_drift", counted)
        client = self._client(tmp_path)
        client.get("/paper/drift")
        client.get("/paper/drift")
        assert calls["n"] == 1
