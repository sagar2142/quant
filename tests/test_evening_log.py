"""Can the console say what the evening runs did, and whether anything is late?"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from apps.api.evening import evening, feed_states
from core.calendars import IST
from data.store.holidays import HolidayStore
from ops.evening_log import parse_runs, read_runs
from ops.task_schedule import _read, task_state

GOOD = """
2026-12-24 19:15:02  start   evening run
2026-12-24 19:15:05  start   ingest
        2026-12-24 is a date inside a command's own output
2026-12-24 19:20:00  ok      ingest complete
2026-12-24 19:20:00  start   simulation cycle
2026-12-24 19:21:00  ok      cycle complete
2026-12-24 19:21:00  start   drift vs backtest
2026-12-24 19:22:00  ok      drift recorded
2026-12-24 19:22:00  start   monthly book
2026-12-24 19:23:00  WARN    monthly book exit 1
2026-12-24 19:23:00  ok      monthly book
"""

FAILED = """
2026-12-25 21:15:57  start   evening run
2026-12-25 21:16:06  WARN    on battery
2026-12-25 21:16:06  start   ingest
2026-12-25 21:25:04  FAILED  ingest exit 1 -- a due feed went unfetched
"""

ASLEEP = """
2026-12-26 19:15:00  start   evening run
2026-12-26 19:15:03  start   ingest
"""


def runs(*parts: str):
    return parse_runs("".join(parts).splitlines())


class TestReadingTheLog:
    def test_a_good_run_reads_as_one_run_with_its_steps(self):
        (run,) = runs(GOOD)
        assert run.outcome == "ok"
        assert [step.name for step in run.steps] == [
            "ingest",
            "simulation cycle",
            "drift vs backtest",
            "monthly book",
        ]
        assert run.warnings == ["monthly book exit 1"]

    def test_the_line_that_ended_a_run_is_kept(self):
        run = runs(FAILED)[0]
        assert run.outcome == "failed"
        assert "due feed went unfetched" in run.problem

    def test_a_run_that_stops_mid_sentence_is_unfinished_not_failed(self):
        """The laptop slept. Nothing refused anything, and the fix is different."""
        run = runs(ASLEEP)[0]
        assert run.outcome == "unfinished"
        assert run.problem == ""

    def test_an_ingest_without_a_cycle_is_not_a_finished_evening(self):
        (run,) = runs(GOOD.split("2026-12-24 19:20:00  start", maxsplit=1)[0])
        assert run.outcome == "unfinished"

    def test_a_halt_outranks_everything_after_it(self):
        halted = GOOD.replace("ok      cycle complete", "HALTED  reconciliation break")
        assert runs(halted)[0].outcome == "halted"

    def test_a_retry_that_found_another_run_going_is_not_a_run(self):
        assert runs("2026-12-24 20:30:00  skipped another run is in progress\n") == []

    def test_logs_from_before_runs_were_announced_still_split(self):
        old = GOOD.replace("2026-12-24 19:15:02  start   evening run\n", "")
        found = runs(old, old.replace("2026-12-24", "2026-12-25"))
        assert [r.started.date() for r in found] == [date(2026, 12, 24), date(2026, 12, 25)]
        assert {r.kind for r in found} == {"run"}

    def test_the_newest_comes_first_and_the_list_is_bounded(self, tmp_path):
        log = tmp_path / "daily.log"
        log.write_text(GOOD + FAILED + ASLEEP, encoding="utf-8")
        found = read_runs(log, limit=2)
        assert [r.outcome for r in found] == ["unfinished", "failed"]

    def test_no_log_is_no_runs(self, tmp_path):
        assert read_runs(tmp_path / "absent.log") == []


class TestWhenItRunsNext:
    def test_a_time_is_read_as_one(self):
        state = _read("2026-12-28T13:45:00+00:00")
        assert state.installed is True
        assert state.next_run == datetime(2026, 12, 28, 19, 15, tzinfo=IST)

    def test_not_registered_differs_from_not_answered(self):
        """One is a job to install, the other a machine that cannot be asked."""
        assert _read("none").installed is False
        assert _read("").installed is None

    def test_registered_with_no_start_to_come(self):
        state = _read("idle")
        assert (state.installed, state.next_run) == (True, None)

    def test_a_task_name_cannot_carry_a_command(self):
        with pytest.raises(ValueError, match="not a task name"):
            task_state("x'; Remove-Item *; '")


class TestWhatEachFeedHolds:
    @pytest.fixture
    def held(self, monkeypatch):
        def put(newest: date):
            days = [newest - timedelta(days=i) for i in range(3)]
            monkeypatch.setattr("apps.api.evening.held_sessions", lambda *_: days)

        return put

    #: The Saturday after a Friday holiday.
    NOW = datetime(2026, 12, 26, 14, 0, tzinfo=IST)

    def test_a_holiday_is_not_a_missing_session(self, tmp_path, held):
        HolidayStore(tmp_path).write(frozenset({date(2026, 12, 25)}))
        held(date(2026, 12, 24))
        assert {f.state for f in feed_states(tmp_path, self.NOW)} == {"current"}

    def test_without_a_holiday_list_the_day_counts(self, tmp_path, held):
        held(date(2026, 12, 24))
        prices = feed_states(tmp_path, self.NOW)[0]
        assert (prices.state, prices.behind) == ("behind", 1)

    def test_missing_sessions_are_trading_days_only(self, tmp_path, held):
        """Thursday to the Friday after next, with two weekends inside it."""
        held(date(2026, 12, 10))
        prices = feed_states(tmp_path, self.NOW)[0]
        assert prices.behind == 11

    def test_an_empty_feed_is_not_current(self, tmp_path, monkeypatch):
        monkeypatch.setattr("apps.api.evening.held_sessions", lambda *_: [])
        assert {f.state for f in feed_states(tmp_path, self.NOW)} == {"empty"}


class TestARunStillGoing:
    def log(self, tmp_path):
        path = tmp_path / "daily.log"
        path.write_text(ASLEEP, encoding="utf-8")
        last = parse_runs(ASLEEP.splitlines())[0].last_line
        return path, last

    def test_a_log_written_a_minute_ago_is_running(self, tmp_path):
        path, last = self.log(tmp_path)
        found = evening(path, tmp_path, tmp_path, last + timedelta(minutes=1))
        assert found.runs[0].outcome == "running"

    def test_a_log_silent_for_an_hour_is_not(self, tmp_path):
        path, last = self.log(tmp_path)
        found = evening(path, tmp_path, tmp_path, last + timedelta(hours=1))
        assert found.runs[0].outcome == "unfinished"
