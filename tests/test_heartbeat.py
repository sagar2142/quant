"""Is a missed evening noticed, by something other than the evening run?"""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import ClassVar

import pytest

from apps.cli import heartbeat
from apps.cli.heartbeat import overdue
from apps.cli.readiness import M9_SESSIONS, _run, continuity_check
from core.calendars import IST
from engine.accounting import Portfolio
from trading.paper.state import PaperState, PaperStateStore

#: A Wednesday, after the evening run is due.
NOW = datetime(2026, 9, 2, 22, 45, tzinfo=IST)
TODAY = date(2026, 9, 2)
YESTERDAY = date(2026, 9, 1)


@pytest.fixture
def paper(tmp_path):
    def at(session: date | None, halt: str = "") -> PaperStateStore:
        store = PaperStateStore(tmp_path)
        state = PaperState("t", Portfolio(cash=Decimal(1)), peak_equity=Decimal(1))
        state.last_session = session
        if halt:
            state.halted, state.halt_reason = True, halt
        store.save(state)
        return store

    return at


class TestOverdue:
    def test_a_good_night_says_nothing(self, paper):
        assert overdue(TODAY, paper(TODAY), NOW) == []

    def test_missing_prices_are_named_with_their_date(self, paper):
        late = overdue(YESTERDAY, paper(YESTERDAY), NOW)
        assert len(late) == 2
        assert "2026-09-01" in late[0]
        assert "2026-09-02" in late[0]

    def test_prices_without_a_paper_cycle_are_still_a_missed_night(self, paper):
        assert [line for line in overdue(TODAY, paper(YESTERDAY), NOW) if "paper" in line]

    def test_nothing_is_late_before_it_is_published(self, paper):
        assert overdue(YESTERDAY, paper(YESTERDAY), NOW.replace(hour=16)) == []

    def test_a_halt_is_reported_as_the_cause(self, paper):
        assert overdue(TODAY, paper(YESTERDAY, "3 breaks"), NOW) == [
            "paper trading is halted: 3 breaks"
        ]

    def test_an_empty_lake_and_no_account_are_both_said(self, tmp_path):
        assert len(overdue(None, PaperStateStore(tmp_path / "none"), NOW)) == 2

    def test_a_damaged_account_is_not_a_crash(self, tmp_path):
        store = PaperStateStore(tmp_path)
        store.state_path.write_text("{", encoding="utf-8")
        assert "cannot be read" in overdue(TODAY, store, NOW)[0]


def test_the_exit_code_is_the_answer(paper, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(heartbeat, "utc_now", lambda: NOW)
    paper(TODAY)
    for held, code in (([TODAY], 0), ([YESTERDAY], 1)):
        monkeypatch.setattr(heartbeat, "held_sessions", lambda *_a, _held=held: _held)
        assert heartbeat.run(["--state-dir", str(tmp_path)]) == code
    assert "catch up" in capsys.readouterr().out


class TestSixWeeksWithoutAGap:
    HELD: ClassVar[list[date]] = [date(2026, 1, 1) + timedelta(days=n) for n in range(80)]

    def test_enough_cycles_with_gaps_is_not_continuous(self):
        """Every other session: forty cycles, and it read 40/30 PASS."""
        check = continuity_check(set(self.HELD[::2]), self.HELD)
        assert not check.passed
        assert "15 of the last 30" in check.detail

    def test_six_unbroken_weeks_pass_whatever_came_before(self):
        assert continuity_check(set(self.HELD[-M9_SESSIONS:]), self.HELD).passed

    def test_one_missed_session_fails(self):
        assert not continuity_check(
            set(self.HELD[-M9_SESSIONS:]) - {self.HELD[-5]}, self.HELD
        ).passed

    def test_a_short_lake_cannot_vouch_for_six_weeks(self):
        check = continuity_check(set(self.HELD[:10]), self.HELD[:10])
        assert not check.passed
        assert "only 10" in check.detail


class TestTheChecklistReadsItsTools:
    """It ended in a traceback, having printed nothing, on one tool's banner."""

    @staticmethod
    def tool(code: str) -> tuple[bool, str]:
        return _run([sys.executable, "-c", code])

    def test_output_that_is_not_in_the_console_code_page(self):
        ok, detail = self.tool("import sys; sys.stdout.buffer.write(b'\\x90\\x81 5 kept')")
        assert ok
        assert detail.endswith("5 kept")

    def test_a_tool_that_says_nothing(self):
        assert self.tool("raise SystemExit(3)") == (False, "(no output)")
