"""Is a day the exchange is shut told apart from an evening that was missed?

It was not. On 2026-12-25 the evening run failed twice waiting for files that
do not exist, and the overdue notice asked for the job to be started again.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal

import httpx
import pytest

from apps.cli import daily, heartbeat
from apps.cli.daily import Outcome
from apps.cli.ingest_holidays import expected_sessions, refresh
from core.calendars import IST
from core.clock import UTC
from data.feeds.nse_holidays import MOST_IN_A_YEAR, HolidayFormatError, parse_holidays
from data.store.holidays import HolidayStore
from engine.accounting import Portfolio
from trading.paper.state import PaperState, PaperStateStore

CHRISTMAS = date(2026, 12, 25)
EVE = date(2026, 12, 24)
#: The Monday after.
MONDAY = date(2026, 12, 28)


def reply(*days: str) -> bytes:
    return json.dumps({"CM": [{"tradingDate": d, "description": "x"} for d in days]}).encode()


def evening(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 21, 15, tzinfo=IST).astimezone(UTC)


class TestTheList:
    def test_nse_dates_are_read(self):
        assert parse_holidays(reply("25-Dec-2026", "26-Jan-2026")) == {
            CHRISTMAS,
            date(2026, 1, 26),
        }

    @pytest.mark.parametrize(
        "payload",
        [
            b"<!DOCTYPE html><html></html>",
            b"{}",
            b"[]",
            b'{"CM": null}',
            reply(),
            reply("2026-12-25"),
            reply(*(f"{d:02d}-{m}-2026" for m in ("Jan", "Feb") for d in range(1, 17))),
        ],
    )
    def test_anything_else_is_refused(self, payload):
        """The last is a list too long to be true. Believed, it would silence
        the notice on evenings that really were missed."""
        assert MOST_IN_A_YEAR < 32
        with pytest.raises(HolidayFormatError):
            parse_holidays(payload)


class TestKeepingIt:
    def test_a_new_list_replaces_its_own_year_only(self, tmp_path):
        store = HolidayStore(tmp_path)
        store.write(frozenset({date(2025, 12, 25), date(2026, 3, 3)}))
        store.write(frozenset({CHRISTMAS}))
        assert store.days() == {date(2025, 12, 25), CHRISTMAS}

    def test_no_list_or_a_damaged_one_expects_every_weekday(self, tmp_path):
        assert expected_sessions(tmp_path).is_session(CHRISTMAS)
        store = HolidayStore(tmp_path)
        store.write(frozenset({CHRISTMAS}))
        assert not expected_sessions(tmp_path).is_session(CHRISTMAS)
        store.path.write_text("{", encoding="utf-8")
        assert expected_sessions(tmp_path).is_session(CHRISTMAS)

    def test_a_refusal_keeps_the_list_already_held(self, tmp_path, capsys):
        HolidayStore(tmp_path).write(frozenset({CHRISTMAS}))
        for answer in (httpx.Response(403), httpx.Response(200, content=b"<html>")):
            client = httpx.Client(transport=httpx.MockTransport(lambda _r, a=answer: a))
            assert refresh(tmp_path, client) is False
        assert HolidayStore(tmp_path).days() == {CHRISTMAS}
        assert "not updated" in capsys.readouterr().out

    def test_an_answer_is_kept(self, tmp_path):
        answer = httpx.Response(200, content=reply("25-Dec-2026"))
        assert refresh(tmp_path, httpx.Client(transport=httpx.MockTransport(lambda _: answer)))
        assert HolidayStore(tmp_path).days() == {CHRISTMAS}


class TestTheEveningOfAHoliday:
    @pytest.fixture
    def night(self, monkeypatch, tmp_path):
        """Run the ingest on an evening, everything up to Christmas Eve held."""
        HolidayStore(tmp_path).write(frozenset({CHRISTMAS}))
        asked: list[tuple[date, date]] = []

        def nothing_served(plan, _lake, _pause):
            if plan.due:
                asked.append((plan.start, plan.end))
            return Outcome(plan, unavailable=1)

        monkeypatch.setattr(daily, "held_sessions", lambda *_: [EVE])
        monkeypatch.setattr(daily, "run_plan", nothing_served)
        monkeypatch.setattr(daily, "_run_cadenced", lambda *_: None)
        monkeypatch.setattr(daily.ingest_holidays, "refresh", lambda _lake: True)

        def run(day: date) -> tuple[int, list[tuple[date, date]]]:
            monkeypatch.setattr(daily, "utc_now", lambda: evening(day))
            return daily.run(["--lake", str(tmp_path)]), asked

        return run

    def test_nothing_is_due_and_nothing_failed(self, night):
        assert night(CHRISTMAS) == (0, [])

    def test_the_next_evening_still_asks_for_the_holiday(self, night):
        """NSE does trade on some listed days. If it had, this finds it. And a
        real session that is not served is a failure, as before."""
        code, asked = night(MONDAY)
        assert code == 1
        assert set(asked) == {(CHRISTMAS, MONDAY)}


def test_the_notice_stays_quiet_on_a_holiday_and_not_after_it(tmp_path):
    HolidayStore(tmp_path).write(frozenset({CHRISTMAS}))
    store = PaperStateStore(tmp_path)
    state = PaperState("t", Portfolio(cash=Decimal(1)), peak_equity=Decimal(1))
    state.last_session = EVE
    store.save(state)
    calendar = expected_sessions(tmp_path)
    assert heartbeat.overdue(EVE, store, evening(CHRISTMAS), calendar) == []
    assert len(heartbeat.overdue(EVE, store, evening(MONDAY), calendar)) == 2
