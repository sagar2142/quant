"""NSE's delivered quantities, from the file to the factor (§6)."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import httpx
import polars as pl
import pytest

from apps.cli import daily
from apps.cli.daily import LATE_EXIT, Outcome
from apps.cli.ingest_delivery import GIVE_UP_AFTER, RETRY_WAITS, fetch_range
from core.clock import UTC, utc_now
from data.feeds.nse_delivery import DeliveryFormatError, nse_delivery_url, parse_delivery
from data.store.delivery import DeliveryStore
from ops.schedule import Plan, feed_named
from quant.research.delivery import attach_delivery
from quant.research.expressions import signal_expression
from quant.research.factors import Factor

DAY = date(2026, 9, 1)
HEADER = "SYMBOL, SERIES, DATE1, CLOSE_PRICE, TTL_TRD_QNTY, DELIV_QTY, DELIV_PER"


def report(day: date = DAY, *rows: str) -> bytes:
    stamp = day.strftime("%d-%b-%Y")
    lines = rows or ("AAA, EQ, {d}, 10.00, 1000, 400, 40.00",)
    return "\n".join([HEADER, *(r.format(d=stamp) for r in lines)]).encode()


class TestTheFile:
    def test_quantities_are_read_through_the_padding(self):
        """Every comma is followed by a space, in the header and in the rows."""
        frame = parse_delivery(report(), DAY)
        assert frame.select("symbol", "traded_quantity", "delivered_quantity").rows() == [
            ("AAA", 1000.0, 400.0)
        ]

    def test_none_reported_is_not_none_delivered(self):
        rows = ("AAA, EQ, {d}, 10, 1000, -, -", "BBB, BE, {d}, 10, 50, 50, 100")
        assert parse_delivery(report(DAY, *rows), DAY).is_empty()

    @pytest.mark.parametrize("payload", [b"<!DOCTYPE html><html>", b"A,B\n1,2", b""])
    def test_anything_else_is_refused(self, payload):
        with pytest.raises(DeliveryFormatError):
            parse_delivery(payload, DAY)

    def test_another_day_is_refused(self):
        """Written under the day asked for, it would be tomorrow's news."""
        with pytest.raises(DeliveryFormatError, match="is for"):
            parse_delivery(report(DAY + timedelta(days=1)), DAY)


class TestTheStore:
    def test_nothing_is_readable_before_it_was_published(self, tmp_path):
        store = DeliveryStore(tmp_path)
        store.write_session(DAY, parse_delivery(report(), DAY))
        assert store.sessions() == [DAY]
        assert store.view(as_of=datetime(2026, 9, 1, 13, tzinfo=UTC)).is_empty()
        assert store.view(as_of=datetime(2026, 9, 1, 15, tzinfo=UTC)).height == 1

    def test_an_empty_store_has_the_columns(self, tmp_path):
        assert "symbol" in DeliveryStore(tmp_path).view(as_of=utc_now()).columns


class TestIngest:
    def fetch(self, tmp_path, answer, days: int = 1) -> tuple[tuple[int, int], int]:
        asked = []

        def handler(request: httpx.Request) -> httpx.Response:
            asked.append(str(request.url))
            return answer(request)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        end = DAY + timedelta(days=days - 1)
        return fetch_range(DeliveryStore(tmp_path), DAY, end, 0.0, client), len(asked)

    def test_a_session_is_fetched_once(self, tmp_path):
        good = lambda _r: httpx.Response(200, content=report())  # noqa: E731
        assert self.fetch(tmp_path, good) == ((1, 0), 1)
        assert self.fetch(tmp_path, good) == ((0, 0), 0)

    def test_a_missing_file_is_counted_and_passed_over(self, tmp_path):
        found, asked = self.fetch(tmp_path, lambda _r: httpx.Response(404), days=30)
        assert found == (0, asked)
        assert asked > GIVE_UP_AFTER

    def test_an_exchange_saying_no_is_not_asked_a_thousand_times(self, tmp_path):
        asked = []

        def refuse(request: httpx.Request) -> httpx.Response:
            asked.append(request)
            return httpx.Response(403)

        with pytest.raises(ConnectionError, match="in a row"):
            self.fetch(tmp_path, refuse, days=60)
        assert len(asked) == GIVE_UP_AFTER

    def test_a_network_that_comes_back_loses_no_session(self, tmp_path, monkeypatch):
        waited: list[float] = []
        monkeypatch.setattr("apps.cli.ingest_delivery.time.sleep", waited.append)
        asked = []

        def answer(request: httpx.Request) -> httpx.Response:
            asked.append(request)
            if len(asked) <= 2:
                raise httpx.ConnectError("getaddrinfo failed")
            return httpx.Response(200, content=report(DAY))

        self.fetch(tmp_path, answer, days=1)
        assert DeliveryStore(tmp_path).sessions() == [DAY]
        assert [w for w in waited if w] == list(RETRY_WAITS[:2])

    def test_a_holiday_is_not_filled_with_the_day_before(self, tmp_path):
        """What NSE does on one: the previous session's file, with a 200."""
        stale = lambda _r: httpx.Response(200, content=report(DAY - timedelta(days=1)))  # noqa: E731
        assert self.fetch(tmp_path, stale, days=30)[0][0] == 0
        assert DeliveryStore(tmp_path).sessions() == []

    def test_the_address_carries_the_day(self):
        assert nse_delivery_url(DAY).endswith("sec_bhavdata_full_01092026.csv")


class TestTheEveningRun:
    def run(self, monkeypatch, tmp_path, name: str) -> int:
        def failed(plan, _lake, _pause):
            return Outcome(plan, error="refused")

        due = Plan(feed_named(name), DAY, DAY, 0, "behind")
        monkeypatch.setattr(daily, "plan_feed", lambda *_a, **_k: due)
        monkeypatch.setattr(daily, "run_plan", failed)
        monkeypatch.setattr(daily, "_run_cadenced", lambda *_: None)
        monkeypatch.setattr(daily.ingest_holidays, "refresh", lambda _lake: True)
        return daily.run(["--only", name, "--lake", str(tmp_path)])

    @pytest.mark.parametrize("name", ["bse", "fo", "indices", "delivery"])
    def test_a_late_file_does_not_hold_up_the_paper_cycle(self, monkeypatch, tmp_path, name):
        """The cycle reads NSE's prices and none of these. NSE posting a futures
        file late cost the account the evening of 29 December 2026."""
        assert self.run(monkeypatch, tmp_path, name) == LATE_EXIT

    def test_prices_still_do(self, monkeypatch, tmp_path):
        assert self.run(monkeypatch, tmp_path, "nse") == 1


class TestTheFactor:
    def test_it_is_a_change_in_the_companys_own_share(self, tmp_path):
        """Seventy sessions at forty percent, the last five at ninety."""
        store = DeliveryStore(tmp_path)
        start = datetime(2026, 1, 1, 10, tzinfo=UTC)
        days = [start + timedelta(days=n) for n in range(70)]
        for n, at in enumerate(days):
            taken = 900 if n >= 65 else 400
            row = f"AAA, EQ, {{d}}, 10, 1000, {taken}, 0"
            store.write_session(at.date(), parse_delivery(report(at.date(), row), at.date()))
        panel = pl.DataFrame({"symbol": "AAA", "event_time": days})
        scored = attach_delivery(panel, tmp_path).with_columns(
            signal_expression(Factor.DELIVERY_SHIFT).alias("s")
        )
        # 0.9 against (55 x 0.4 + 5 x 0.9) / 60.
        assert scored["s"][-1] == pytest.approx(0.9 - 26.5 / 60)
        assert scored["s"][64] == pytest.approx(0.0)
        assert scored["s"][:59].null_count() == 59

    def test_a_day_without_a_report_has_no_signal(self, tmp_path):
        panel = pl.DataFrame({"symbol": ["AAA"], "event_time": [datetime(2019, 1, 1, tzinfo=UTC)]})
        assert attach_delivery(panel, tmp_path)["delivered_quantity"].to_list() == [None]
