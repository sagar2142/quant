"""Prices as they move (§12.7).

What matters is what the reader does when things go badly: it must not hammer a
source that is failing, must not present old prices as new ones, and must stop
when nobody is looking.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.live_prices import (
    FORGET_AFTER,
    LONGEST_WAIT,
    MAX_SYMBOLS,
    OPEN_EVERY,
    SHUT_EVERY,
    LivePrices,
    build_live_prices_router,
)
from core.clock import utc_now
from data.feeds.quotes import Quote, QuoteFetchResult


class Source:
    """A price source whose answers and clock the test controls."""

    def __init__(self) -> None:
        self.prices: dict[str, Decimal] = {"TCS": Decimal(110), "INFY": Decimal(50)}
        self.down = False
        self.asked: list[tuple[str, ...]] = []
        self.now = 0.0
        self.phase = "open"
        self.behind = 5.0

    def fetch(self, symbols: tuple[str, ...]) -> QuoteFetchResult:
        self.asked.append(symbols)
        if self.down:
            return QuoteFetchResult({}, dict.fromkeys(symbols, "ConnectError: no route"))
        struck = utc_now() - timedelta(seconds=self.behind)
        found = {
            s: Quote(s, self.prices[s], struck, previous_close=Decimal(100))
            for s in symbols
            if s in self.prices
        }
        return QuoteFetchResult(found, {s: "no price" for s in symbols if s not in found})


@pytest.fixture
def source() -> Source:
    return Source()


@pytest.fixture
def live(source) -> LivePrices:
    return LivePrices(
        fetch=source.fetch,
        phase=lambda: source.phase,
        clock=lambda: source.now,
        background=False,
    )


class TestReading:
    def test_a_new_share_is_read_before_answering(self, live) -> None:
        found = live.read(("TCS",))
        assert found.prices["TCS"].price == 110
        assert found.prices["TCS"].change_pct == pytest.approx(0.10)
        assert found.prices["TCS"].age_seconds >= 5

    def test_five_windows_are_one_request(self, live, source) -> None:
        for _ in range(5):
            live.read(("TCS", "INFY"))
        assert len(source.asked) == 1

    def test_a_move_is_seen_after_the_next_refresh(self, live, source) -> None:
        live.read(("TCS",))
        source.prices["TCS"] = Decimal(120)
        assert live.refresh() is True
        assert live.read(("TCS",)).prices["TCS"].price == 120

    def test_a_late_answer_does_not_take_the_price_back(self, live, source) -> None:
        live.read(("TCS",))
        source.prices["TCS"], source.behind = Decimal(90), 40.0
        live.refresh()
        assert live.read(("TCS",)).prices["TCS"].price == 110

    def test_an_unknown_share_is_named_and_not_asked_for_at_every_read(self, live, source) -> None:
        assert live.read(("TCS", "NOPE")).missing == ["NOPE"]
        live.read(("TCS", "NOPE"))
        assert len(source.asked) == 1


class TestWhenTheSourceFails:
    def test_the_last_prices_stay_beside_the_reason(self, live, source) -> None:
        live.read(("TCS",))
        source.down = True
        live.refresh()
        found = live.read(("TCS",))
        assert found.prices["TCS"].price == 110
        assert "no route" in found.error

    def test_a_failure_is_not_a_share_that_does_not_exist(self, live, source) -> None:
        source.down = True
        assert live.read(("TCS",)).missing == []

    def test_it_is_asked_less_often_and_never_not_at_all(self, live, source) -> None:
        live.read(("TCS",))
        source.down = True
        waits = []
        for _ in range(12):
            live.refresh()
            waits.append(live.every)
        assert waits[0] > OPEN_EVERY
        assert waits[-1] == LONGEST_WAIT

    def test_one_good_answer_clears_it(self, live, source) -> None:
        source.down = True
        live.read(("TCS",))
        source.down = False
        live.refresh()
        assert live.every == OPEN_EVERY
        assert live.read(("TCS",)).error == ""


class TestStopping:
    def test_nobody_looking_means_nobody_asking(self, live, source) -> None:
        live.read(("TCS",))
        source.now = FORGET_AFTER + 1
        assert live.refresh() is False
        assert len(source.asked) == 1

    def test_a_forgotten_share_is_read_again_not_remembered(self, live, source) -> None:
        live.read(("TCS",))
        source.now = FORGET_AFTER + 1
        live.refresh()
        source.prices["TCS"] = Decimal(200)
        assert live.read(("TCS",)).prices["TCS"].price == 200

    def test_a_shut_exchange_is_asked_once_a_minute(self, live, source) -> None:
        source.phase = "closed"
        assert live.every == SHUT_EVERY


class TestTheRoute:
    @pytest.fixture
    def client(self, live) -> TestClient:
        app = FastAPI()
        app.include_router(build_live_prices_router(live))
        return TestClient(app)

    def test_it_answers_for_what_was_named(self, client) -> None:
        body = client.get("/live/prices?symbols=tcs, infy,TCS").json()
        assert sorted(body["prices"]) == ["INFY", "TCS"]
        assert body["phase"] == "open"

    @pytest.mark.parametrize("symbols", [",", ",".join(f"S{i}" for i in range(MAX_SYMBOLS + 1))])
    def test_none_or_too_many_is_refused(self, client, symbols) -> None:
        assert client.get(f"/live/prices?symbols={symbols}").status_code == 422
