"""One answer about splits serves a whole page, and a failure stays visible."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal

import polars as pl
import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

import apps.api.auth as auth_module
import core.config as config_module
from apps.api import security_routes
from apps.api.actions_source import FRESH_SECONDS, RETRY_SECONDS, ActionBook
from core.instruments import InstrumentId
from data.corpactions.actions import ActionType, CorporateAction

HISTORY = pl.DataFrame({"symbol": ["TCS"], "instrument_id": ["NSE:TCS"]})
SPLIT = CorporateAction(
    instrument_id=InstrumentId("NSE:TCS"),
    action_type=ActionType.SPLIT,
    ex_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    ratio=Decimal(2),
)


class Source:
    """Yahoo, with a switch to unplug it."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.up = True
        self.now = 0.0

    def fetch(self, _history: pl.DataFrame, symbols: list[str]):
        self.asked.extend(symbols)
        return {symbol: [SPLIT] for symbol in symbols} if self.up else {}


@pytest.fixture
def source() -> Source:
    return Source()


@pytest.fixture
def book(source: Source) -> ActionBook:
    return ActionBook(source.fetch, lambda: source.now)


def test_it_asks_once(source, book):
    for _ in range(3):
        assert book.load(HISTORY, ["TCS"]) == {"TCS": [SPLIT]}
    assert source.asked == ["TCS"]


def test_requests_that_arrive_together_share_one_answer():
    """The page sends three at once, which a plain dictionary would not help."""
    asked = []

    def slow(_history, symbols):
        asked.extend(symbols)
        time.sleep(0.05)
        return {symbol: [] for symbol in symbols}

    book = ActionBook(slow)
    with ThreadPoolExecutor(3) as pool:
        answers = list(pool.map(lambda _: book.load(HISTORY, ["TCS"]), range(3)))
    assert answers == [{"TCS": []}] * 3
    assert asked == ["TCS"]


def test_it_asks_again_when_the_answer_is_old(source, book):
    book.load(HISTORY, ["TCS"])
    source.now = FRESH_SECONDS
    book.load(HISTORY, ["TCS"])
    assert source.asked == ["TCS", "TCS"]


def test_a_failure_is_missing_from_the_result_not_empty(source, book):
    """An empty list says "no splits". Missing says nobody knows."""
    source.up = False
    assert book.load(HISTORY, ["TCS"]) == {}


def test_a_failure_is_retried_after_a_pause(source, book):
    source.up = False
    book.load(HISTORY, ["TCS"])
    book.load(HISTORY, ["TCS"])
    assert source.asked == ["TCS"]

    source.up, source.now = True, RETRY_SECONDS
    assert book.load(HISTORY, ["TCS"]) == {"TCS": [SPLIT]}


def test_an_old_answer_outlives_a_failure(source, book):
    book.load(HISTORY, ["TCS"])
    source.up, source.now = False, FRESH_SECONDS
    assert book.load(HISTORY, ["TCS"]) == {"TCS": [SPLIT]}


class TestThePageSaysSo:
    """Raw prices make a split look like a crash, so the reader is told."""

    @pytest.fixture
    def ask(self, monkeypatch):
        monkeypatch.setattr(auth_module, "settings", config_module.Settings(api_token=""))
        days = pl.datetime_range(
            datetime(2024, 1, 1, tzinfo=timezone.utc),
            datetime(2025, 6, 1, tzinfo=timezone.utc),
            "1d",
            eager=True,
            time_zone="UTC",
        )
        price = [100.0 + (i * 7 % 13) for i in range(len(days))]
        panel = pl.DataFrame({"event_time": days, "volume": [1000.0] * len(days)}).with_columns(
            pl.lit("TCS").alias("symbol"),
            pl.lit("NSE:TCS").alias("instrument_id"),
            *[pl.Series(column, price) for column in ("open", "high", "low", "close")],
        )
        monkeypatch.setattr(security_routes, "_panel", lambda _venue: panel)
        router = APIRouter()
        security_routes.register_security(router)
        app = FastAPI()
        app.include_router(router)

        def ask(actions):
            monkeypatch.setattr(security_routes, "load_actions", lambda _h, _s: actions)
            response = TestClient(app).get("/security/TCS")
            assert response.status_code == 200, response.text
            return response.json()

        return ask

    def test_known_to_have_none_counts_as_adjusted(self, ask):
        assert ask({"TCS": []})["adjusted"] is True

    def test_unknown_does_not(self, ask):
        assert ask({})["adjusted"] is False
