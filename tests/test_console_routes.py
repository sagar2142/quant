"""The routes behind the console's paper, questions and readiness screens."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import date, datetime
from decimal import Decimal

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.paper_books import build_paper_books_router
from apps.api.questions import QuestionsResponse, questions
from apps.api.signoffs import build_signoffs_router
from apps.cli.paper_earnings import AgainstList, keep_against
from core.clock import UTC
from core.instruments import InstrumentId
from core.orders import Side
from engine.accounting import Portfolio
from ops import db
from ops.attestations import AttestationStore
from trading.paper.state import PaperState, PaperStateStore

ITEM = "kill-switch-tested-this-month"


def write_book(root, days: list[tuple[date, str]], name: str = "s") -> PaperStateStore:
    store = PaperStateStore(root)
    store.save(PaperState(name, Portfolio(cash=Decimal(1)), peak_equity=Decimal(1)))
    for number, (day, equity) in enumerate(days):
        store.append_equity(day, Decimal(equity), Decimal(0), Decimal(10 * number), strategy=name)
    return store


def client_for(router) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


class TestPaperBooks:
    @pytest.fixture
    def books(self, tmp_path):
        write_book(tmp_path, [(date(2026, 9, 1), "100"), (date(2026, 9, 2), "110")])
        write_book(tmp_path / "monthly", [(date(2026, 9, 1), "100"), (date(2026, 9, 2), "90")])
        return client_for(build_paper_books_router(tmp_path, pl.DataFrame()))

    def test_every_book_is_listed_with_its_own_figures(self, books):
        found = {b["book"]: b for b in books.get("/paper/books").json()["books"]}
        assert set(found) == {"main", "monthly"}
        assert found["main"]["growth"] == pytest.approx(0.1)
        assert found["monthly"]["last_change"] == -10.0

    def test_the_comparison_is_over_shared_sessions(self, books):
        body = books.get("/paper/books").json()
        assert body["shared_sessions"] == 2
        assert body["books"][1]["shared"]["worst_fall"] == pytest.approx(-0.1)

    def test_one_session_is_not_a_change_or_a_comparison(self, tmp_path):
        """A figure of zero would say it had been measured and was flat."""
        write_book(tmp_path, [(date(2026, 9, 1), "100")])
        write_book(tmp_path / "monthly", [(date(2026, 9, 1), "100")])
        body = client_for(build_paper_books_router(tmp_path)).get("/paper/books").json()
        for book in body["books"]:
            assert book["growth"] is None
            assert book["last_change"] is None
            assert book["shared"] is None

    def test_how_far_under_its_best_it_is(self, tmp_path):
        store = write_book(tmp_path, [(date(2026, 9, 1), "100"), (date(2026, 9, 2), "90")])
        state = store.restore()
        state.peak_equity = Decimal(100)
        store.save(state)
        (main,) = (
            client_for(build_paper_books_router(tmp_path, pl.DataFrame()))
            .get("/paper/books")
            .json()["books"]
        )
        assert main["below_best"] == pytest.approx(-0.1)
        assert main["refused"] is True

    def test_the_comparison_with_its_list_is_tonights_or_absent(self, tmp_path):
        store = write_book(tmp_path, [(date(2026, 9, 1), "100"), (date(2026, 9, 2), "110")])
        client = client_for(build_paper_books_router(tmp_path, pl.DataFrame()))

        def shown(session: date):
            keep_against(store, AgainstList(date(2026, 9, 1), session, 0.1, 0.04))
            return client.get("/paper/books").json()["books"][0]["against_list"]

        assert shown(date(2026, 9, 1)) is None
        assert shown(date(2026, 9, 2)) == {"since": "2026-09-01", "account": 0.1, "average": 0.04}

    def test_a_book_that_does_not_exist_is_refused(self, books):
        assert books.get("/paper/tax?book=weekly").status_code == 404

    @pytest.mark.parametrize("name", ["..", "../paper", "/etc", "monthly/../.."])
    def test_a_name_is_never_a_path(self, books, name):
        assert books.get("/paper/tax", params={"book": name}).status_code == 404

    def test_an_unreadable_book_reads_as_halted(self, tmp_path):
        store = write_book(tmp_path, [(date(2026, 9, 1), "100")])
        store.state_path.write_text("{", encoding="utf-8")
        body = client_for(build_paper_books_router(tmp_path)).get("/paper/books").json()
        assert body["books"][0]["halted"] is True

    def test_tax_is_by_financial_year(self, tmp_path):
        store = write_book(tmp_path, [(date(2026, 9, 1), "100")])
        bought = {"instrument_id": "NSE:A", "quantity": "10", "price": "100", "costs": "0"}
        rows = [
            {**bought, "side": Side.BUY.value, "session": "2026-05-04"},
            {**bought, "side": Side.SELL.value, "price": "150", "session": "2026-06-04"},
            {**bought, "side": Side.BUY.value, "session": "2026-06-05"},
        ]
        import json

        store.fills_path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        panel = pl.DataFrame(
            {
                "instrument_id": [InstrumentId("NSE:A")],
                "symbol": ["ACME"],
                "close": [1.0],
                "event_time": [datetime(2026, 6, 5, tzinfo=UTC)],
            }
        )
        body = client_for(build_paper_books_router(tmp_path, panel)).get("/paper/tax").json()
        (year,) = body["years"]
        assert (year["year"], year["short_term"], year["estimated_tax"]) == (
            "2026-27",
            500.0,
            100.0,
        )
        assert body["lots_held"] == 1


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, query):
        self.query = query

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, rows):
        self.rows = rows

    def cursor(self):
        return FakeCursor(self.rows)


ROW = (
    "id-1",
    "Earnings surprises are absorbed slowly",
    "because",
    "it goes up",
    {"min_t": 3},
    {"max_t": 2},
    "REJECTED",
    4,
    datetime(2026, 12, 1, tzinfo=UTC),
    datetime(2026, 12, 2, tzinfo=UTC),
    date(2019, 1, 1),
    date(2025, 7, 1),
    date(2026, 6, 30),
    "costs",
    "net of costs it loses",
)


class TestQuestions:
    def test_a_question_carries_what_became_of_it(self):
        found = questions(lambda: nullcontext(FakeConnection([ROW])), lambda: True)
        assert found.available
        (question,) = found.questions
        assert (question.status, question.trials) == ("REJECTED", 4)
        assert question.rejection_reason == "net of costs it loses"

    def test_no_database_is_said_rather_than_shown_as_none_registered(self):
        found = questions(lambda: nullcontext(None), lambda: True)
        assert not found.available
        assert "docker compose up -d postgres" in found.reason

    def test_a_silent_port_is_not_waited_on(self):
        def never():
            raise AssertionError("opened a connection to a database that is not there")

        found = questions(never, lambda: False)
        assert isinstance(found, QuestionsResponse)
        assert not found.available


class TestDatabaseAnswers:
    def test_a_closed_port_answers_no(self, monkeypatch):
        monkeypatch.setattr(db, "connection_url", lambda: "postgresql://u:p@127.0.0.1:1/x")
        assert db.database_answers(0.2) is False

    def test_a_listening_port_answers_yes(self, monkeypatch):
        import socket

        with socket.create_server(("127.0.0.1", 0)) as server:
            port = server.getsockname()[1]
            monkeypatch.setattr(db, "connection_url", lambda: f"postgresql://u@127.0.0.1:{port}/x")
            assert db.database_answers(2.0) is True


class TestSignOffs:
    @pytest.fixture
    def screen(self, tmp_path):
        return client_for(build_signoffs_router(AttestationStore(tmp_path / "a.json")))

    def item(self, screen, slug=ITEM):
        rows = screen.get("/system/readiness").json()["signoffs"]
        return next(row for row in rows if row["slug"] == slug)

    def test_nothing_starts_signed(self, screen):
        body = screen.get("/system/readiness").json()
        assert body["signoffs"]
        assert not any(row["current"] for row in body["signoffs"])

    def test_signing_records_the_name_and_when_it_lapses(self, screen):
        response = screen.post(f"/system/signoffs/{ITEM}", json={"operator": "S", "note": "done"})
        assert response.status_code == 200
        found = self.item(screen)
        assert (found["current"], found["operator"], found["note"]) == (True, "S", "done")
        assert found["expires_at"] is not None

    @pytest.mark.parametrize("name", ["", "   "])
    def test_an_unsigned_signature_is_refused(self, screen, name):
        response = screen.post(f"/system/signoffs/{ITEM}", json={"operator": name})
        assert response.status_code == 422
        assert not self.item(screen)["current"]

    def test_only_items_on_the_checklist_can_be_signed(self, screen):
        response = screen.post("/system/signoffs/anything", json={"operator": "S"})
        assert response.status_code == 404

    def test_taking_one_back_leaves_it_unsigned(self, screen):
        screen.post(f"/system/signoffs/{ITEM}", json={"operator": "S"})
        assert screen.delete(f"/system/signoffs/{ITEM}").status_code == 200
        assert self.item(screen)["signed_at"] is None
