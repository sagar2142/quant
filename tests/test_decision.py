"""The algorithm's answer about one share, and the orders it adds up to (§20).

The property that matters is that these screens cannot disagree with the
evening run. So the expected orders here come from running that cycle, and the
explanations are checked against the weights it trades on.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api import algorithm, decision, decision_signals, evidence, plan
from apps.api.marks import _tail
from apps.api.questions import Question, QuestionsResponse
from apps.cli import resolve
from apps.cli.paper_cycle import run_cycle_for
from apps.cli.questions_fourth import FOURTH_ROUND
from core.clock import UTC
from core.instruments import InstrumentId
from engine.accounting import Portfolio
from quant.research.factors import Factor
from trading.paper.state import PaperState, PaperStateStore

SESSIONS = 75
#: Thirty-one ordinary shares. S00 trades the most and S30 the least, and S00
#: rises the least and S30 the most, so size and strength run opposite ways.
SHARES = 31
FIRST = datetime(2026, 6, 1, 10, tzinfo=UTC)


def key(number: int) -> InstrumentId:
    return InstrumentId(f"NSE:INE{number:03d}A01011")


def rows(name: str, symbol: str, days: range, growth: float, volume: float) -> list[dict]:
    return [
        {
            "event_time": FIRST + timedelta(days=day),
            "receive_time": FIRST + timedelta(days=day),
            "instrument_id": name,
            "symbol": symbol,
            "open": 100.0 * (1 + growth) ** day,
            "high": 100.0 * (1 + growth) ** day,
            "low": 100.0 * (1 + growth) ** day,
            "close": 100.0 * (1 + growth) ** day,
            "volume": volume,
        }
        for day in days
    ]


@pytest.fixture
def market(monkeypatch, tmp_path):
    """A market small enough to know the answer to, in place of the lake."""
    every = range(SESSIONS)
    ordinary = [
        row
        for n in range(SHARES)
        for row in rows(key(n), f"S{n:02d}", every, 0.0001 * n, 1e7 - n * 1e5)
    ]
    ordinary += rows("NSE:INE900A01011", "GONE", range(SESSIONS - 5), 0.02, 2e7)
    ordinary += rows("NSE:INE901A01011", "FRESH", range(SESSIONS - 25, SESSIONS), 0.02, 2e7)
    ordinary += rows("NSE:INE902A01011", "MOVED", range(SESSIONS - 5), 0.02, 2e7)
    aside = pl.DataFrame(rows("NSE:INE902A01011", "MOVED", range(SESSIONS - 5, SESSIONS), 0.0, 1e6))
    history = pl.DataFrame(ordinary).sort("event_time")
    by_trading = (
        InstrumentId("NSE:INE900A01011"),
        InstrumentId("NSE:INE901A01011"),
        *(key(n) for n in range(SHARES)),
    )

    fingerprint = (SESSIONS, str(tmp_path))
    for module in (algorithm, decision_signals):
        monkeypatch.setattr(module, "_lake_fingerprint", lambda *_: fingerprint)
        monkeypatch.setattr(module, "_panel", lambda *_: history)
    monkeypatch.setattr(algorithm, "_restricted", lambda: aside)
    monkeypatch.setattr(algorithm, "build_universe", lambda *_: by_trading)
    tail = _tail(history, aside)
    monkeypatch.setattr(decision, "_price_tail", lambda _: tail)
    monkeypatch.setattr(decision, "_panel", lambda *_: history)
    monkeypatch.setattr(plan, "_symbol_map", lambda _: tail.symbols)
    for module in (decision, plan):
        monkeypatch.setattr(module, "results_ahead", lambda _: {key(28): 1, key(27): 9})
    unread = QuestionsResponse(available=False, reason="off", questions=[])
    monkeypatch.setattr(evidence, "questions", lambda: unread)
    kept = (
        algorithm._build,
        plan._cash_run,
        plan._paper_run,
        decision_signals._scores,
        evidence._read,
    )
    for cache in kept:
        cache.cache_clear()
    yield tail
    for cache in kept:
        cache.cache_clear()


@pytest.fixture
def client(market, tmp_path) -> TestClient:
    app = FastAPI()
    app.include_router(decision.build_decision_router(tmp_path))
    return TestClient(app)


def ask(client: TestClient, symbol: str) -> dict:
    response = client.get(f"/decision/{symbol}")
    assert response.status_code == 200, response.text
    return response.json()


def stopping(body: dict) -> list[str]:
    return [check["name"] for check in body["checks"] if check["state"] == "stops"]


class TestTheAnswer:
    def test_the_strongest_is_held(self, client) -> None:
        body = ask(client, "s27")
        assert body["answer"] == "hold"
        assert body["place"] == 1
        assert body["weight"] == pytest.approx(0.10)

    def test_a_ranked_share_below_the_line_is_left_with_the_bar_it_missed(self, client) -> None:
        body = ask(client, "S05")
        assert body["answer"] == "leave"
        assert body["past_return"] < body["needed"]
        assert body["place"] > body["places"]

    def test_the_answer_is_the_weight_the_run_trades_on(self, client) -> None:
        weights = algorithm.current_algorithm().ranking.weights
        for number in range(28):
            held = ask(client, f"S{number:02d}")["answer"] == "hold"
            assert held == (key(number) in weights)

    def test_a_share_nobody_ranked_is_no_view_rather_than_no(self, client) -> None:
        """S30 rose the most of all. It is not a rejection: nobody looked."""
        body = ask(client, "S30")
        assert body["answer"] == "no_view"
        assert "most-traded" in body["reason"]
        assert body["place"] is None
        assert body["past_return"] > body["needed"]

    def test_too_little_history_says_so(self, client) -> None:
        body = ask(client, "FRESH")
        assert body["answer"] == "no_view"
        assert "history" in body["reason"]
        assert body["past_return"] is None

    def test_a_share_that_stopped_trading_has_no_price_to_act_on(self, client) -> None:
        body = ask(client, "GONE")
        assert body["answer"] == "no_view"
        assert stopping(body) == ["Price"]
        assert body["price_date"] < body["session"]

    def test_a_share_moved_aside_is_priced_and_not_bought(self, client) -> None:
        body = ask(client, "MOVED")
        assert body["answer"] == "no_view"
        assert stopping(body) == ["Trading group"]
        assert body["price_date"] == body["session"]

    def test_an_unknown_name_suggests_near_ones(self, client) -> None:
        response = client.get("/decision/S0")
        assert response.status_code == 404
        assert "S00" in response.json()["detail"]


class TestWhatStandsBesideIt:
    def test_an_unreadable_record_is_not_called_unproven(self, client) -> None:
        assert ask(client, "S27")["evidence"]["state"] == "unknown"

    def test_a_record_that_never_asked_is(self, client, monkeypatch) -> None:
        self._register(monkeypatch)
        found = ask(client, "S27")["evidence"]
        assert found["state"] == "unproven"
        assert "No registered question" in found["detail"]

    def test_proof_of_another_signal_is_not_proof_of_this_one(self, client, monkeypatch) -> None:
        self._register(monkeypatch, ("Prices keep drifting in the direction of", "CONFIRMED"))
        assert ask(client, "S27")["evidence"]["state"] == "unproven"

    @pytest.mark.parametrize(
        ("status", "state", "says"),
        [
            ("CONFIRMED", "proven", "confirmed"),
            ("REJECTED", "unproven", "rejected"),
            ("OPEN", "unproven", "still being tested"),
        ],
    )
    def test_its_own_question_decides(self, client, monkeypatch, status, state, says) -> None:
        monkeypatch.setitem(resolve.TESTED_BY, "Past winners", Factor.MOMENTUM_6_1)
        self._register(monkeypatch, ("Past winners keep winning", status))
        found = ask(client, "S27")["evidence"]
        assert found["state"] == state
        assert says in found["detail"]

    def test_the_question_asked_about_this_algorithm_is_its_own(self, client, monkeypatch) -> None:
        (asked,) = FOURTH_ROUND
        self._register(monkeypatch, (asked.statement, "REJECTED"))
        found = ask(client, "S27")["evidence"]
        assert found["state"] == "unproven"
        assert "rejected" in found["detail"]

    def test_the_orders_carry_the_same_proof(self, client, monkeypatch) -> None:
        self._register(monkeypatch)
        body = client.get("/paper/plan?start=cash").json()
        assert body["evidence"] == ask(client, "S27")["evidence"]

    def test_the_register_is_read_once_for_a_page(self, client, monkeypatch) -> None:
        reads: list[int] = []

        def counted() -> QuestionsResponse:
            reads.append(1)
            return QuestionsResponse(available=False, reason="off", questions=[])

        monkeypatch.setattr(evidence, "questions", counted)
        monkeypatch.setattr(evidence, "monotonic", lambda: 1000.0)
        ask(client, "S27")
        client.get("/decision/S27/signals")
        assert len(reads) == 1

    @staticmethod
    def _register(monkeypatch, *asked: tuple[str, str]) -> None:
        rows = [Question.model_construct(statement=text, status=status) for text, status in asked]
        answer = QuestionsResponse.model_construct(available=True, reason="", questions=rows)
        monkeypatch.setattr(evidence, "questions", lambda: answer)

    def test_results_inside_the_blackout_stop_a_purchase(self, client) -> None:
        assert "Results" in stopping(ask(client, "S28"))
        assert "Results" not in stopping(ask(client, "S27"))

    def test_a_stale_calendar_is_unknown_rather_than_clear(self, client, monkeypatch) -> None:
        monkeypatch.setattr(decision, "results_ahead", lambda _: {})
        checks = {row["name"]: row["state"] for row in ask(client, "S27")["checks"]}
        assert checks["Results"] == "unknown"

    def test_the_paper_holding_is_null_without_a_paper_book(self, client) -> None:
        assert ask(client, "S27")["paper_quantity"] is None


class TestSignals:
    @pytest.fixture
    def scored(self, monkeypatch) -> None:
        def build(_panel, spec, horizons):
            del horizons
            if spec.factor is Factor.EARNINGS_YIELD:
                return pl.DataFrame()
            stamp = FIRST + timedelta(days=SESSIONS - 1)
            return pl.DataFrame(
                {
                    "event_time": [stamp] * 5,
                    "instrument_id": [key(n) for n in range(5)],
                    "signal": [0.1, 0.2, 0.3, 0.4, 0.5],
                }
            )

        monkeypatch.setattr(decision_signals, "build_factor", build)

    def test_a_standing_is_the_share_of_the_market_it_beats(self, client, scored) -> None:
        found = {row["key"]: row for row in client.get("/decision/S04/signals").json()}
        assert found["delivery_shift"]["beats"] == 1.0
        assert found["delivery_shift"]["ranked"] == 5
        assert client.get("/decision/S00/signals").json()[0]["beats"] == 0.0

    def test_no_score_says_why(self, client, scored) -> None:
        found = {row["key"]: row for row in client.get("/decision/S04/signals").json()}
        assert found["earnings_yield"]["beats"] is None
        assert found["earnings_yield"]["detail"]


class TestTheOrders:
    def test_they_are_the_evening_run_s_own(self, client) -> None:
        body = client.get("/paper/plan?start=cash&capital=1000000").json()
        state = PaperState("same", Portfolio(cash=Decimal(1_000_000)), Decimal(1_000_000))
        report = run_cycle_for(
            state, algorithm.current_algorithm().market, algorithm.evening_args()
        )
        ready = {(o["instrument_id"], o["quantity"]) for o in body["orders"] if o["reasons"] == []}
        assert ready == {(str(f.instrument_id), float(f.quantity)) for f in report.filled}
        assert body["cash_after"] == pytest.approx(float(state.portfolio.cash))
        assert body["costs"] == pytest.approx(float(report.fees_paid))

    def test_a_target_too_dear_for_the_account_is_shown_at_none(self, client) -> None:
        body = client.get("/paper/plan?start=cash&capital=10000").json()
        assert body["targets"]
        assert all(row["quantity"] * 100 <= 10_000 for row in body["targets"])

    @pytest.mark.parametrize("capital", [0, 9_999, 10**12])
    def test_an_absurd_account_is_refused(self, client, capital) -> None:
        assert client.get(f"/paper/plan?start=cash&capital={capital}").status_code == 422

    def test_no_paper_book_is_said(self, client) -> None:
        assert client.get("/paper/plan").status_code == 404

    def test_looking_does_not_trade(self, client, tmp_path) -> None:
        store = PaperStateStore(tmp_path)
        state = PaperState("paper-momentum", Portfolio(cash=Decimal(500_000)), Decimal(500_000))
        store.save(state)
        before = store.state_path.read_bytes()
        body = client.get("/paper/plan").json()
        assert body["orders"] and all(order["status"] != "done" for order in body["orders"])
        assert store.state_path.read_bytes() == before
        assert store.fill_history() == []

    def test_a_changed_book_is_planned_afresh(self, client, tmp_path) -> None:
        store = PaperStateStore(tmp_path)
        for cash in (500_000, 900_000):
            store.save(PaperState("paper-momentum", Portfolio(cash=Decimal(cash)), Decimal(cash)))
            assert client.get("/paper/plan").json()["capital"] == cash
        after = client.get("/paper/plan").json()
        assert sum(order["value"] for order in after["orders"]) > 500_000

    def test_a_newly_announced_result_is_not_missed(self, client, monkeypatch) -> None:
        """Nothing about the prices changed, so only the calendar can tell."""
        from apps.cli import paper_cycle

        url = "/paper/plan?start=cash&capital=700000"
        assert all(order["status"] == "ready" for order in client.get(url).json()["orders"])
        chosen = next(iter(algorithm.current_algorithm().ranking.weights))
        monkeypatch.setattr(paper_cycle, "announced_results", lambda *_: {chosen: 1})
        monkeypatch.setattr(plan, "results_ahead", lambda _: {chosen: 1})
        assert "blocked" in {order["status"] for order in client.get(url).json()["orders"]}

    def test_what_the_run_already_did_is_marked_done(self, client, tmp_path) -> None:
        store = PaperStateStore(tmp_path)
        state = PaperState("paper-momentum", Portfolio(cash=Decimal(500_000)), Decimal(500_000))
        report = run_cycle_for(
            state, algorithm.current_algorithm().market, algorithm.evening_args()
        )
        store.save(state)
        for fill in report.filled:
            store.append_fill(report.session, fill)
        body = client.get("/paper/plan").json()
        assert [order["status"] for order in body["orders"]] == ["done"] * len(report.filled)
        assert body["session"] == (FIRST.date() + timedelta(days=SESSIONS - 1)).isoformat()

    def test_a_refused_order_says_why(self, client, monkeypatch, tmp_path) -> None:
        """Results tomorrow: the risk checks refuse to add to the position."""
        from apps.cli import paper_cycle

        chosen = next(iter(algorithm.current_algorithm().ranking.weights))
        monkeypatch.setattr(paper_cycle, "announced_results", lambda *_: {chosen: 1})
        plan._cash_run.cache_clear()
        body = client.get("/paper/plan?start=cash&capital=500000").json()
        refused = [order for order in body["orders"] if order["status"] == "blocked"]
        assert [order["instrument_id"] for order in refused] == [str(chosen)]
        assert refused[0]["reasons"]


def test_the_session_is_a_date(market) -> None:
    assert isinstance(algorithm.current_algorithm().ranking.session, date)
