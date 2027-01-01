"""The AI's say in the evening, and the limits on it (§3.2, §20).

What matters is what it cannot do. It may keep an account out of a share. It
must not be able to put one in, sell one, or be mistaken for having looked when
it did not.
"""

from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai import claude
from ai.claude import Answer, NoAnswerError, Question, ask
from ai.review import ShareFacts, check_answer, review_question
from apps.api.ai_check import build_ai_check_router
from apps.api.overview import Facts, notices
from apps.cli import ai_notes, paper, review
from apps.cli.ai_notes import AI_BOOK, Asked, keep_note, newest_note, note_for, too_late
from core.clock import UTC
from core.instruments import InstrumentId
from engine.accounting import Portfolio
from tests.test_paper_session import INSTRUMENTS, A, B, inputs_for, session_for
from trading.execution.broker import PaperBroker

DAY = date(2026, 12, 29)
CASH = Decimal(1_000_000)
#: That evening, and the next morning's open at 09:15 in India.
EVENING = datetime(2026, 12, 29, 15, tzinfo=UTC)
NEXT_OPEN = datetime(2026, 12, 30, 3, 45, tzinfo=UTC)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """The evening of the choices, until a test moves it on."""
    now = [EVENING]
    for module in (ai_notes, review):
        monkeypatch.setattr(module, "utc_now", lambda: now[0])
    return now


def facts(*symbols: str) -> list[ShareFacts]:
    return [
        ShareFacts(symbol, None, rank, 0.3, None, None, None, None, None, None)
        for rank, symbol in enumerate(symbols, start=1)
    ]


def said(**views: str) -> dict:
    return {
        "summary": "Nothing stands out.",
        "shares": [
            {"symbol": s, "view": v, "reason": "Because.", "source": ""} for s, v in views.items()
        ],
    }


def checked(folder, **views: str):
    asked = Asked(DAY, "m", {s: InstrumentId(f"NSE:{s}") for s in views})
    return keep_note(folder, asked, check_answer(said(**views), facts(*views)), 4)


class TestWhatItCanDo:
    def run(self, portfolio, broker, weights, **changes):
        inputs = inputs_for(weights)
        for name, value in changes.items():
            object.__setattr__(inputs, name, value)
        return session_for(broker).run_cycle(portfolio, CASH, inputs)

    def test_it_keeps_the_account_out_of_a_share(self):
        portfolio = Portfolio(cash=CASH)
        broker = PaperBroker(instruments=INSTRUMENTS)
        half = Decimal("0.4")
        report = self.run(portfolio, broker, {A: half, B: half}, no_buys=frozenset({A}))
        assert portfolio.position(A).is_flat
        assert not portfolio.position(B).is_flat
        assert report.held_back == [A]
        assert "HELD BACK NSE:AAA" in report.format()

    def test_the_money_is_not_moved_to_another_share(self):
        """Objecting to one share must not become a way of buying more of another."""
        half = Decimal("0.4")
        bought = []
        for barred in (frozenset(), frozenset({A})):
            portfolio = Portfolio(cash=CASH)
            broker = PaperBroker(instruments=INSTRUMENTS)
            self.run(portfolio, broker, {A: half, B: half}, no_buys=barred)
            bought.append(portfolio.position(B).quantity)
        assert bought[0] == bought[1]

    def test_it_does_not_stop_a_sale(self):
        portfolio = Portfolio(cash=CASH)
        broker = PaperBroker(instruments=INSTRUMENTS)
        self.run(portfolio, broker, {A: Decimal("0.4")})
        marker = broker.fills_since(None)[-1].broker_fill_id
        inputs = inputs_for({B: Decimal("0.4")})
        object.__setattr__(inputs, "no_buys", frozenset({A}))
        report = session_for(broker).run_cycle(portfolio, CASH, inputs, fill_marker=marker)
        assert portfolio.position(A).is_flat
        assert report.held_back == []


class TestTheAnswer:
    def test_it_is_about_the_shares_asked_about(self):
        assert [s.view for s in check_answer(said(X="fine"), facts("X")).shares] == ["fine"]

    @pytest.mark.parametrize(
        "answer",
        [
            said(X="fine"),  # one left out
            said(X="fine", Y="fine", Z="avoid"),  # one nobody asked about
            {**said(X="fine"), "shares": said(X="fine")["shares"] * 2},  # one twice
            said(X="fine", Y="buy more"),  # a view that does not exist
            {"shares": []},
            "all fine",
            None,
        ],
    )
    def test_anything_else_is_no_answer(self, answer):
        with pytest.raises(NoAnswerError):
            check_answer(answer, facts("X", "Y"))

    def test_the_question_says_nothing_about_an_account(self):
        text = review_question(DAY, facts("X")).text
        assert "Tuesday 29 December 2026" in text
        for word in ("cash", "equity", "quantity", "holding", "₹"):
            assert word not in text.lower()


class TestAsking:
    QUESTION = Question("role", "text", {"type": "object"})

    @pytest.fixture
    def program(self, monkeypatch):
        """Claude Code, replaced by whatever a test says it printed."""
        seen = {}

        def answer_with(reply, stderr=""):
            def run(command, **options):
                seen.update(command=command, **options)
                if isinstance(reply, Exception):
                    raise reply
                out = reply if isinstance(reply, str) else json.dumps(reply)
                return SimpleNamespace(stdout=out, stderr=stderr)

            monkeypatch.setattr(claude.subprocess, "run", run)
            return seen

        monkeypatch.setattr(claude, "find_program", lambda: "claude.exe")
        return answer_with

    def test_an_answer(self, program):
        program(
            {
                "structured_output": {"a": 1},
                "total_cost_usd": 0.5,
                "modelUsage": {"x": {"webSearchRequests": 3}, "y": {"webSearchRequests": 1}},
            }
        )
        assert ask(self.QUESTION) == Answer({"a": 1}, searches=4, list_price=0.5)

    def test_it_can_search_and_do_nothing_else(self, program):
        seen = program({"structured_output": {}})
        ask(self.QUESTION)
        command = seen["command"]
        assert command[command.index("--tools") + 1] == "WebSearch"
        assert command[command.index("--allowedTools") + 1] == "WebSearch"
        assert {"--safe-mode", "--restricted", "--strict-mcp-config"} <= set(command)
        assert not any("skip-permissions" in word for word in command)

    def test_it_is_not_handed_this_systems_settings(self, program, monkeypatch):
        """Broker keys and database addresses are in the environment on some machines."""
        monkeypatch.setenv("GROWW_API_KEY", "x")
        monkeypatch.setenv("NEUTRON_DB_URL", "x")
        monkeypatch.setenv("HARMLESS", "x")
        seen = program({"structured_output": {}})
        ask(self.QUESTION)
        assert "HARMLESS" in seen["env"]
        assert not {"GROWW_API_KEY", "NEUTRON_DB_URL"} & set(seen["env"])

    @pytest.mark.parametrize(
        ("reply", "words"),
        [
            ("Please run /login", "Please run /login"),
            ("", "nothing"),
            ({"is_error": True, "result": "limit reached"}, "limit reached"),
            ({"subtype": "error_max_budget_usd"}, "error_max_budget_usd"),
            ([], "does not know"),
            (subprocess.TimeoutExpired("claude", 900), "within 900 seconds"),
            (OSError("gone"), "gone"),
        ],
    )
    def test_no_answer_says_why(self, program, reply, words):
        program(reply)
        with pytest.raises(NoAnswerError, match=words):
            ask(self.QUESTION)

    def test_a_batch_file_is_not_started(self, monkeypatch, tmp_path):
        """It would cut the question off at its first line break."""
        launcher = tmp_path / "claude.CMD"
        monkeypatch.setattr(claude, "ON_WINDOWS", True)
        monkeypatch.setattr(claude.shutil, "which", lambda _: str(launcher))
        with pytest.raises(NoAnswerError, match="not the program"):
            claude.find_program()
        program = tmp_path / claude.NPM_PROGRAM
        program.parent.mkdir(parents=True)
        program.touch()
        assert claude.find_program() == str(program)
        monkeypatch.setattr(claude, "ON_WINDOWS", False)
        assert claude.find_program() == str(launcher)

    def test_not_installed(self, monkeypatch):
        monkeypatch.setattr(claude.shutil, "which", lambda _: None)
        with pytest.raises(NoAnswerError, match="not installed"):
            claude.find_program()


class TestTheRecord:
    def test_a_failed_check_is_not_an_all_clear(self, tmp_path):
        note = keep_note(tmp_path, Asked(DAY, "m", {"X": A}), "limit reached")
        assert not note.checked
        assert newest_note(tmp_path) == note

    def test_a_later_success_is_the_one_that_counts(self, tmp_path):
        keep_note(tmp_path, Asked(DAY, "m"), "limit reached")
        good = checked(tmp_path, X="avoid", Y="careful")
        keep_note(tmp_path, Asked(DAY, "m"), "limit reached")
        assert note_for(tmp_path, DAY) == good
        assert good.avoided == {InstrumentId("NSE:X")}

    def test_another_evening_is_not_this_one(self, tmp_path):
        checked(tmp_path, X="avoid")
        assert note_for(tmp_path, date(2026, 12, 30)) is None


class TestTheAccountThatListens:
    def objections(self, tmp_path, *flags: str, day: date = DAY):
        args = paper.parse_args([*flags, "--state-dir", str(tmp_path)])
        return paper.objections(args, day)

    def test_it_reads_tonights_check(self, tmp_path):
        checked(tmp_path, X="avoid", Y="careful")
        assert self.objections(tmp_path, "--with-ai") == {InstrumentId("NSE:X")}

    def test_the_ordinary_account_does_not(self, tmp_path):
        checked(tmp_path, X="avoid")
        assert self.objections(tmp_path) == frozenset()

    def test_an_old_check_is_not_used(self, tmp_path, capsys):
        checked(tmp_path, X="avoid")
        assert self.objections(tmp_path, "--with-ai", day=date(2026, 12, 30)) == frozenset()
        assert "none for this session" in capsys.readouterr().out

    def test_an_answer_given_after_the_open_is_not_used(self, tmp_path, clock, capsys):
        """On 31 December 2026 it was asked about the 29th, read that a share had
        crashed on the 30th, and kept the account out of it at the 29th's price."""
        clock[0] = NEXT_OPEN
        checked(tmp_path, X="avoid")
        assert self.objections(tmp_path, "--with-ai") == frozenset()
        assert "not used" in capsys.readouterr().out

    def test_the_line_is_the_next_open_and_not_the_next_day(self):
        assert not too_late(DAY, NEXT_OPEN - timedelta(minutes=1))
        assert too_late(DAY, NEXT_OPEN)
        # Picked on a Friday, and asked about on the Sunday.
        assert not too_late(date(2026, 12, 11), datetime(2026, 12, 13, 12, tzinfo=UTC))


class TestTheEveningCommand:
    @pytest.fixture
    def evening(self, monkeypatch, tmp_path):
        """The command with the market and Claude replaced."""
        asked = []
        ranking = SimpleNamespace(session=DAY)
        monkeypatch.setattr(review, "load_panel", lambda _: None)
        monkeypatch.setattr(review, "most_traded", lambda *_: ())
        monkeypatch.setattr(review, "rank_market", lambda *_: ranking)
        monkeypatch.setattr(review, "share_facts", lambda *_: (facts("X"), {"X": A}))

        def run(reply, *flags: str) -> tuple[int, int]:
            def answer(question):
                asked.append(question)
                if isinstance(reply, Exception):
                    raise reply
                return Answer(reply, 2, 0.1)

            monkeypatch.setattr(review, "ask", answer)
            return review.run(["--state-dir", str(tmp_path), *flags]), len(asked)

        return run

    def test_it_asks_once_an_evening(self, evening, tmp_path):
        assert evening(said(X="fine")) == (0, 1)
        assert evening(said(X="avoid")) == (0, 1)
        assert note_for(tmp_path, DAY).shares[0].view == "fine"

    def test_it_asks_again_after_a_failure(self, evening, tmp_path):
        assert evening(NoAnswerError("limit reached")) == (1, 1)
        assert note_for(tmp_path, DAY).problem == "limit reached"
        assert evening(said(X="fine")) == (0, 2)
        assert note_for(tmp_path, DAY).checked

    def test_it_does_not_ask_once_the_market_has_opened(self, evening, tmp_path, clock):
        clock[0] = NEXT_OPEN
        assert evening(said(X="fine")) == (1, 0)
        assert "opened again" in note_for(tmp_path, DAY).problem

    def test_a_night_asleep_between_asking_and_hearing(self, evening, tmp_path, clock, monkeypatch):
        evening(NoAnswerError("limit reached"))

        def slow(_question):
            clock[0] = NEXT_OPEN
            return Answer(said(X="avoid"), 2, 0.1)

        monkeypatch.setattr(review, "ask", slow)
        assert review.run(["--state-dir", str(tmp_path)]) == 1
        assert not note_for(tmp_path, DAY).checked

    def test_switched_off_it_asks_nothing(self, evening, monkeypatch, tmp_path):
        monkeypatch.setattr(review, "settings", SimpleNamespace(ai_check=False))
        assert evening(said(X="fine")) == (0, 0)
        assert newest_note(tmp_path) is None


class TestTheConsole:
    def test_it_shows_the_record(self, tmp_path):
        app = FastAPI()
        app.include_router(build_ai_check_router(tmp_path))
        client = TestClient(app)
        assert client.get("/paper/ai-check").json()["note"] is None
        checked(tmp_path / AI_BOOK, X="avoid")
        note = client.get("/paper/ai-check").json()["note"]
        assert (note["session"], note["shares"][0]["view"]) == ("2026-12-29", "avoid")

    def test_a_failure_is_something_to_fix(self):
        assert notices(Facts()) == []
        (notice,) = notices(Facts(ai_problem="limit reached"))
        assert notice.level == "fix"
        assert notice.detail.startswith("Limit reached. The accounts traded")
