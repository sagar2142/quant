"""Does the opening screen say what matters, and nothing when nothing does?"""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace

import polars as pl
import pytest

from apps.api import falls
from apps.api.evening import FeedState
from apps.api.falls import Fall, Move, falls_held, last_moves, newest_falls
from apps.api.overview import Facts, notices
from apps.api.paper_books import BookSummary
from apps.api.recent import Recent
from apps.api.signoffs import CheckRow, ReadinessResponse, SignOff
from core.clock import UTC
from core.instruments import InstrumentId
from trading.paper.state import PaperStateStore


def feed(name: str, state: str = "current") -> FeedState:
    return FeedState(
        name=name,
        description=f"{name} file",
        required=True,
        sessions=1,
        first=date(2026, 1, 1),
        newest=date(2026, 12, 24),
        due=date(2026, 12, 24),
        behind=0,
        state=state,
    )


def book(name: str, halted: bool = False) -> BookSummary:
    return BookSummary(
        book=name,
        strategy="s",
        equity=1.0,
        last_change=None,
        last_change_pct=None,
        growth=None,
        fees_paid=0.0,
        cycles=1,
        first_session=None,
        last_session=None,
        halted=halted,
        halt_reason="3 breaks" if halted else "",
        shared=None,
    )


def ready(done: bool) -> ReadinessResponse:
    return ReadinessResponse(
        progress=[CheckRow(name="paper run", passed=done, detail="")],
        signoffs=[
            SignOff(
                slug="a",
                title="A",
                why="",
                current=done,
                operator="",
                note="",
                signed_at=None,
                expires_at=None,
                valid_days=None,
            )
        ],
    )


class TestNotices:
    def test_a_good_day_says_nothing(self):
        facts = Facts(feeds=[feed("nse"), feed("bse")], books=[book("main")], readiness=ready(True))
        assert notices(facts) == []

    def test_a_stopped_system_comes_before_anything_else(self):
        found = notices(Facts(killed=True, late=["prices stop at x"], database=False))
        assert found[0].level == "urgent"
        assert [n.level for n in found[1:]] == ["fix", "fix"]

    def test_the_overdue_lines_are_kept_word_for_word(self):
        (found,) = notices(Facts(late=["prices stop at 2026-12-23", "paper trading is halted: 3"]))
        assert found.detail == "Prices stop at 2026-12-23. Paper trading is halted: 3."

    def test_missing_prices_are_said_once(self):
        """The evening run's notice already covers them."""
        facts = Facts(late=["prices stop at x"], feeds=[feed("nse", "behind")])
        assert len(notices(facts)) == 1

    def test_another_feed_falling_behind_is_named(self):
        (found,) = notices(Facts(feeds=[feed("nse"), feed("delivery", "behind")]))
        assert found.title == "1 data feed is behind"
        assert "delivery file" in found.detail

    def test_only_the_other_books_report_their_own_halt(self):
        """The forward test's halt arrives as the reason the run is overdue."""
        found = notices(Facts(books=[book("main", halted=True), book("monthly", halted=True)]))
        assert [n.title for n in found] == ["The monthly paper book is halted"]

    def test_a_choice_is_not_reported_as_a_fault(self):
        assert {n.level for n in notices(Facts(readiness=ready(False)))} == {"decide"}

    def test_live_trading_armed_early_is_pointed_out(self):
        titles = [n.title for n in notices(Facts(live_armed=True, readiness=ready(False)))]
        assert any("switched on" in t for t in titles)
        assert notices(Facts(live_armed=True, readiness=ready(True))) == []


class TestAnAccountThatMayNotTrade:
    def test_it_says_so_and_why(self):
        """Without this it looks like an account with nothing to do."""
        stopped = book("earnings").model_copy(update={"below_best": -0.118, "refused": True})
        (found,) = notices(Facts(books=[book("main"), stopped]))
        assert found.level == "look"
        assert found.title == "The earnings paper account has stopped trading"
        assert found.detail.startswith("It is 12% below its best. From 10% down")

    def test_a_halt_is_the_larger_news(self):
        both = book("earnings", halted=True).model_copy(update={"refused": True})
        assert [n.title for n in notices(Facts(books=[both]))] == [
            "The earnings paper book is halted"
        ]


class TestRecent:
    def test_asks_once_and_again_after_forgetting(self):
        asked = []
        held = Recent(60.0, lambda: asked.append(1) or len(asked))
        assert (held.get(), held.get()) == (1, 1)
        held.forget()
        assert held.get() == 2

    def test_an_old_answer_is_asked_for_again(self):
        asked = []
        held = Recent(0.0, lambda: asked.append(1) or len(asked))
        assert (held.get(), held.get()) == (1, 2)


DAY = date(2026, 12, 31)


def fell(symbol: str, change: float, *books: str) -> Fall:
    return Fall(Move(symbol, DAY, change), books)


class TestAHeldShareThatCrashed:
    def test_it_is_said_with_how_far_and_who_holds_it(self):
        (found,) = notices(Facts(falls=[fell("CUPID", -0.3215, "main", "ai")]))
        assert found.level == "look"
        assert found.title == "CUPID fell 32% on 31 December"
        assert found.detail.startswith("Held by the main and AI-checked paper accounts.")

    def test_it_says_the_algorithm_will_not_react(self):
        (found,) = notices(Facts(falls=[fell("CUPID", -0.32, "monthly")]))
        assert "Held by the monthly paper account." in found.detail
        assert "last 5 sessions" in found.detail

    def test_the_earnings_account_has_reasons_of_its_own(self):
        (alone,) = notices(Facts(falls=[fell("CUPID", -0.32, "earnings")]))
        assert alone.detail.startswith("Held by the earnings paper account. The earnings account")
        assert "sessions out of its ranking" not in alone.detail
        (both,) = notices(Facts(falls=[fell("CUPID", -0.32, "main", "earnings")]))
        assert "sessions out of its ranking" in both.detail
        assert "goes by company results" in both.detail

    def test_a_fault_still_comes_first(self):
        found = notices(
            Facts(database=False, falls=[fell("X", -0.2, "main")], readiness=ready(False))
        )
        assert [n.level for n in found] == ["fix", "look", "decide"]


def bars(*closes: tuple[str, int, float, float]) -> pl.DataFrame:
    """Rows of (share, day of December, open, close)."""
    return pl.DataFrame(
        [
            {
                "event_time": datetime(2026, 12, day, 10, tzinfo=UTC),
                "instrument_id": f"NSE:{name}",
                "symbol": name,
                "open": opened,
                "high": max(opened, close),
                "low": min(opened, close),
                "close": close,
                "volume": 1e6,
            }
            for name, day, opened, close in closes
        ]
    )


class TestMoves:
    def test_a_crash_is_measured_close_to_close(self):
        moves = last_moves(bars(("CUPID", 30, 379.8, 292.05), ("CUPID", 31, 292.0, 198.15)))
        move = moves[InstrumentId("NSE:CUPID")]
        assert move.change == pytest.approx(198.15 / 292.05 - 1)
        assert (move.symbol, move.session) == ("CUPID", DAY)

    def test_a_bonus_is_not_a_fall(self):
        moves = last_moves(bars(("B", 30, 400.0, 400.0), ("B", 31, 200.0, 202.0)))
        assert moves[InstrumentId("NSE:B")].change == pytest.approx(0.01)

    def test_a_share_that_traded_on_one_day_only_has_no_change(self):
        assert last_moves(bars(("A", 30, 10.0, 10.0), ("C", 31, 5.0, 5.0))) == {}
        assert last_moves(pl.DataFrame()) == {}

    def test_only_big_falls_in_held_shares_count(self):
        names = {n: InstrumentId(f"NSE:{n}") for n in ("BAD", "WORSE", "SMALL", "NOTOURS")}
        changes = {"BAD": -0.10, "WORSE": -0.32, "SMALL": -0.09, "NOTOURS": -0.5}
        moves = {names[n]: Move(n, DAY, change) for n, change in changes.items()}
        held = [
            ("main", frozenset({names["BAD"], names["WORSE"], names["SMALL"]})),
            ("ai", frozenset({names["WORSE"], InstrumentId("NSE:UNPRICED")})),
        ]
        found = falls_held(moves, held)
        assert [(f.move.symbol, f.books) for f in found] == [
            ("WORSE", ("main", "ai")),
            ("BAD", ("main",)),
        ]


class TestWhatTheAccountsHold:
    @pytest.fixture
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setattr(falls, "settings", SimpleNamespace(lake=tmp_path / "lake"))
        kept = falls._read_moves  # one test puts something else in its place
        kept.cache_clear()
        yield tmp_path
        kept.cache_clear()

    def test_no_prices_and_no_accounts_is_no_news(self, lake):
        assert newest_falls(lake / "paper") == []

    def test_the_newest_two_sessions_are_read(self, lake, monkeypatch):
        rows = bars(("CUPID", 30, 379.8, 292.05), ("CUPID", 31, 292.0, 198.15))
        asked = {}

        class Store:
            def __init__(self, root):
                del root

            def sessions(self):
                return [date(2026, 12, 29), date(2026, 12, 30), DAY]

            def view(self, *, as_of, start):
                asked["start"] = start
                return rows

        monkeypatch.setattr(falls, "PanelStore", Store)
        monkeypatch.setattr(falls, "restricted_bars", lambda _: pl.DataFrame())
        monkeypatch.setattr(falls, "_lake_fingerprint", lambda *_: (3, str(lake)))
        monkeypatch.setattr(falls, "find_books", lambda root: [PaperStateStore(root)])
        monkeypatch.setattr(falls, "_held", lambda _: frozenset({InstrumentId("NSE:CUPID")}))

        (found,) = newest_falls(lake / "paper")
        assert asked["start"] == date(2026, 12, 30)
        assert (found.move.symbol, found.books) == ("CUPID", ("main",))

    def test_unreadable_prices_do_not_take_the_screen_down(self, lake, monkeypatch):
        def broken(*_):
            raise OSError("the disk is away")

        monkeypatch.setattr(falls, "_read_moves", broken)
        assert newest_falls(lake / "paper") == []
