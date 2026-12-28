"""Does the opening screen say what matters, and nothing when nothing does?"""

from __future__ import annotations

from datetime import date

from apps.api.evening import FeedState
from apps.api.overview import Facts, notices
from apps.api.paper_books import BookSummary
from apps.api.recent import Recent
from apps.api.signoffs import CheckRow, ReadinessResponse, SignOff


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
