"""The test of a crash brake for the evening algorithm -- MASTER_PLAN §5.4, §12.7.

The answer is only worth having if the brake acts when it would have acted,
on what was known that evening, and changes nothing else about the account.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import polars as pl
import pytest

from apps.api.algorithm import evening_args
from apps.cli import brake, resolve
from apps.cli.brake import BRAKE, Account, Measured, evening_rule, judge_brake, run_account
from apps.cli.panels import build_panel
from apps.cli.paper_book import build_strategy
from apps.cli.question import TEST
from apps.cli.questions_fifth import FIFTH_ROUND
from apps.cli.ranking import RULE
from core.clock import UTC
from core.instruments import InstrumentId
from data.corpactions.continuity import follow_companies
from engine.backtest.sizing import without_buys
from engine.experiments.registry import HypothesisStatus
from quant.research.brake import AfterFalls, BrakeRule, after_falls, braked
from quant.research.ranking import score_ranking
from tests.test_ranking import START, bars, everyone, frame, noisy

(QUESTION,) = FIFTH_ROUND
CRASH = 80


def day(t: int) -> datetime:
    return START + timedelta(days=t)


def on_days(history: pl.DataFrame, symbol: str, rule: BrakeRule = BRAKE) -> list[int]:
    """Session numbers on which the brake is on for `symbol`."""
    rows = braked(follow_companies(history).adjusted, rule).filter(pl.col("symbol") == symbol)
    return sorted((stamp - START).days for stamp in rows["event_time"])


def falling(size: float, at: int = 10, sessions: int = 30) -> dict[int, float]:
    return {t: 100.0 * (1 - size if t >= at else 1) for t in range(sessions)}


class TestTheRuleAsked:
    def test_it_is_the_account_that_runs(self) -> None:
        """If this fails the algorithm has changed, and the verdict is about the
        old one. Ask again; do not edit the question."""
        running = build_strategy(evening_args())
        assert evening_rule().spec.fingerprint() == running.spec.fingerprint()
        assert evening_args().top == brake.PAPER_LIST

    def test_the_question_and_the_measurement_agree(self) -> None:
        assert (BRAKE.fall, BRAKE.sessions) == (0.10, 5)
        assert "five sessions from a one-day fall of a tenth" in QUESTION.statement

    def test_it_lasts_as_long_as_the_ranking_cannot_see(self) -> None:
        history = frame(bars("A", falling(0.2, at=70, sessions=90)))
        scored = score_ranking(history, everyone(history), RULE, (1,)).sort("event_time")
        seen = scored.filter(pl.col("signal") < -0.1)["event_time"].min()
        assert seen == day(on_days(history, "A")[-1] + 1)

    @pytest.mark.parametrize("bad", [(0.0, 5), (1.0, 5), (0.1, 0)])
    def test_a_rule_that_cannot_be_followed_is_refused(self, bad) -> None:
        with pytest.raises(ValueError, match="must"):
            BrakeRule(*bad)


class TestWhenItIsOn:
    def test_from_the_day_of_the_fall(self) -> None:
        history = frame(bars("FELL", falling(0.2)), bars("FINE", falling(0.0)))
        assert on_days(history, "FELL") == [10, 11, 12, 13, 14]
        assert on_days(history, "FINE") == []

    @pytest.mark.parametrize(("size", "days"), [(0.10, 5), (0.099, 0), (-0.2, 0)])
    def test_a_tenth_is_enough_and_less_is_not(self, size, days) -> None:
        assert len(on_days(frame(bars("A", falling(size))), "A")) == days

    def test_a_second_fall_starts_it_again(self) -> None:
        twice = {t: p * (0.8 if t >= 13 else 1) for t, p in falling(0.2).items()}
        assert on_days(frame(bars("A", twice)), "A") == list(range(10, 18))

    def test_a_slow_slide_does_not_set_it(self) -> None:
        sliding = {t: 100.0 * 0.95**t for t in range(30)}
        assert on_days(frame(bars("A", sliding)), "A") == []

    def test_a_bonus_issue_is_not_a_fall(self) -> None:
        assert on_days(frame(bars("A", falling(0.5))), "A") == []

    def test_later_days_change_nothing(self) -> None:
        history = noisy()
        rule = BrakeRule(0.04, 5)
        early = braked(history.filter(pl.col("event_time") <= day(80)), rule)
        whole = braked(history, rule).filter(pl.col("event_time") <= day(80))
        assert early.height > 0
        assert whole.equals(early)


class TestWhatFollowed:
    @staticmethod
    def chosen(rows: list[tuple[int, str, float | None]]) -> pl.DataFrame:
        return pl.DataFrame(
            [{"event_time": day(t), "instrument_id": n, "next_day": r} for t, n, r in rows],
            schema_overrides={"next_day": pl.Float64},
        )

    @staticmethod
    def on(*rows: tuple[int, str]) -> pl.DataFrame:
        return pl.DataFrame([{"event_time": day(t), "instrument_id": n} for t, n in rows])

    def test_each_session_counts_once(self) -> None:
        held = self.chosen(
            [
                *[(0, name, -0.03) for name in "ABC"],
                (0, "D", 0.01),
                (1, "A", 0.02),
                (1, "D", 0.00),
            ]
        )
        found = after_falls(held, self.on((0, "A"), (0, "B"), (0, "C"), (1, "A")), BRAKE)
        assert found is not None
        # -4% on the first session and +2% on the second, not a mean of shares.
        assert found.excess == pytest.approx(-0.01)
        assert (found.sessions, found.share_days) == (2, 4)

    def test_sessions_with_nothing_to_compare_are_left_out(self) -> None:
        held = self.chosen(
            [
                (0, "A", -0.5),  # everything fell
                (1, "D", 0.5),  # nothing did
                (2, "A", None),  # not known yet
                (2, "D", None),
                *[(t, "A", 0.01 * t) for t in (3, 4)],
                *[(t, "D", 0.0) for t in (3, 4)],
            ]
        )
        found = after_falls(held, self.on(*[(t, "A") for t in range(5)]), BRAKE)
        assert found is not None
        assert (found.sessions, found.excess) == (2, pytest.approx(0.035))

    def test_one_session_is_not_an_answer(self) -> None:
        held = self.chosen([(0, "A", -0.1), (0, "D", 0.0)])
        assert after_falls(held, self.on((0, "A")), BRAKE) is None


class TestTheAccount:
    @staticmethod
    def market(after: float) -> pl.DataFrame:
        """Ten shares, three of them held. The best falls 15%, then moves by
        `after` a day for five sessions."""
        steps = {f"S{n}": 1 + 0.001 * n for n in range(10)}
        prices = {name: {t: 200.0 * step**t for t in range(110)} for name, step in steps.items()}
        for t in range(CRASH, 110):
            prices["S9"][t] *= 0.85 * (1 + after) ** min(t - CRASH, 5)
        return frame(*[bars(name, closes) for name, closes in prices.items()])

    def accounts(self, after: float) -> tuple[Account, Account]:
        history = self.market(after)
        panel = build_panel(history, 30)
        assert panel is not None
        on = brake._by_session(braked(follow_companies(history).adjusted, BRAKE))
        return run_account(panel), run_account(panel, on)

    def test_it_helps_when_the_fall_goes_on_and_hurts_when_it_does_not(self) -> None:
        plain, held_off = self.accounts(after=-0.05)
        assert plain.held_back == 0
        assert held_off.held_back > 0
        assert held_off.returns.sum() > plain.returns.sum()
        plain, held_off = self.accounts(after=0.05)
        assert held_off.returns.sum() < plain.returns.sum()

    def test_nothing_is_different_until_the_fall(self) -> None:
        plain, held_off = self.accounts(after=-0.05)
        # The crash day itself is the same too: it was held either way.
        assert np.array_equal(plain.returns[:CRASH], held_off.returns[:CRASH])
        assert not np.array_equal(plain.returns, held_off.returns)

    def test_sales_go_ahead_and_the_money_stays_in_cash(self) -> None:
        a, b = InstrumentId("A"), InstrumentId("B")
        orders = [(a, Decimal(-5)), (a, Decimal(3)), (b, Decimal(7))]
        assert without_buys(orders, {a}) == [(a, Decimal(-5)), (b, Decimal(7))]
        assert without_buys(orders, ()) == orders


class TestTheVerdict:
    @staticmethod
    def account(daily: float) -> Account:
        swing = np.tile([0.01, -0.01], 200)
        return Account(swing + daily, Decimal(100), 3)

    def judged(self, excess: float = -0.005, t: float = -3.5, gain: float = 0.0001):
        found = Measured(
            AfterFalls(400, 1300, excess, t), {}, self.account(0.0), self.account(gain)
        )
        verdict = judge_brake(found)
        return verdict.status, verdict.reason

    def test_clearing_everything_earns_an_account_and_not_a_confirmation(self) -> None:
        status, reason = self.judged()
        assert status is HypothesisStatus.OPEN
        assert "earns an account" in reason

    @pytest.mark.parametrize("failing", [{"excess": 0.001, "t": 0.4}, {"gain": -0.0001}])
    def test_either_failure_closes_it(self, failing) -> None:
        assert self.judged(**failing)[0] is HypothesisStatus.REJECTED

    def test_short_of_the_bar_is_neither(self) -> None:
        status, reason = self.judged(t=-2.9)
        assert status is HypothesisStatus.OPEN
        assert "neither" in reason

    def test_it_runs_from_start_to_finish(self, monkeypatch, capsys) -> None:
        """On shares that wander at random, with a fall small enough to happen."""
        monkeypatch.setattr(brake, "BRAKE", BrakeRule(0.03, 5))
        history = noisy(60, 200)
        assert "clears" not in brake.run_brake_study(history).reason
        monkeypatch.setattr(brake, "load_panel", lambda _: history)
        assert brake.run([]) == 0
        out = capsys.readouterr().out
        assert "JUDGED" in out
        assert "too few to compare" in out
        assert "purchases stopped" in out

    def test_too_little_history_settles_nothing(self, monkeypatch, capsys) -> None:
        assert brake.run_brake_study(noisy(20, 40)).status is HypothesisStatus.OPEN
        monkeypatch.setattr(brake, "load_panel", lambda _: noisy(20, 40))
        assert brake.run([]) == 1
        assert "not enough history" in capsys.readouterr().out

    def test_the_locked_year_is_never_handed_over(self, monkeypatch) -> None:
        inside = datetime(2025, 6, 30, 10, tzinfo=UTC)
        locked = datetime(TEST[0].year, TEST[0].month, TEST[0].day, 10, tzinfo=UTC)
        history = pl.DataFrame({"event_time": [inside, locked]})
        seen: list[pl.DataFrame] = []
        monkeypatch.setattr(brake, "measure", seen.append)
        monkeypatch.setattr(brake, "load_panel", lambda _: history)
        success, kill = QUESTION.success_criteria, QUESTION.kill_criteria
        args = resolve.parse_args([])
        assert resolve.resolve_one(history, QUESTION.statement, success, kill, args) is not None
        brake.run([])
        assert len(seen) == 2
        assert all(given["event_time"].max() == inside for given in seen)
