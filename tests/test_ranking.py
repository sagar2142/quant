"""The test of the evening algorithm's own ranking -- MASTER_PLAN §5.4, §M2.

A test of the algorithm is only that if it lists, ranks and holds what the
algorithm would. So most of these run the algorithm's own code beside the
study's and ask for the same answer.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from apps.api.algorithm import evening_args
from apps.cli import ranking, resolve
from apps.cli.backtest import ENTRY
from apps.cli.paper_book import build_strategy
from apps.cli.paper_market import latest_view, traded_in_latest
from apps.cli.question import TEST
from apps.cli.questions_fourth import FOURTH_ROUND
from apps.cli.ranking import JUDGED_LIST, RULE, Measured, judge_ranking
from core.clock import UTC, as_decision_time
from core.instruments import InstrumentId
from data.store.panel import PANEL_SCHEMA, PanelStore
from data.universe.moving import members_by_session
from data.universe.pit import UniverseBuilder, UniverseSpec
from engine.experiments.registry import HypothesisStatus
from quant.research.ic import FactorReport, ICSummary, QuantileRow
from quant.research.ranking import HeldBook, RankingRule, held_book, score_ranking

START = datetime(2022, 1, 3, 10, tzinfo=UTC)
SHORT = RankingRule(lookback=6, skip=2, top_fraction=0.3)
(QUESTION,) = FOURTH_ROUND


def bars(name: str, closes: dict[int, float], volume: float = 1e6) -> list[dict]:
    """One share. `closes` is by session number, so a gap is a missing key."""
    return [
        {
            "event_time": START + timedelta(days=t),
            "receive_time": START + timedelta(days=t, hours=3),
            "instrument_id": f"NSE:INE{name}",
            "symbol": name,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": volume,
            "trades": 100,
        }
        for t, close in closes.items()
    ]


def frame(*shares: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        [row for share in shares for row in share], schema_overrides=PANEL_SCHEMA
    ).sort(["event_time", "instrument_id"])


def noisy(shares: int = 60, sessions: int = 130, seed: int = 5) -> pl.DataFrame:
    """Shares that wander, some with gaps, some cheap, some hardly traded."""
    rng = np.random.default_rng(seed)
    made = []
    for n in range(shares):
        steps = np.exp(np.cumsum(rng.normal(0, 0.02, sessions)))
        level = 15.0 if n % 9 == 0 else 200.0
        volume = 100.0 if n % 11 == 0 else float(rng.integers(20_000, 900_000))
        present = rng.random(sessions) > (0.6 if n % 7 == 0 else 0.02)
        made.append(
            bars(f"S{n:02d}", {t: level * steps[t] for t in range(sessions) if present[t]}, volume)
        )
    return frame(*made)


def everyone(history: pl.DataFrame) -> pl.DataFrame:
    return history.select("event_time", "instrument_id")


class TestTheListAsItStood:
    SPEC = UniverseSpec(top_n=20, min_sessions=20, lookback_days=60)

    def test_it_is_the_list_the_algorithm_would_have_built(self, tmp_path) -> None:
        history = noisy()
        store = PanelStore(tmp_path)
        for (stamp,), rows in history.group_by("event_time"):
            store.write_session(stamp.date(), rows)
        ours = members_by_session(history, self.SPEC)
        for t in (25, 61, 90, 129):
            stamp = START + timedelta(days=t)
            evening = as_decision_time(stamp.replace(hour=23))
            built = UniverseBuilder(store).build(evening, self.SPEC).members
            known = history.filter(pl.col("event_time") <= stamp)
            expected = traded_in_latest(known, tuple(InstrumentId(m) for m in built))
            found = ours.filter(pl.col("event_time") == stamp)["instrument_id"].to_list()
            assert found, "a day with no members would agree with anything"
            assert found == list(expected)

    def test_later_days_do_not_change_earlier_lists(self) -> None:
        history = noisy()
        cut = START + timedelta(days=80)
        early = members_by_session(history.filter(pl.col("event_time") <= cut), self.SPEC)
        whole = members_by_session(history, self.SPEC)
        assert whole.filter(pl.col("event_time") <= cut).equals(early)

    def test_a_share_that_became_popular_is_not_in_the_list_before(self) -> None:
        quiet = bars("LATER", dict.fromkeys(range(60), 100.0), 2e4)
        busy = bars("LATER", dict.fromkeys(range(60, 160), 100.0), 9e6)
        steady = [bars(f"S{n}", dict.fromkeys(range(160), 100.0), 1e5) for n in range(3)]
        found = members_by_session(frame(quiet + busy, *steady), replace(self.SPEC, top_n=3))
        days = found.filter(pl.col("instrument_id") == "NSE:INELATER")["event_time"]
        assert days.min() > START + timedelta(days=60)
        assert days.max() == START + timedelta(days=159)

    def test_an_empty_panel_has_no_members(self) -> None:
        assert members_by_session(noisy().clear(), self.SPEC).is_empty()


class TestTheRankingIsTheAlgorithms:
    def test_the_question_is_about_the_settings_in_use(self) -> None:
        """If this fails the algorithm has changed, and what was found out about
        the old one no longer describes it. Ask again; do not edit the question."""
        book = build_strategy(evening_args())
        assert (book.lookback_bars, book.skip_bars) == (RULE.lookback, RULE.skip)
        assert float(book.top_fraction) == RULE.top_fraction
        assert f"{JUDGED_LIST} most traded" in str(QUESTION.success_criteria["list"])

    def test_it_ranks_and_holds_what_the_algorithm_does(self) -> None:
        history = noisy()
        members = members_by_session(history, replace(ENTRY, top_n=40))
        scored = score_ranking(history, members, RULE, (21,))
        book = build_strategy(evening_args())
        for t in (75, 128):
            stamp = START + timedelta(days=t)
            known = history.filter(pl.col("event_time") <= stamp)
            today = members.filter(pl.col("event_time") == stamp)["instrument_id"]
            view = latest_view(known, tuple(InstrumentId(i) for i in today))
            ours = scored.filter(pl.col("event_time") == stamp)
            theirs = book.scores(view)
            assert len(theirs) > 20
            assert dict(ours.select("instrument_id", "signal").iter_rows()) == pytest.approx(theirs)

            places = book.places(len(theirs))
            top = ours.sort(["signal", "instrument_id"], descending=[True, False]).head(places)
            assert set(top["instrument_id"]) == set(book(view).weights)

    def test_a_bonus_issue_is_not_a_fall(self) -> None:
        rising = {t: 100.0 * 1.01**t for t in range(20)}
        halved = {t: price / (2 if t >= 10 else 1) for t, price in rising.items()}
        history = frame(bars("PLAIN", rising), bars("BONUS", halved))
        scored = score_ranking(history, everyone(history), SHORT, (3,)).sort("event_time")
        plain, bonus = (scored.filter(pl.col("symbol") == s) for s in ("PLAIN", "BONUS"))
        for column in ("signal", "fwd_3", "next_day"):
            theirs = bonus[column].drop_nulls().to_list()
            assert theirs == pytest.approx(plain[column].drop_nulls().to_list(), abs=1e-9)


class TestWhatHappenedNext:
    def test_a_share_that_disappears_keeps_its_last_price(self) -> None:
        """Dropping it would leave out how some of the worst choices ended."""
        going = dict.fromkeys(range(12), 100.0) | {12: 85.0}
        history = frame(bars("GONE", going), bars("STAYS", dict.fromkeys(range(20), 100.0)))
        scored = score_ranking(history, everyone(history), SHORT, (5,))
        gone = scored.filter(pl.col("symbol") == "GONE").sort("event_time")
        assert gone["fwd_5"].to_list()[-3:] == pytest.approx([-0.15, -0.15, 0.0])
        assert gone["vanished"].to_list()[-3:] == [False, True, True]
        assert gone["next_day"].to_list()[-1] == 0.0

    def test_the_end_of_the_sample_is_unknown_and_not_flat(self) -> None:
        history = frame(bars("A", dict.fromkeys(range(20), 100.0)))
        scored = score_ranking(history, everyone(history), SHORT, (5,)).sort("event_time")
        assert scored["fwd_5"].null_count() == 5
        assert scored["next_day"].null_count() == 2
        assert not scored["vanished"].any()

    def test_the_next_day_starts_at_the_next_open(self) -> None:
        """An evening decision cannot be bought at the close it was made on."""
        history = frame(bars("A", {t: 100.0 + t * t for t in range(12)}))
        scored = score_ranking(history, everyone(history), SHORT, (1,)).sort("event_time")
        day = scored.filter(pl.col("event_time") == START + timedelta(days=6))
        assert day["next_day"].item() == pytest.approx((100 + 64) / (100 + 49) - 1)


class TestTheHolding:
    @staticmethod
    def drifting(steps: list[float], sessions: int = 40) -> pl.DataFrame:
        shares = [
            bars(f"S{n:02d}", {t: 100.0 * (1 + step) ** t for t in range(sessions)})
            for n, step in enumerate(steps)
        ]
        return frame(*shares)

    def test_steady_winners_beat_the_list(self) -> None:
        history = self.drifting([0.001 * n for n in range(10)])
        scored = score_ranking(history, everyone(history), SHORT, (5,))
        held = held_book(scored, SHORT, round_trip=0.01)
        assert held is not None
        assert held.names == 3
        assert held.replaced == 0.0
        # The top three rise 0.8% a day on average, the ten rise 0.45%.
        assert held.net_excess == pytest.approx(0.0035 * 252, rel=1e-6)

    def test_every_swap_pays_a_round_trip(self) -> None:
        history = noisy(30, 60)
        scored = score_ranking(history, everyone(history), SHORT, (5,))
        free, charged = (held_book(scored, SHORT, cost) for cost in (0.0, 0.01))
        assert free is not None
        assert charged is not None
        assert charged.replaced > 0
        assert free.net_excess == free.gross_excess == charged.gross_excess
        paid = (free.net_excess - charged.net_excess) / 252
        assert paid == pytest.approx(charged.replaced * 0.01)

    def test_too_little_to_compare_is_not_a_zero(self) -> None:
        history = self.drifting([0.01, 0.0], sessions=SHORT.lookback + 2)
        scored = score_ranking(history, everyone(history), SHORT, (5,))
        assert held_book(scored, SHORT, 0.0) is None

    @pytest.mark.parametrize("bad", [(5, 5, 0.3), (5, -1, 0.3), (5, 1, 0.0), (5, 1, 1.1)])
    def test_a_rule_that_cannot_be_followed_is_refused(self, bad) -> None:
        with pytest.raises(ValueError, match="must be"):
            RankingRule(*bad)


class TestTheVerdict:
    @staticmethod
    def judged(ic: float = 0.03, t: float = 4.0, spread: float = 0.01, held: float = 0.05):
        report = FactorReport(
            factor="x",
            horizons=[ICSummary(21, ic, 0.1, 0.3, t, 0.6, 900)],
            quantiles=[QuantileRow(1, 0.0, 9), QuantileRow(5, spread, 9)],
            quantile_horizon=21,
            turnover=0.02,
            names=200,
            sessions=900,
        )
        book = HeldBook(900, 60.0, held + 0.01, held, 2.0, 0.05, 0)
        verdict = judge_ranking(
            Measured(report, book), QUESTION.success_criteria, QUESTION.kill_criteria
        )
        return verdict.status, verdict.reason

    def test_clearing_everything_is_permission_and_not_proof(self) -> None:
        status, reason = self.judged()
        assert status is HypothesisStatus.OPEN
        assert "needs the gauntlet" in reason

    @pytest.mark.parametrize("failing", [{"ic": 0.004}, {"spread": 0.0001}, {"held": -0.001}])
    def test_any_one_failure_closes_it(self, failing) -> None:
        assert self.judged(**failing)[0] is HypothesisStatus.REJECTED

    @pytest.mark.parametrize("middling", [{"ic": 0.012}, {"t": 2.4}])
    def test_short_of_the_bar_is_neither(self, middling) -> None:
        status, reason = self.judged(**middling)
        assert status is HypothesisStatus.OPEN
        assert "neither" in reason

    def test_chance_does_not_clear(self) -> None:
        verdict = ranking.run_ranking_study(
            noisy(80, 400), QUESTION.success_criteria, QUESTION.kill_criteria
        )
        assert "clears" not in verdict.reason

    def test_too_little_history_settles_nothing(self) -> None:
        verdict = ranking.run_ranking_study(
            noisy(30, 40), QUESTION.success_criteria, QUESTION.kill_criteria
        )
        assert verdict.status is HypothesisStatus.OPEN

    def test_the_locked_year_is_never_handed_over(self, monkeypatch, capsys) -> None:
        inside = datetime(2025, 6, 30, 10, tzinfo=UTC)
        locked = datetime(TEST[0].year, TEST[0].month, TEST[0].day, 10, tzinfo=UTC)
        history = pl.DataFrame({"event_time": [inside, locked]})
        seen: list[pl.DataFrame] = []

        def record(given: pl.DataFrame, _names: int) -> None:
            seen.append(given)

        monkeypatch.setattr(ranking, "measure", record)
        monkeypatch.setattr(ranking, "load_panel", lambda _: history)
        success, kill = QUESTION.success_criteria, QUESTION.kill_criteria
        args = resolve.parse_args([])
        assert resolve.resolve_one(history, QUESTION.statement, success, kill, args) is not None
        assert ranking.run([]) == 0
        assert "not enough history" in capsys.readouterr().out
        assert len(seen) == 3
        assert all(given["event_time"].max() == inside for given in seen)
