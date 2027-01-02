"""Holding the best-scored shares, and what they are measured against -- §5.4, §6."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import polars as pl
import pytest

from core.clock import as_decision_time
from core.instruments import InstrumentId
from data.universe.moving import MovingList
from quant.research.relative import average_of_list, dealt
from quant.strategies.base import MarketView
from quant.strategies.signal import ForwardLeakError
from quant.strategies.top_scores import TopScores
from tests.test_ranking import START, bars, frame

STAMP = {"event_time": pl.Datetime("us", "UTC")}


def day(t: int) -> datetime:
    return START + timedelta(days=t)


def name(symbol: str) -> InstrumentId:
    return InstrumentId(f"NSE:INE{symbol}")


def scored(rows: dict[tuple[int, str], float]) -> pl.DataFrame:
    """Scores by session number and symbol."""
    return pl.DataFrame(
        {
            "event_time": [day(t) for t, _ in rows],
            "instrument_id": [str(name(symbol)) for _, symbol in rows],
            "signal": list(rows.values()),
        },
        schema_overrides=STAMP,
    )


def view(t: int, offered: str) -> MarketView:
    return MarketView(
        as_of=as_decision_time(day(t) + timedelta(hours=9)),
        history=frame(*(bars(symbol, dict.fromkeys(range(t + 1), 100.0)) for symbol in offered)),
        universe=tuple(name(symbol) for symbol in offered),
    )


def held(strategy: TopScores, seen: MarketView) -> dict[str, Decimal]:
    return {str(key)[-1]: weight for key, weight in strategy.generate(seen).weights.items()}


def best(scores: pl.DataFrame, top: str = "0.5", cap: str = "1") -> TopScores:
    return TopScores(scores, top_fraction=Decimal(top), max_position=Decimal(cap))


class TestTheSharesHeld:
    def test_the_best_scored_fraction_in_equal_amounts(self) -> None:
        scores = scored({(5, "A"): 1.0, (5, "B"): 4.0, (5, "C"): 3.0, (5, "D"): 2.0})
        assert held(best(scores), view(5, "ABCD")) == {"B": Decimal("0.5"), "C": Decimal("0.5")}

    def test_a_score_that_expired_is_not_carried_forward(self) -> None:
        """A company that stopped reporting would have kept its place for years."""
        scores = scored({(4, "A"): 9.0, (4, "B"): 1.0, (5, "B"): 1.0})
        assert held(best(scores), view(4, "AB")) == {"A": Decimal(1)}
        assert held(best(scores), view(5, "AB")) == {"B": Decimal(1)}

    def test_a_score_from_a_later_session_is_not_seen(self) -> None:
        scores = scored({(4, "B"): 1.0, (6, "A"): 9.0, (6, "B"): 1.0})
        assert held(best(scores), view(5, "AB")) == {"B": Decimal(1)}

    def test_a_share_off_the_list_is_not_bought(self) -> None:
        scores = scored({(5, "A"): 9.0, (5, "B"): 1.0})
        assert held(best(scores), view(5, "B")) == {"B": Decimal(1)}

    def test_a_tie_is_broken_the_same_way_every_time(self) -> None:
        rows = {(5, symbol): 1.0 for symbol in "DCBA"}
        backwards = dict(reversed(rows.items()))
        for scores in (scored(rows), scored(backwards)):
            assert set(held(best(scores), view(5, "ABCD"))) == {"A", "B"}

    def test_a_score_that_is_not_a_number_is_no_score(self) -> None:
        scores = scored({(5, "A"): float("nan"), (5, "B"): 1.0})
        assert held(best(scores, "1"), view(5, "AB")) == {"B": Decimal(1)}

    def test_nothing_is_held_before_the_first_score(self) -> None:
        assert held(best(scored({(6, "A"): 1.0})), view(5, "A")) == {}

    def test_no_share_is_more_than_its_limit(self) -> None:
        scores = scored({(5, "A"): 1.0, (5, "B"): 2.0})
        assert held(best(scores, cap="0.1"), view(5, "AB")) == {"B": Decimal("0.1")}

    def test_a_table_with_later_returns_in_it_is_refused(self) -> None:
        with pytest.raises(ForwardLeakError):
            best(scored({(5, "A"): 1.0}).with_columns(pl.lit(0.1).alias("fwd_21d")))

    @pytest.mark.parametrize("top", ["0", "1.1"])
    def test_a_fraction_that_means_nothing_is_refused(self, top: str) -> None:
        with pytest.raises(ValueError, match="top_fraction"):
            best(scored({(5, "A"): 1.0}), top)


def listed(*evenings: str) -> MovingList:
    """The list published each evening, from session 0."""
    return MovingList(
        known_from=tuple(day(t) for t in range(len(evenings))),
        lists=tuple(tuple(name(symbol) for symbol in members) for members in evenings),
    )


class TestTheAverage:
    def test_it_is_the_plain_average_of_what_each_did(self) -> None:
        prices = frame(bars("A", {0: 100, 1: 110}), bars("B", {0: 100, 1: 98}))
        found = average_of_list(prices, listed("AB", "AB"), [day(0), day(1)])
        assert found == pytest.approx([0.04])

    def test_a_day_counts_the_list_of_the_evening_before(self) -> None:
        """A share joins the list because it rose. That rise was nobody's to have."""
        prices = frame(bars("A", {0: 100, 1: 100, 2: 100}), bars("B", {0: 100, 1: 150, 2: 165}))
        found = average_of_list(prices, listed("A", "AB", "AB"), [day(0), day(1), day(2)])
        assert found == pytest.approx([0.0, 0.05])

    def test_a_share_that_did_not_trade_is_unchanged_and_then_catches_up(self) -> None:
        prices = frame(bars("A", {0: 100, 2: 120}), bars("B", {0: 100, 1: 100, 2: 100}))
        found = average_of_list(prices, listed("AB", "AB", "AB"), [day(0), day(1), day(2)])
        assert found == pytest.approx([0.0, 0.1])

    def test_an_empty_list_earns_nothing(self) -> None:
        prices = frame(bars("A", {0: 100, 1: 110, 2: 121}))
        found = average_of_list(prices, listed("", "A", "A"), [day(0), day(1), day(2)])
        assert found == pytest.approx([0.0, 0.1])


class TestScoresDealtAtRandom:
    #: Ten shares, each with a filing that counted for a while and then a newer one.
    SCORES = scored(
        {
            (t, symbol): float(i + 10 * (t >= 6))
            for i, symbol in enumerate("ABCDEFGHIJ")
            for t in range(3, 9)
        }
    )

    def test_the_same_shares_are_scored_on_the_same_days(self) -> None:
        key = ["event_time", "instrument_id"]
        assert dealt(self.SCORES, 7).select(key).equals(self.SCORES.select(key))

    def test_the_same_scores_are_handed_out_and_to_other_shares(self) -> None:
        found = dealt(self.SCORES, 7)
        assert sorted(found["signal"]) == sorted(self.SCORES["signal"])
        assert found["signal"].to_list() != self.SCORES["signal"].to_list()

    def test_a_filing_keeps_one_score_for_as_long_as_it_counts(self) -> None:
        """Dealing afresh each day would trade far more than the real thing."""
        both = self.SCORES.with_columns(dealt(self.SCORES, 7)["signal"].alias("new"))
        per_filing = both.group_by("instrument_id", "signal").agg(pl.col("new").n_unique())
        assert per_filing["new"].max() == 1

    def test_the_seed_decides(self) -> None:
        assert dealt(self.SCORES, 7).equals(dealt(self.SCORES, 7))
        assert not dealt(self.SCORES, 7).equals(dealt(self.SCORES, 8))

    def test_what_was_known_about_the_share_is_gone(self) -> None:
        rows = {(3, f"{i:03d}"): float(i) for i in range(400)}
        before = scored(rows)
        after = dealt(before, 7)
        linked = np.corrcoef(before["signal"].to_numpy(), after["signal"].to_numpy())[0, 1]
        assert abs(linked) < 0.15
