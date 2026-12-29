"""Inferring splits from the price series (§9).

The risk runs both ways and the tests are split accordingly: a missed split
leaves a fake -50% return in every factor computed from it, and an over-eager
inference silently rewrites a real crash into something that never happened.
The second is worse, so most of these test what the inference declines to do.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from core.clock import UTC
from data.corpactions.inferred import (
    RATIO_TOLERANCE,
    SUSPECT_MOVE,
    adjust_for_inferred_splits,
    inferred_split_factors,
)


def series(closes: dict[str, list[float]], volume: float = 1e6) -> pl.DataFrame:
    length = len(next(iter(closes.values())))
    times = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(length)]
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "event_time": times,
                    "symbol": [symbol] * length,
                    "close": prices,
                    "volume": [volume] * length,
                },
                schema_overrides={"event_time": pl.Datetime("us", "UTC")},
            )
            for symbol, prices in closes.items()
        ]
    )


def with_split(ratio: float, n: int = 40, at: int = 20) -> list[float]:
    """A flat series that splits once."""
    return [100.0 if i < at else 100.0 * ratio for i in range(n)]


class TestDetection:
    def test_a_one_for_one_bonus_is_found(self):
        """The commonest case, and the one that reads as -50%."""
        adjusted = adjust_for_inferred_splits(series({"AAA": with_split(0.5)}))
        closes = adjusted["close"].to_list()
        # Continuous across the event: no -50% step remains.
        assert closes[19] == pytest.approx(closes[20])

    @pytest.mark.parametrize("ratio", [0.5, 0.2, 0.25, 1 / 3, 0.1])
    def test_common_ratios_are_found(self, ratio):
        adjusted = adjust_for_inferred_splits(series({"AAA": with_split(ratio)}))
        closes = adjusted["close"].to_list()
        assert closes[19] == pytest.approx(closes[20], rel=1e-6)

    def test_a_reverse_split_is_found(self):
        adjusted = adjust_for_inferred_splits(series({"AAA": with_split(5.0)}))
        closes = adjusted["close"].to_list()
        assert closes[19] == pytest.approx(closes[20], rel=1e-6)

    def test_the_series_becomes_continuous_end_to_end(self):
        """The number that matters: total return across the event."""
        raw = series({"AAA": with_split(0.5)})
        adjusted = adjust_for_inferred_splits(raw)
        total = adjusted["close"].to_list()[-1] / adjusted["close"].to_list()[0] - 1
        assert total == pytest.approx(0.0, abs=1e-9)


class TestRestraint:
    """What it declines to do. A rewritten real crash is worse than a fake one
    left in, because nothing downstream can tell it happened."""

    def test_a_genuine_crash_is_left_alone(self):
        """-38% matches no plausible split ratio."""
        crash = [100.0 if i < 20 else 62.0 for i in range(40)]
        adjusted = adjust_for_inferred_splits(series({"AAA": crash}))
        assert adjusted["close"].to_list() == crash

    def test_a_move_below_the_threshold_is_left_alone(self):
        gentle = [100.0 if i < 20 else 100.0 * (1 - SUSPECT_MOVE / 2) for i in range(40)]
        adjusted = adjust_for_inferred_splits(series({"AAA": gentle}))
        assert adjusted["close"].to_list() == gentle

    def test_a_near_miss_ratio_is_left_alone(self):
        """Just outside the tolerance band around 1:2."""
        ratio = 0.5 * (1 - RATIO_TOLERANCE * 4)
        prices = with_split(ratio)
        adjusted = adjust_for_inferred_splits(series({"AAA": prices}))
        assert adjusted["close"].to_list() == prices

    def test_an_untouched_name_keeps_every_price(self):
        rising = [100.0 * (1.01**i) for i in range(40)]
        adjusted = adjust_for_inferred_splits(series({"AAA": rising}))
        assert adjusted["close"].to_list() == pytest.approx(rising)

    def test_factors_are_one_where_nothing_happened(self):
        framed = inferred_split_factors(series({"AAA": [100.0] * 30}))
        assert set(framed["split_factor"].to_list()) == {1.0}


class TestTheOpeningPrice:
    """NSE takes no opening order more than a fifth from the last close."""

    @staticmethod
    def bars(before: float, opened: float, closed: float, missed: int = 0) -> pl.DataFrame:
        """Flat at `before`, then one session that opens and closes elsewhere.

        A second share trades throughout, so days the first one missed exist.
        """
        days = [*range(20), 20 + missed]
        first = {"day": days, "open": [before] * 20 + [opened], "close": [before] * 20 + [closed]}
        every = [*range(20 + missed + 1)]
        steady = {"day": every, "open": [50.0] * len(every), "close": [50.0] * len(every)}
        return pl.concat(
            pl.DataFrame(rows).select(
                (pl.lit(datetime(2024, 1, 1, tzinfo=UTC)) + pl.duration(days="day")).alias(
                    "event_time"
                ),
                pl.lit(name).alias("symbol"),
                "open",
                "close",
                pl.lit(1e6).alias("volume"),
            )
            for name, rows in (("AAA", first), ("STEADY", steady))
        )

    def change(self, *args: float, missed: int = 0) -> float:
        adjusted = adjust_for_inferred_splits(self.bars(*args, missed=missed))
        closes = adjusted.filter(pl.col("symbol") == "AAA")["close"].to_list()
        return closes[-1] / closes[-2] - 1

    @pytest.mark.parametrize(
        ("opened", "closed", "really"),
        [
            (102.0, 105.0, 0.05),  # Tata Steel, ten for one, up on the day
            (337.0, 350.0, 0.05),  # BSE, two bonus shares for each one held
            (674.0, 680.0, 0.02),  # Oil India, one for two: a fall of a third
            (755.0, 763.0, 763 / 750 - 1),  # Wipro, one for three
        ],
    )
    def test_a_split_is_found_on_a_day_the_share_also_moved(self, opened, closed, really) -> None:
        assert self.change(1000.0, opened, closed) == pytest.approx(really, abs=1e-9)

    def test_a_demerger_is_not_a_loss(self) -> None:
        """No ratio fits, so the open is where the holder starts again."""
        assert self.change(1000.0, 548.0, 552.0) == pytest.approx(552 / 548 - 1)

    def test_a_crash_during_the_day_is_real_whatever_it_happens_to_equal(self) -> None:
        """A share that opened near its last close and then halved lost half its
        value. On closing prices alone that is a one-for-one bonus."""
        assert self.change(1000.0, 900.0, 500.0) == pytest.approx(-0.5)

    @pytest.mark.parametrize("opened", [800.0, 1200.0])
    def test_opening_at_the_limit_is_a_real_move(self, opened) -> None:
        assert self.change(1000.0, opened, opened) == pytest.approx(opened / 1000 - 1)

    def test_a_share_worth_a_few_ticks_can_open_anywhere(self) -> None:
        assert self.change(0.20, 0.15, 0.15) == pytest.approx(-0.25)

    def test_a_share_back_after_weeks_away_is_judged_on_its_close(self) -> None:
        assert self.change(1000.0, 620.0, 620.0, missed=15) == pytest.approx(-0.38)
        assert self.change(1000.0, 500.0, 500.0, missed=15) == pytest.approx(0.0)

    def test_a_large_rise_at_the_open_is_left_to_the_close(self) -> None:
        assert self.change(1000.0, 1300.0, 1310.0) == pytest.approx(0.31)
        assert self.change(1000.0, 5050.0, 5000.0) == pytest.approx(0.0)


class TestMultipleNames:
    def test_names_do_not_contaminate_each_other(self):
        """The step between the last bar of one name and the first of the next
        is not a price move."""
        frame = series({"AAA": [100.0] * 30, "BBB": [500.0] * 30})
        adjusted = adjust_for_inferred_splits(frame)
        by_symbol = adjusted.group_by("symbol").agg(pl.col("close").n_unique().alias("distinct"))
        assert set(by_symbol["distinct"].to_list()) == {1}

    def test_one_name_splitting_leaves_the_other_alone(self):
        frame = series({"SPLIT": with_split(0.5), "CLEAN": [100.0] * 40})
        adjusted = adjust_for_inferred_splits(frame)
        clean = adjusted.filter(pl.col("symbol") == "CLEAN")["close"].to_list()
        assert clean == [100.0] * 40


class TestVolume:
    def test_volume_moves_the_other_way(self):
        """More shares outstanding, more traded. Traded *value* is what stays
        invariant, and a liquidity filter straddling a split depends on it."""
        adjusted = adjust_for_inferred_splits(series({"AAA": with_split(0.5)}))
        volumes = adjusted["volume"].to_list()
        assert volumes[0] == pytest.approx(volumes[-1] * 2)

    def test_traded_value_is_continuous_on_a_realistic_split(self):
        """Real volume roughly doubles at a 1:2 split — twice the shares
        changing hands for the same rupees. A fixture holding volume constant
        across the event is not a split, and asserting value invariance on it
        would be testing the fixture.
        """
        length = 40
        times = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(length)]
        frame = pl.DataFrame(
            {
                "event_time": times,
                "symbol": ["AAA"] * length,
                "close": with_split(0.5, length),
                "volume": [1e6 if i < 20 else 2e6 for i in range(length)],
            },
            schema_overrides={"event_time": pl.Datetime("us", "UTC")},
        )
        adjusted = adjust_for_inferred_splits(frame)
        values = (adjusted["close"] * adjusted["volume"]).to_list()
        assert values[0] == pytest.approx(values[-1])


class TestEdges:
    def test_an_empty_panel_is_safe(self):
        empty = pl.DataFrame(
            {"event_time": [], "symbol": [], "close": [], "volume": []},
            schema={
                "event_time": pl.Datetime("us", "UTC"),
                "symbol": pl.String,
                "close": pl.Float64,
                "volume": pl.Float64,
            },
        )
        assert adjust_for_inferred_splits(empty).height == 0

    def test_a_single_bar_is_safe(self):
        adjusted = adjust_for_inferred_splits(series({"AAA": [100.0]}))
        assert adjusted["close"].to_list() == [100.0]

    def test_two_splits_compound(self):
        """A name that splits twice is scaled by both, not the later one only."""
        prices = [100.0] * 10 + [50.0] * 10 + [25.0] * 10
        adjusted = adjust_for_inferred_splits(series({"AAA": prices}))
        closes = adjusted["close"].to_list()
        assert closes[0] == pytest.approx(closes[-1])
