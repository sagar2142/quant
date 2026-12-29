"""A company stays itself through splits and new identifiers (§9)."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest

from core.clock import UTC
from core.instruments import InstrumentId
from data.corpactions.continuity import follow_companies

T0 = datetime(2024, 1, 1, 10, tzinfo=UTC)
OLD, NEW = InstrumentId("NSE:INE001A01011"), InstrumentId("NSE:INE001A01029")
STEADY = InstrumentId("NSE:INE002A01011")


def bars(
    name: str, symbol: str, closes: list[float], start: int = 0, volume: float = 1e6
) -> pl.DataFrame:
    days = [T0 + timedelta(days=start + n) for n in range(len(closes))]
    return pl.DataFrame(
        {
            "event_time": days,
            "receive_time": [day + timedelta(hours=2, minutes=30) for day in days],
            "instrument_id": name,
            "symbol": symbol,
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": volume,
        }
    )


@pytest.fixture
def renumbered() -> pl.DataFrame:
    """Ten rupee shares split into one rupee ones, under a new identifier."""
    return pl.concat(
        [
            bars(OLD, "SPLIT", [1000.0, 1010.0, 1020.0]),
            bars(NEW, "SPLIT", [102.0, 103.0, 104.0], start=3, volume=1e7),
            bars(STEADY, "STEADY", [50.0] * 6),
        ]
    )


class TestOneCompanyOneLine:
    def test_the_new_identifier_carries_the_old_ones_past(self, renumbered) -> None:
        found = follow_companies(renumbered)
        assert found.now_called == {OLD: NEW}
        line = found.adjusted.filter(pl.col("instrument_id") == NEW).sort("event_time")
        assert line["close"].to_list() == pytest.approx([100, 101, 102, 102, 103, 104])

    def test_what_was_paid_is_left_alone(self, renumbered) -> None:
        traded = follow_companies(renumbered).traded.filter(pl.col("instrument_id") == NEW)
        assert traded.sort("event_time")["close"].to_list() == [1000, 1010, 1020, 102, 103, 104]

    def test_the_identifier_of_the_day_is_kept_for_filings(self, renumbered) -> None:
        traded = follow_companies(renumbered).traded.filter(pl.col("instrument_id") == NEW)
        assert traded.sort("event_time")["listed_as"].to_list() == [OLD] * 3 + [NEW] * 3

    def test_preparing_twice_changes_nothing(self, renumbered) -> None:
        once = follow_companies(renumbered)
        again = follow_companies(once.traded)
        assert again.traded.equals(once.traded)
        assert again.adjusted.equals(once.adjusted)

    def test_the_split_is_dated_to_the_first_session_at_the_new_price(self, renumbered) -> None:
        splits = follow_companies(renumbered).splits
        assert [(a.ex_date, a.ratio) for a in splits.for_instrument(NEW)] == [
            (T0 + timedelta(days=3), Decimal("10.0"))
        ]
        assert not splits.for_instrument(STEADY)

    def test_what_changed_hands_is_the_same_money(self, renumbered) -> None:
        found = follow_companies(renumbered)
        value = pl.col("close") * pl.col("volume")
        assert found.adjusted.select(value).to_series().to_list() == pytest.approx(
            found.traded.select(value).to_series().to_list()
        )

    def test_a_company_that_changes_its_name_is_followed_too(self) -> None:
        """A split after a rename left the earlier prices where they were."""
        panel = pl.concat(
            [bars(OLD, "BEFORE", [100.0] * 3), bars(OLD, "AFTER", [100.0, 50.0, 50.0], start=3)]
        )
        assert follow_companies(panel).adjusted["close"].to_list() == pytest.approx([50.0] * 6)

    def test_a_third_of_a_share_comes_out_whole(self) -> None:
        panel = bars(OLD, "SPLIT", [300.0, 300.0, 100.0, 100.0])
        (split,) = follow_companies(panel).splits.for_instrument(OLD)
        assert 300 * split.ratio == 900


class TestTwoCompaniesStayTwo:
    def test_a_ticker_both_wore_does_not_join_them_while_both_trade(self) -> None:
        panel = pl.concat(
            [
                bars(OLD, "SHARED", [100.0] * 3),
                bars(NEW, "SHARED", [90.0] * 3, start=3),
                bars(OLD, "MOVED", [100.0] * 3, start=3),
            ]
        )
        assert follow_companies(panel).now_called == {}

    def test_an_empty_panel_is_an_empty_answer(self, renumbered) -> None:
        found = follow_companies(renumbered.clear())
        assert found.traded.is_empty()
        assert not len(found.splits)
