"""A company's earnings stay its own when its ticker or identifier changes -- §6, §9.

Earnings are compared with those of a year before, so both have to be per the
same share. A company that changed its ticker and split years later used to have
only its later prices adjusted, which read as a collapse in earnings long before
the split: tomorrow's news, and wrong.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl
import pytest

from core.clock import UTC
from quant.research.expressions import signal_expression
from quant.research.factors import Factor, FactorSpec, prepare_panel
from quant.research.fundamentals import attach_fundamentals
from tests.test_fundamental_factors import filing, store_with

OLD, NEW = "INE001A01011", "INE001A01029"
SPEC = FactorSpec(Factor.EARNINGS_SURPRISE, min_adv=0)
START = datetime(2022, 1, 1, 10, tzinfo=UTC)
#: Long enough for each ticker to be kept as a history of its own.
RENAMED, SPLIT, END = 400, 800, 1200


def day(n: int) -> date:
    return (START + timedelta(days=n)).date()


def company(split: float | None = 5.0) -> pl.DataFrame:
    """One that changes its ticker on day 400 and splits, under a new identifier, on 800."""
    after = split or 1.0
    close = [500.0] * SPLIT + [500.0 / after] * (END - SPLIT)
    return pl.DataFrame(
        {
            "event_time": [START + timedelta(days=n) for n in range(END)],
            "instrument_id": [f"NSE:{NEW if split and n >= SPLIT else OLD}" for n in range(END)],
            "symbol": ["BEFORE" if n < RENAMED else "AFTER" for n in range(END)],
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1e6] * SPLIT + [1e6 * after] * (END - SPLIT),
        }
    )


def quarter(n: int, eps: float, isin: str = OLD, year: int = 2022) -> dict:
    """The December quarter of `year`, published on day `n`."""
    return filing(
        isin=isin, period_end=f"{year}-12-31", published=day(n).isoformat(), eps_basic=eps
    )


def surprise(tmp_path, panel: pl.DataFrame, *filings: dict) -> dict[date, float]:
    frame = attach_fundamentals(prepare_panel(panel, SPEC), store_with(tmp_path, list(filings)))
    scored = frame.with_columns(signal_expression(Factor.EARNINGS_SURPRISE).alias("s"))
    return dict(
        scored.drop_nulls("s").sort("event_time").select(pl.col("event_time").dt.date(), "s").rows()
    )


class TestAcrossAChangeOfTicker:
    #: Published under the first ticker, and a year later under the second.
    SAME = (quarter(395, 10.0, year=2021), quarter(760, 10.0))

    def test_level_earnings_are_level_whatever_was_split_later(self, tmp_path) -> None:
        found = surprise(tmp_path, company(), *self.SAME)
        assert found[day(765)] == pytest.approx(0.0)

    def test_a_split_yet_to_come_changes_nothing_before_it(self, tmp_path) -> None:
        """The check on the final test that found this: change what comes later
        and no earlier score may move."""
        grew = (quarter(395, 8.0, year=2021), quarter(760, 10.0))
        with_split = surprise(tmp_path / "a", company(), *grew)
        without = surprise(tmp_path / "b", company(split=None), *grew)
        earlier = [n for n in with_split if n < day(SPLIT)]
        assert len(earlier) == SPLIT - 760
        for n in earlier:
            assert with_split[n] == pytest.approx(without[n])
        assert with_split[day(765)] == pytest.approx(2.0 / 500.0)


class TestAcrossAChangeOfIdentifier:
    def test_filings_still_under_the_old_identifier_are_found(self, tmp_path) -> None:
        """306 companies filed under one they no longer traded under."""
        found = surprise(
            tmp_path, company(), quarter(500, 5.0, year=2021), quarter(900, 2.0, isin=OLD)
        )
        # 5.00 before one became five is 1.00 after it.
        assert found[day(905)] == pytest.approx((2.0 - 1.0) / 100.0)

    def test_a_year_ago_is_found_under_the_identifier_it_was_filed_under(self, tmp_path) -> None:
        found = surprise(
            tmp_path, company(), quarter(500, 5.0, year=2021), quarter(900, 2.0, isin=NEW)
        )
        assert found[day(905)] == pytest.approx((2.0 - 1.0) / 100.0)

    def test_a_filing_listed_under_an_identifier_to_come_is_on_the_old_count(
        self, tmp_path
    ) -> None:
        """NSE lists some old filings under the identifier a company has now."""
        found = surprise(
            tmp_path, company(), quarter(500, 5.0, isin=NEW, year=2021), quarter(900, 2.0, isin=NEW)
        )
        assert found[day(905)] == pytest.approx((2.0 - 1.0) / 100.0)


class TestWhatComesBack:
    def test_each_row_keeps_the_name_it_traded_under(self, tmp_path) -> None:
        panel = company()
        frame = attach_fundamentals(prepare_panel(panel, SPEC), store_with(tmp_path, [filing()]))
        key = ["event_time", "instrument_id", "symbol"]
        assert frame.sort("event_time").select(key).equals(panel.select(key))
        assert "company_id" not in frame.columns
        assert "listed_as" not in frame.columns

    def test_returns_are_what_they_were(self) -> None:
        """Only one number for a whole ticker changed, which no return can see."""
        ours = prepare_panel(company(), SPEC)
        usual = prepare_panel(company(), FactorSpec(Factor.REVERSAL_5D, min_adv=0))
        move = pl.col("close").pct_change().over("symbol")
        both = [frame.sort("event_time").select(move).to_series() for frame in (ours, usual)]
        assert both[0].drop_nulls().to_list() == pytest.approx(both[1].drop_nulls().to_list())
