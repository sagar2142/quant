"""Fundamentals joined to the panel, and the factors built on them — §3.3, §6.

The join is the whole difficulty and it is a point-in-time join. Matching a
March quarter to March reads a filing published in July from a decision made in
April: an enormous distortion that looks like skill rather than like a bug.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import ClassVar

import polars as pl
import pytest

from core.clock import UTC
from quant.research.fundamentals import attach_fundamentals


def panel(days: int = 12, symbol: str = "AAA", isin: str = "INE000A01011") -> pl.DataFrame:
    start = datetime(2026, 3, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "instrument_id": [f"NSE:{isin}"] * days,
            "symbol": [symbol] * days,
            "event_time": [start + timedelta(days=d) for d in range(days)],
            "close": [100.0 + d for d in range(days)],
        }
    )


def store_with(tmp_path, filings: list[dict]):
    from data.store.fundamentals import FundamentalStore

    if filings:
        FundamentalStore(tmp_path).write(pl.DataFrame(filings))
    return tmp_path


def filing(isin="INE000A01011", period_end="2026-02-28", published="2026-03-05", **over):
    row = {
        "isin": isin,
        "symbol": "AAA",
        "company": "AAA Ltd",
        "period_start": datetime.fromisoformat("2025-12-01").date(),
        "period_end": datetime.fromisoformat(period_end).date(),
        "receive_time": datetime.fromisoformat(published).replace(tzinfo=UTC),
        "consolidated": True,
        "audited": False,
        "xbrl_url": "x.xml",
        "revenue": 1000.0,
        "other_income": None,
        "total_income": None,
        "profit_before_tax": None,
        "net_profit": 150.0,
        "eps_basic": 5.0,
        "eps_diluted": 5.0,
    }
    return {**row, **over}


class TestPointInTimeJoin:
    def test_a_filing_is_invisible_before_it_was_published(self, tmp_path) -> None:
        """The distortion this module exists to prevent: a quarter that ended
        in February is not readable until the day it was disseminated."""
        lake = store_with(tmp_path, [filing(published="2026-03-05")])
        joined = attach_fundamentals(panel(), lake).sort("event_time")
        before = joined.filter(pl.col("event_time").dt.date() < datetime(2026, 3, 5).date())
        assert before["net_profit"].null_count() == before.height

    def test_it_becomes_visible_on_the_day_it_was_published(self, tmp_path) -> None:
        """Available to a decision taken on that close, which fills the next
        session -- trading on it, not peeking at it."""
        lake = store_with(tmp_path, [filing(published="2026-03-05")])
        joined = attach_fundamentals(panel(), lake).sort("event_time")
        on_day = joined.filter(pl.col("event_time").dt.date() == datetime(2026, 3, 5).date())
        assert on_day["net_profit"][0] == 150.0

    def test_the_newest_readable_filing_wins(self, tmp_path) -> None:
        lake = store_with(
            tmp_path,
            [
                filing(period_end="2025-11-30", published="2026-03-02", net_profit=100.0),
                filing(period_end="2026-02-28", published="2026-03-08", net_profit=150.0),
            ],
        )
        joined = attach_fundamentals(panel(), lake).sort("event_time")
        last = joined.filter(pl.col("event_time").dt.date() == datetime(2026, 3, 10).date())
        assert last["net_profit"][0] == 150.0

    @pytest.mark.parametrize("parents", ["2026-03-05 18:00", "2026-03-05 20:00", "2026-03-09"])
    def test_the_group_wins_over_its_parent(self, tmp_path, parents: str) -> None:
        """Both are filed for the same quarter, in either order."""
        group = filing(published="2026-03-05 19:00", net_profit=150.0)
        own = filing(published=parents, net_profit=90.0, consolidated=False)
        joined = attach_fundamentals(panel(), store_with(tmp_path, [group, own]))
        assert joined["net_profit"].drop_nulls().unique().to_list() == [150.0]

    def test_the_parents_figures_serve_until_the_groups_arrive(self, tmp_path) -> None:
        own = filing(published="2026-03-04", net_profit=90.0, consolidated=False)
        group = filing(published="2026-03-08", net_profit=150.0)
        joined = attach_fundamentals(panel(), store_with(tmp_path, [own, group])).sort("event_time")
        assert joined["net_profit"].to_list()[2:8] == [None, 90.0, 90.0, 90.0, 90.0, 150.0]

    def test_an_old_quarter_filed_again_is_not_news(self, tmp_path) -> None:
        newest = filing(period_end="2026-02-28", published="2026-03-04", net_profit=150.0)
        again = filing(period_end="2025-11-30", published="2026-03-08", net_profit=100.0)
        joined = attach_fundamentals(panel(), store_with(tmp_path, [newest, again]))
        assert joined["net_profit"].drop_nulls().unique().to_list() == [150.0]

    def test_a_name_with_no_filing_gets_nulls_not_zeros(self, tmp_path) -> None:
        """Zero revenue would rank as the cheapest name in the market."""
        lake = store_with(tmp_path, [filing(isin="INE999Z01011")])
        joined = attach_fundamentals(panel(), lake)
        assert joined["revenue"].null_count() == joined.height

    def test_an_empty_store_returns_the_columns_anyway(self, tmp_path) -> None:
        """A factor built on this scores nothing rather than failing."""
        joined = attach_fundamentals(panel(), tmp_path)
        assert "revenue" in joined.columns
        assert joined["revenue"].null_count() == joined.height

    def test_a_long_stale_filing_is_flagged(self, tmp_path) -> None:
        """A company that stopped reporting keeps its last figures, and the
        staleness is a fact about the company rather than a reason to vanish."""
        lake = store_with(tmp_path, [filing(period_end="2024-06-30", published="2024-08-01")])
        joined = attach_fundamentals(panel(), lake)
        assert bool(joined["filing_stale"][0]) is True
        assert joined["filing_age_days"][0] > 250


class TestFactorGuards:
    def test_the_factors_declare_they_need_fundamentals(self) -> None:
        from quant.research.factors import Factor

        assert Factor.NET_MARGIN.needs_fundamentals
        assert Factor.EARNINGS_YIELD.needs_fundamentals
        assert not Factor.MOMENTUM_12_1.needs_fundamentals

    def test_a_stale_filing_scores_nothing(self, tmp_path) -> None:
        """An earnings yield on figures nobody has confirmed in a year is a
        number about the past wearing the current price."""
        from quant.research.expressions import signal_expression
        from quant.research.factors import Factor

        frame = pl.DataFrame(
            {
                "close": [100.0, 100.0],
                "eps_basic": [5.0, 5.0],
                "revenue": [1000.0, 1000.0],
                "net_profit": [150.0, 150.0],
                "filing_stale": [True, False],
            }
        )
        scored = frame.with_columns(signal_expression(Factor.EARNINGS_YIELD).alias("s"))
        assert scored["s"][0] is None
        assert scored["s"][1] == pytest.approx(0.05)

    def test_non_positive_revenue_scores_nothing(self, tmp_path) -> None:
        """Real filings carry negative revenue -- an NBFC booking a fair-value
        reversal -- and dividing by it produces a sign that means nothing."""
        from quant.research.expressions import signal_expression
        from quant.research.factors import Factor

        frame = pl.DataFrame(
            {
                "close": [100.0, 100.0],
                "eps_basic": [5.0, 5.0],
                "revenue": [-500.0, 1000.0],
                "net_profit": [150.0, 150.0],
                "filing_stale": [False, False],
            }
        )
        scored = frame.with_columns(signal_expression(Factor.NET_MARGIN).alias("s"))
        assert scored["s"][0] is None
        assert scored["s"][1] == pytest.approx(0.15)


class TestStalenessIsActuallyMeasured:
    """`filing_age_days` must measure the *filing*, not the bar.

    The panel carries a `receive_time` of its own and so does a filing. The
    join produced both, polars named the second `receive_time_right`, and the
    age computation went on reading the first -- so every filing measured as
    nought days old and `filing_stale` never fired once. On the live lake that
    hid a median filing age of 587 days: two-year-old fundamentals scoring as
    freshly reported, on a factor whose whole claim is that it reads what the
    market could actually see.
    """

    def test_an_old_filing_is_aged_from_its_own_dissemination(self, tmp_path) -> None:
        # Published thirteen months before the panel starts.
        lake = store_with(tmp_path, [filing(period_end="2025-01-31", published="2025-02-05")])
        joined = attach_fundamentals(panel(), lake).sort("event_time")
        first = joined.row(0, named=True)
        assert first["filing_age_days"] > 365
        assert first["filing_stale"] is True

    def test_a_fresh_filing_is_not_flagged(self, tmp_path) -> None:
        lake = store_with(tmp_path, [filing(published="2026-03-05")])
        joined = attach_fundamentals(panel(), lake).sort("event_time")
        after = joined.filter(pl.col("event_time").dt.date() >= datetime(2026, 3, 5).date())
        assert after["filing_age_days"].max() < 250
        assert not any(after["filing_stale"].to_list())

    def test_the_panel_s_own_receive_time_is_left_alone(self, tmp_path) -> None:
        """The exact collision, reproduced.

        A real panel carries `receive_time` per bar. With the filing's stamp
        under the same name, polars renamed one to `receive_time_right` and the
        age was computed from whichever won -- the bar's, which is the same day
        as the bar, which is why every age came out nought.
        """
        lake = store_with(tmp_path, [filing(published="2025-02-05")])
        with_stamp = panel().with_columns(pl.col("event_time").alias("receive_time"))
        joined = attach_fundamentals(with_stamp, lake).sort("event_time")

        assert "filing_receive_time" in joined.columns
        assert "receive_time_right" not in joined.columns
        # The bar's own stamp survives the join unchanged.
        assert joined["receive_time"][0] == joined["event_time"][0]
        # And the age is the filing's, not the bar's.
        assert joined["filing_age_days"][0] > 365


class TestPerShareFiguresFollowThePrice:
    """A 1:1 bonus on day 6 of 12. The price halves; the company does not."""

    def joined(self, tmp_path, *filings) -> pl.DataFrame:
        from data.corpactions.inferred import adjust_for_inferred_splits

        raw = panel().with_columns(
            pl.Series("close", [100.0] * 6 + [50.0] * 6), pl.lit(1000.0).alias("volume")
        )
        adjusted = adjust_for_inferred_splits(raw, keep_factor=True)
        lake = store_with(tmp_path, list(filings))
        return attach_fundamentals(adjusted, lake).sort("event_time")

    def test_a_future_bonus_does_not_make_the_past_look_cheap(self, tmp_path) -> None:
        """The one that matters. Companies that issue bonuses have mostly gone
        up already, so doubling their earnings yield beforehand is a value
        factor that has read tomorrow's news."""
        frame = self.joined(tmp_path, filing(published="2026-03-02", eps_basic=5.0))
        before = frame.filter(pl.col("event_time").dt.date() == datetime(2026, 3, 4).date())
        # As a reader that day would have computed it: 5 over 100.
        assert before["eps_basic"][0] / before["close"][0] == pytest.approx(0.05)

    def test_an_eps_filed_before_the_bonus_is_restated_after_it(self, tmp_path) -> None:
        frame = self.joined(tmp_path, filing(published="2026-03-02", eps_basic=5.0))
        assert frame["eps_basic"][-1] / frame["close"][-1] == pytest.approx(0.05)

    def test_an_eps_filed_after_the_bonus_is_left_alone(self, tmp_path) -> None:
        frame = self.joined(tmp_path, filing(published="2026-03-10", eps_basic=2.5))
        assert frame["eps_basic"][-1] / frame["close"][-1] == pytest.approx(0.05)

    def test_growth_is_not_a_halving_because_the_shares_doubled(self, tmp_path) -> None:
        frame = self.joined(
            tmp_path,
            filing(period_end="2025-02-28", published="2025-03-05", eps_basic=4.0),
            filing(published="2026-03-10", eps_basic=2.5),
        )
        # 4.00 before the bonus is 2.00 after it, so 2.50 is growth.
        assert frame["eps_prior_year"][-1] == pytest.approx(2.0)

    def test_prices_as_traded_need_no_scaling(self, tmp_path) -> None:
        lake = store_with(tmp_path, [filing(published="2026-03-05")])
        assert attach_fundamentals(panel(), lake)["eps_basic"].drop_nulls().unique().to_list() == [
            5.0
        ]


class TestEarningsSurprise:
    def scored(self, tmp_path, *filings, days: int = 12) -> pl.DataFrame:
        from quant.research.expressions import signal_expression
        from quant.research.factors import Factor

        frame = attach_fundamentals(panel(days), store_with(tmp_path, list(filings)))
        return frame.with_columns(signal_expression(Factor.EARNINGS_SURPRISE).alias("s")).sort(
            "event_time"
        )

    YEAR_AGO: ClassVar[dict[str, object]] = {
        "period_end": "2025-02-28",
        "published": "2025-03-05",
        "eps_basic": 4.0,
    }

    def test_it_is_growth_over_the_price_when_filed(self, tmp_path) -> None:
        frame = self.scored(tmp_path, filing(**self.YEAR_AGO), filing(published="2026-03-05"))
        # 5 - 4, over the close on 5 March. The same on every later session.
        assert frame["s"].drop_nulls().unique().to_list() == pytest.approx([1 / 104])

    def test_without_a_year_ago_there_is_no_surprise(self, tmp_path) -> None:
        frame = self.scored(tmp_path, filing(published="2026-03-05"))
        assert frame["s"].null_count() == frame.height

    def test_a_later_restatement_is_not_read_early(self, tmp_path) -> None:
        """The store keeps the newest version, so the original figure is gone.
        No surprise is the honest answer; one against the restated figure would
        be computed from a document that did not exist yet."""
        frame = self.scored(
            tmp_path,
            filing(**self.YEAR_AGO),
            filing(**{**self.YEAR_AGO, "published": "2026-03-11", "eps_basic": 1.0}),
            filing(published="2026-03-05"),
        )
        on_day = frame.filter(pl.col("event_time").dt.date() == datetime(2026, 3, 6).date())
        assert on_day["s"][0] is None

    def test_a_parent_is_not_compared_with_its_group(self, tmp_path) -> None:
        frame = self.scored(
            tmp_path,
            filing(**self.YEAR_AGO, consolidated=False),
            filing(published="2026-03-05"),
        )
        assert frame["s"].null_count() == frame.height

    def test_old_news_stops_counting(self, tmp_path) -> None:
        frame = self.scored(
            tmp_path, filing(**self.YEAR_AGO), filing(published="2026-03-05"), days=120
        )
        last = frame.filter(pl.col("s").is_not_null())["event_time"].max()
        assert last.date() == datetime(2026, 6, 3).date()
