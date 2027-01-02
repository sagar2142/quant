"""The account the final test is run on -- MASTER_PLAN §5.4, §12.7.

Its comparison is the whole test, so most of these hold it to being fair: an
account with no opinion has to come out level with the average.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

import numpy as np
import polars as pl
import pytest

from apps.cli import fair_account
from apps.cli.fair_account import (
    CASH,
    CHOICES,
    EVERY,
    FIRST_FULL_DAY,
    TOP,
    first_evening,
    run_top_scores,
    scores_by_share,
    stretch,
)
from apps.cli.panels import Panel, build_panel
from apps.cli.questions_sixth import FAIR_QUESTION, SIXTH_ROUND
from quant.research.factors import Factor
from tests.test_ranking import START, bars, frame

NAMES = [f"S{i:02d}" for i in range(20)]
SESSIONS = 130
DECIDED = 60
(QUESTION,) = SIXTH_ROUND


def day(t: int) -> datetime:
    return START + timedelta(days=t)


def market(jump: float = 0.0, seed: int = 11) -> pl.DataFrame:
    """Shares that wander, all of which open `jump` up on the morning of the first buying."""
    rng = np.random.default_rng(seed)
    paths = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, (SESSIONS, len(NAMES))), axis=0))
    paths[DECIDED + 1 :] *= 1 + jump
    return frame(*(bars(name, dict(enumerate(paths[:, i]))) for i, name in enumerate(NAMES)))


def panel_of(history: pl.DataFrame) -> Panel:
    built = build_panel(history, CHOICES)
    assert built is not None
    return built


def flat(panel: Panel, names: list[str] | None = None) -> pl.DataFrame:
    """The same score for everything, which is no opinion."""
    rows = panel.history.select("event_time", "instrument_id", "symbol")
    if names is not None:
        rows = rows.filter(pl.col("symbol").is_in(names))
    return rows.select("event_time", "instrument_id", pl.lit(1.0).alias("signal"))


class TestTheQuestionAndTheAccountAgree:
    def test_the_numbers_are_the_ones_registered(self) -> None:
        """Changing one asks another question. Ask that one; do not edit this."""
        assert (200, Decimal("0.2"), 21, Decimal(1_000_000)) == (CHOICES, TOP, EVERY, CASH)
        assert QUESTION.statement.startswith(FAIR_QUESTION)
        assert "Of the 200 most traded shares, the fifth" in QUESTION.statement
        assert "ten lakh rupees" in QUESTION.prediction
        assert "every 21 sessions" in QUESTION.prediction


class TestTheComparisonIsFair:
    def test_holding_the_whole_list_comes_out_level_with_it(self) -> None:
        panel = panel_of(market())
        ran = stretch(panel, day(DECIDED))
        everything = run_top_scores(ran.panel, flat(panel), top=Decimal(1), cost=Decimal(0))
        gain = ran.gain(everything, ran.average())
        assert abs(gain.mean()) < 0.0003
        assert np.corrcoef(gain + ran.average(), ran.average())[0, 1] > 0.99

    def test_a_night_nobody_could_have_held_is_not_counted(self) -> None:
        """It decides in the evening and buys next morning. The average was once
        counted from that evening, and a market that opened 3% up put every
        account 3% behind before it had bought anything."""
        quiet, jumped = panel_of(market()), panel_of(market(jump=0.10))
        gains = []
        for panel in (quiet, jumped):
            ran = stretch(panel, day(DECIDED))
            returns = run_top_scores(ran.panel, flat(panel), top=Decimal(1), cost=Decimal(0))
            assert ran.average().max() < 0.05
            gains.append(ran.gain(returns, ran.average()).sum())
        assert gains[0] == pytest.approx(gains[1], abs=0.005)

    def test_the_account_is_in_shares_from_the_first_day_counted(self) -> None:
        panel = panel_of(market())
        ran = stretch(panel, day(DECIDED))
        returns = run_top_scores(ran.panel, flat(panel), cost=Decimal(0))
        assert returns[0] == 0
        assert np.all(returns[FIRST_FULL_DAY - 1 :] != 0)

    def test_costs_are_the_accounts_to_earn_back(self) -> None:
        panel = panel_of(market())
        ran = stretch(panel, day(DECIDED))
        free, paid = (
            run_top_scores(ran.panel, flat(panel), cost=Decimal(cost)).sum() for cost in (0, 3)
        )
        assert paid < free

    def test_returns_of_another_length_are_refused(self) -> None:
        ran = stretch(panel_of(market()), day(DECIDED))
        with pytest.raises(ValueError, match="days"):
            ran.gain([0.0, 0.1], ran.average())

    def test_a_smaller_list_has_its_own_average(self) -> None:
        panel = panel_of(market())
        ran = stretch(panel, day(DECIDED))
        members = panel.shown.members
        assert members is not None
        one = panel.universe[:1]
        alone = ran.average(members.only(one))
        closes = ran.prices.filter(pl.col("instrument_id") == one[0]).sort("event_time")
        moves = closes["close"].pct_change().to_numpy()[DECIDED + FIRST_FULL_DAY :]
        assert alone == pytest.approx(moves)


class TestTheStretch:
    def test_the_first_decision_is_on_the_evening_asked_for(self) -> None:
        """Only the shares scored that evening are ever held."""
        panel = panel_of(market())
        ran = stretch(panel, day(DECIDED))
        assert ran.sessions[:2] == (day(DECIDED - 1), day(DECIDED))
        only_then = flat(panel).filter(pl.col("event_time") == day(DECIDED))
        assert np.any(run_top_scores(ran.panel, only_then) != 0)

    def test_it_ends_where_it_is_told(self) -> None:
        until = day(DECIDED + 30).date()
        ran = stretch(panel_of(market()), day(DECIDED), until)
        assert ran.sessions[-1].date() == until
        assert ran.panel.history["event_time"].max() == ran.sessions[-1]


class TestWhenItStarts:
    def test_it_waits_until_half_the_list_is_scored(self) -> None:
        panel = panel_of(market())
        few, half = flat(panel, NAMES[:9]), flat(panel, NAMES[:10])
        scores = pl.concat(
            [
                few.filter(pl.col("event_time") < day(70)),
                half.filter(pl.col("event_time") >= day(70)),
            ]
        )
        assert first_evening(panel, scores) == day(70)

    def test_a_score_nobody_can_use_is_refused(self) -> None:
        panel = panel_of(market())
        with pytest.raises(ValueError, match="half"):
            first_evening(panel, flat(panel, NAMES[:9]))


class TestWhoseScoreItIs:
    def test_scores_come_back_under_the_identity_a_share_has_now(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        panel = panel_of(market())
        by_symbol = panel.history.select("event_time", "symbol", pl.lit(2.0).alias("signal"))
        monkeypatch.setattr(fair_account, "factor_scores", lambda *_: by_symbol)
        found = scores_by_share(panel, Factor.EARNINGS_SURPRISE)
        assert found.columns == ["event_time", "instrument_id", "signal"]
        assert set(found["instrument_id"]) == set(panel.universe)
        assert found.height == panel.history.height
        assert found["event_time"].min().date() == date(2022, 1, 3)
