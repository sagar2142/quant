"""The market every backtest is run in (§M2, §9, §14).

A backtest of the evening algorithm reported +18.5% a year. With the list each
evening really had, prices free of splits and splits applied to the account, the
same algorithm over the same years made +4.6%. These hold those three apart.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest

from apps.cli.panels import Panel, build_panel, nse_instrument, with_dividends
from apps.cli.runs import build_market, corrupt_future
from core.clock import UTC
from core.instruments import InstrumentId
from data.corpactions.actions import ActionType, CorporateAction, CorporateActionBook
from data.universe.moving import MovingList, moving_list
from data.universe.pit import UniverseSpec
from engine.backtest import BacktestConfig, BacktestEngine, BacktestResult, Shown
from engine.backtest.overnight import apply_overnight, in_new_shares
from quant.strategies.base import MarketView, Strategy, StrategySpec, TargetWeights
from quant.strategies.baselines import BuyAndHold, CrossSectionalMomentum
from tests.test_continuity import NEW, OLD, STEADY, T0, bars

A, B, C = (InstrumentId(f"NSE:INE10{n}A01011") for n in range(3))


class Watching(Strategy):
    """Buys nothing and writes down what it was shown."""

    def __init__(self) -> None:
        super().__init__(StrategySpec("watching", "any", "1d", lookback=1))
        self.offered: list[tuple[InstrumentId, ...]] = []

    def generate(self, view: MarketView) -> TargetWeights:
        self.offered.append(view.universe)
        return TargetWeights(view.as_of, {})


def replay(panel: Panel, strategy: Strategy) -> BacktestResult:
    engine = BacktestEngine(strategy, build_market(panel), BacktestConfig())
    return engine.run(panel.history, universe=panel.universe, shown=panel.shown)


class TestTheListMoves:
    @pytest.fixture
    def changing(self) -> pl.DataFrame:
        """B is large and dies away; C is nothing and becomes large."""
        fading = pl.concat(
            [bars(B, "B", [100.0] * 40, volume=9e6), bars(B, "B", [100.0] * 60, 40, volume=2e4)]
        )
        rising = pl.concat(
            [bars(C, "C", [100.0] * 40, volume=2e4), bars(C, "C", [100.0] * 60, 40, volume=9e6)]
        )
        return pl.concat([bars(A, "A", [100.0] * 100, volume=5e6), fading, rising])

    def test_each_evening_has_the_list_it_had(self, changing) -> None:
        found = moving_list(changing, UniverseSpec(top_n=2, lookback_days=20, min_sessions=5))
        assert found.at(T0 + timedelta(days=30)) == (B, A)
        assert found.at(T0 + timedelta(days=90)) == (C, A)
        assert found.everyone == (A, B, C)
        assert found.longest == 2

    def test_a_list_is_not_known_before_its_prices_are_published(self, changing) -> None:
        """Trading stops hours before the day's file appears."""
        found = moving_list(changing, UniverseSpec(top_n=2, lookback_days=5, min_sessions=5))
        first = T0 + timedelta(days=4)
        assert found.at(first) == ()
        assert found.at(first + timedelta(hours=3)) == (B, A)

    def test_later_prices_do_not_change_an_earlier_list(self, changing) -> None:
        spec = UniverseSpec(top_n=2, lookback_days=20, min_sessions=5)
        cut = T0 + timedelta(days=50)
        whole = moving_list(changing, spec)
        early = moving_list(changing.filter(pl.col("event_time") < cut), spec)
        assert whole.lists[: len(early.lists)] == early.lists

    def test_the_strategy_is_offered_the_list_of_that_evening(self, changing) -> None:
        """Handed C from the first day, it would have bought what later rose."""
        panel = build_panel(changing, 2)
        assert panel is not None
        watching = Watching()
        replay(panel, watching)
        assert set(watching.offered[30]) == {A, B}
        assert set(watching.offered[98]) == {A, C}

    def test_dropping_a_share_takes_it_off_every_list(self, changing) -> None:
        panel = build_panel(changing, 2)
        assert panel is not None
        fewer = panel.only((A, C))
        watching = Watching()
        replay(fewer, watching)
        assert set(watching.offered[30]) == {A}
        assert panel.choices == 2

    def test_a_random_choice_is_as_wide_as_the_list_and_not_the_whole_market(
        self, changing
    ) -> None:
        panel = build_panel(changing, 2)
        assert panel is not None
        assert len(panel.universe) == 3
        assert panel.choices == 2
        assert Panel(changing, {}, (A, B, C)).choices == 3

    def test_nothing_that_passes_is_no_panel(self) -> None:
        assert build_panel(bars(A, "A", [1.0] * 40), 5) is None

    def test_a_changed_future_does_not_move_an_early_decision(self, changing) -> None:
        panel = build_panel(changing, 2)
        assert panel is not None
        changed = build_panel(corrupt_future(panel.history), 2)
        assert changed is not None
        rule = CrossSectionalMomentum(lookback_bars=10, skip_bars=1, top_fraction=Decimal("0.5"))
        real, other = (replay(p, rule).equity_curve["equity"][:45] for p in (panel, changed))
        assert real.to_list() == pytest.approx(other.to_list())


class TestSplits:
    @pytest.fixture
    def bonus(self) -> Panel:
        """A 1:1 bonus on the sixth session, otherwise nothing happens."""
        history = bars(A, "A", [100.0] * 5 + [50.0] * 5)
        book = CorporateActionBook(
            [
                CorporateAction(
                    instrument_id=A,
                    action_type=ActionType.BONUS,
                    ex_date=T0 + timedelta(days=5),
                    ratio=Decimal(2),
                )
            ]
        )
        return Panel(history, {A: nse_instrument(A, "A")}, (A,), actions=book)

    def test_a_bonus_is_worth_nothing_on_any_day(self, bonus) -> None:
        """The account gained the whole holding the evening before it, lost it
        the next day, and sold half in between."""
        result = replay(bonus, BuyAndHold(gross=Decimal("0.5")))
        held = result.equity_curve["equity"].to_list()[2:]
        assert max(held) - min(held) < 1
        assert result.trades.height == 1

    def test_a_ranking_does_not_see_the_split(self) -> None:
        """A rose all along and split. B never moved."""
        rose = [100.0 * 1.01**n for n in range(70)]
        split = [p if n < 60 else p / 2 for n, p in enumerate(rose)]
        panel = build_panel(
            pl.concat([bars(A, "A", split), bars(B, "B", [100.0] * 70)]),
            2,
        )
        assert panel is not None
        rule = CrossSectionalMomentum(lookback_bars=20, skip_bars=1, top_fraction=Decimal("0.5"))
        bought = replay(panel, rule).trades
        assert set(bought["instrument_id"]) == {A}

    def test_a_holding_is_followed_to_its_new_identifier(self) -> None:
        """It stayed in the account for ever at the last price of the old one."""
        history = pl.concat(
            [
                bars(OLD, "SPLIT", [1000.0] * 40),
                bars(NEW, "SPLIT", [100.0] * 20, start=40, volume=1e7),
                bars(STEADY, "STEADY", [50.0] * 60, volume=1e7),
            ]
        )
        panel = build_panel(history, 2)
        assert panel is not None
        assert OLD not in panel.universe
        result = replay(panel, BuyAndHold(gross=Decimal("0.5")))
        assert result.final_portfolio.position(NEW).quantity > 0
        curve = result.equity_curve["equity"].to_list()[25:]
        assert max(curve) - min(curve) < 1

    def test_an_order_waiting_for_the_open_is_put_in_new_shares(self) -> None:
        assert in_new_shares(Decimal(7), None) == 7
        assert in_new_shares(Decimal(7), Decimal("1.5")) == 10
        assert in_new_shares(Decimal(-7), Decimal("1.5")) == Decimal("-10.5")

    def test_a_share_that_does_not_trade_that_day_keeps_its_value(self, bonus) -> None:
        marks = {A: Decimal(100)}
        night = (T0 + timedelta(days=4), T0 + timedelta(days=5))
        portfolio = replay(bonus, Watching()).final_portfolio
        assert apply_overnight(bonus.actions, portfolio, marks, night, [A, B]) == {A: Decimal(2)}
        assert marks == {A: Decimal(50)}

    def test_dividends_are_added_and_a_second_opinion_on_splits_is_not(self, bonus) -> None:
        when = datetime(2024, 1, 3, tzinfo=UTC)
        paid = CorporateAction(
            instrument_id=A,
            action_type=ActionType.DIVIDEND,
            ex_date=when,
            cash_per_share=Decimal(1),
        )
        also = CorporateAction(
            instrument_id=A, action_type=ActionType.SPLIT, ex_date=when, ratio=Decimal(2)
        )
        found = with_dividends(bonus, CorporateActionBook([paid, also])).actions
        kinds = [action.action_type for action in found.for_instrument(A)]
        assert kinds == [ActionType.DIVIDEND, ActionType.BONUS]


def test_a_strategy_shown_nothing_special_sees_the_history() -> None:
    panel = Panel(bars(A, "A", [100.0] * 5), {A: nse_instrument(A, "A")}, (A,))
    assert panel.shown == Shown()
    assert panel.signals is panel.history
    assert panel.symbols == {A: "A"}
    watching = Watching()
    replay(panel, watching)
    assert set(watching.offered) == {(A,)}


def test_an_empty_list_offers_nothing() -> None:
    empty = MovingList((), ())
    assert empty.at(T0) == ()
    assert empty.longest == 0
