"""The paper account that holds the best earnings surprises.

It exists to show whether a tested idea earns, so what has to hold is that it
trades the rules that were tested, that missing filings never read as a reason
to sell, and that the average it is judged against covers the same days.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest

from apps.cli import fair_account, paper, paper_book, paper_earnings
from apps.cli.paper import parse_args, resume_state
from apps.cli.paper_cycle import Market, run_cycle_for
from apps.cli.paper_earnings import (
    AgainstList,
    TooFewScoresError,
    against_list,
    earnings_strategy,
    keep_against,
    newest_against,
)
from apps.cli.paper_market import latest_view
from core.clock import UTC, utc_now
from core.instruments import InstrumentId
from core.orders import Side
from engine.accounting import Fill, Portfolio
from engine.costs.model import CostBreakdown
from ops.alerts import AlertRouter
from quant.strategies.top_scores import TopScores
from trading.paper.state import PaperState, PaperStateStore

FIRST = datetime(2026, 6, 1, 10, tzinfo=UTC)
NAMES = [f"INE{i:03d}A01011" for i in range(50)]


def stamp(day: int) -> datetime:
    return FIRST + timedelta(days=day)


def market(days: int = 70, renamed: bool = False) -> pl.DataFrame:
    """Fifty shares that all trade daily. The higher the number, the faster it rises."""
    rows = []
    for day in range(days):
        for i, name in enumerate(NAMES):
            ticker = f"OLD{i}" if renamed and i == 0 and day < days // 2 else f"S{i}"
            price = 100.0 * (1 + i / 10_000) ** day
            rows.append(
                {
                    "instrument_id": f"NSE:{name}",
                    "symbol": ticker,
                    "event_time": stamp(day),
                    "receive_time": stamp(day) + timedelta(hours=3),
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": 10_000_000.0,
                    "trades": 1_000,
                }
            )
    return pl.DataFrame(rows)


@pytest.fixture
def scored(monkeypatch):
    """Every share scores its own number, on every session. Returns what was scored."""
    asked: list[pl.DataFrame] = []

    def scores(panel, factor):
        assert factor.value == "earnings_surprise"
        asked.append(panel.history)
        number = pl.col("instrument_id").str.slice(7, 3).cast(pl.Float64)
        return panel.history.select("event_time", "instrument_id", number.alias("signal"))

    monkeypatch.setattr(paper_earnings, "scores_by_share", scores)
    return asked


@pytest.fixture
def evening(monkeypatch, tmp_path):
    """Runs the command as the evening script does, on a panel of its own."""
    monkeypatch.setattr(paper, "assert_not_live", lambda _: None)
    monkeypatch.setattr(paper, "build_router", lambda: AlertRouter([]))
    monkeypatch.setattr(paper, "restricted_bars", lambda _: pl.DataFrame())

    def run(history: pl.DataFrame) -> int:
        monkeypatch.setattr(paper, "load_panel", lambda _: history)
        folder = ["--state-dir", str(tmp_path / "earnings"), "--lake", str(tmp_path)]
        return paper.run(["--earnings", *folder])

    return run


class TestTheRules:
    def test_they_are_the_tested_ones(self):
        args = parse_args(["--earnings", "--top", "30", "--rebalance-every", "1"])
        assert (args.top, args.rebalance_every) == (fair_account.CHOICES, fair_account.EVERY)
        assert earnings_strategy(None).top_fraction == fair_account.TOP
        assert paper_book.book_name(args) == "paper-earnings"

    def test_the_other_accounts_are_what_they_were(self):
        args = parse_args([])
        assert (args.top, args.rebalance_every, args.earnings) == (30, 1, False)
        state = PaperState("paper-momentum", Portfolio(cash=Decimal(1)), Decimal(1))
        assert paper_book.strategy_for(args, state, pl.DataFrame()).name == "xs_momentum"

    def test_the_ai_has_no_say_in_it(self):
        with pytest.raises(SystemExit):
            parse_args(["--earnings", "--with-ai"])

    def test_it_will_not_trade_another_accounts_shares(self, tmp_path, capsys):
        store = PaperStateStore(tmp_path)
        store.save(PaperState("paper-momentum", Portfolio(cash=Decimal(1)), Decimal(1)))
        assert resume_state(store, parse_args(["--earnings"])) is None
        assert "a --state-dir of its own" in capsys.readouterr().out
        assert resume_state(store, parse_args([])) is not None


class TestScoring:
    def test_the_best_fifth_of_tonights_list(self, scored):
        strategy = earnings_strategy(market())
        members = tuple(InstrumentId(f"NSE:{name}") for name in NAMES)
        view = latest_view(market(), members)
        chosen = strategy(view).weights
        assert sorted(chosen) == [f"NSE:{name}" for name in NAMES[-10:]]
        assert set(chosen.values()) == {Decimal("0.10")}

    def test_a_company_that_changed_its_ticker_keeps_its_history(self, scored):
        """Scoring wants a year under one ticker, which a renamed one has not had."""
        earnings_strategy(market(renamed=True))
        (history,) = scored
        mine = history.filter(pl.col("instrument_id") == f"NSE:{NAMES[0]}")
        assert mine["symbol"].unique().to_list() == ["S0"]
        assert mine.height == 70

    def test_missing_filings_are_not_a_reason_to_sell(self, monkeypatch):
        """With nothing scored, the strategy's answer would be to hold nothing."""
        none = pl.DataFrame(schema=paper_earnings.NO_SCORES)
        monkeypatch.setattr(paper_earnings, "scores_by_share", lambda *_: none)
        with pytest.raises(TooFewScoresError, match="only 0 of 50"):
            earnings_strategy(market())

    def test_no_list_is_no_scores(self):
        with pytest.raises(TooFewScoresError):
            earnings_strategy(market(days=5))

    def test_nothing_is_scored_between_choices(self, scored):
        args = parse_args(["--earnings"])
        state = PaperState("paper-earnings", Portfolio(cash=Decimal(1)), Decimal(1))
        state.last_rebalance = stamp(60).date()
        assert isinstance(paper_book.strategy_for(args, state, market()), TopScores)
        assert scored == []


class TestTheEvening:
    def test_it_buys_then_holds_and_is_measured(self, evening, scored, tmp_path, capsys):
        folder = PaperStateStore(tmp_path / "earnings")
        assert evening(market(70)) == 0
        first = folder.restore()
        assert (first.strategy_id, len(first.portfolio.open_positions())) == ("paper-earnings", 10)
        assert first.last_rebalance == stamp(69).date()

        assert evening(market(75)) == 0
        assert folder.restore().portfolio.open_positions() == first.portfolio.open_positions()
        assert len(scored) == 1

        found = newest_against(folder)
        assert found is not None
        assert (found.since, found.session) == (stamp(69).date(), stamp(74).date())
        # The fastest ten rose more than the fifty did, by more than the costs.
        assert found.account > found.average > 0
        assert "against its list" in capsys.readouterr().out

    def test_an_evening_without_scores_changes_nothing(self, evening, monkeypatch, tmp_path):
        def nothing(_):
            raise TooFewScoresError(3, 200)

        monkeypatch.setattr(paper_book, "earnings_strategy", nothing)
        assert evening(market(70)) == 1
        assert not (tmp_path / "earnings" / "paper_state.json").exists()

    def test_correlated_picks_are_still_caught(self, scored):
        """Two hundred shares are too many to group, which left the limit unchecked."""
        history = market(70)
        members = tuple(InstrumentId(f"NSE:{name}") for name in NAMES)
        state = PaperState("paper-earnings", Portfolio(cash=Decimal(1_000_000)), Decimal(1_000_000))
        args = parse_args(["--earnings"])
        found = Market(history, members, pl.DataFrame())
        strategy = earnings_strategy(history)
        seen: list[tuple[InstrumentId, ...]] = []

        def groups(_, names):
            seen.append(names)
            return dict.fromkeys(names, "corr:0")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("apps.cli.paper_cycle.assign_clusters", groups)
            patch.setattr("apps.cli.paper_cycle.CLUSTER_WINDOW", 100)
            report = run_cycle_for(state, found, args, strategy=strategy)
        assert len(seen[0]) == 10
        # Three tenths of the account in one group, and no more.
        assert report.submitted == 3
        assert {c.name for b in report.blocked for c in b.verdict.breaches} == {
            "cluster_concentration"
        }


class TestAgainstTheList:
    def store(self, tmp_path, *rows: tuple[int, str, str, str]) -> PaperStateStore:
        store = PaperStateStore(tmp_path)
        store.root.mkdir(exist_ok=True)
        for day, equity, cash, fees in rows:
            store.append_equity(stamp(day).date(), Decimal(equity), Decimal(cash), Decimal(fees))
        return store

    def test_both_start_at_the_first_close(self, tmp_path):
        store = self.store(tmp_path, (69, "995", "0", "2"), (71, "1100", "0", "2"))
        bought = Fill(
            instrument_id=InstrumentId("NSE:X"),
            side=Side.BUY,
            quantity=Decimal(10),
            price=Decimal("99.8"),
            costs=CostBreakdown(brokerage=Decimal(2)),
            event_time=utc_now(),
        )
        store.append_fill(stamp(69).date(), bought)
        found = against_list(store, market(75))
        assert found is not None
        # It was given 1,000: 998 of shares and 2 of costs, with nothing left over.
        assert found.account == pytest.approx(0.10)
        daily = sum(i / 10_000 for i in range(50)) / 50
        assert found.average == pytest.approx((1 + daily) ** 2 - 1)
        assert found.ahead == pytest.approx(found.account - found.average)

    def test_nothing_to_say_before_it_starts(self, tmp_path):
        assert against_list(PaperStateStore(tmp_path), market(5)) is None

    def test_no_list_to_compare_with(self, tmp_path):
        store = self.store(tmp_path, (2, "1000", "1000", "0"))
        assert against_list(store, market(3)) is None

    def test_it_is_kept_exactly(self, tmp_path):
        found = AgainstList(date(2027, 1, 4), date(2027, 2, 1), 0.03, 0.01)
        store = PaperStateStore(tmp_path)
        keep_against(store, found)
        assert newest_against(store) == found

    @pytest.mark.parametrize("text", ["", "{}", "[]", '{"since": 3}'])
    def test_a_damaged_file_is_no_comparison(self, tmp_path, text):
        (tmp_path / paper_earnings.AGAINST_FILE).write_text(text, encoding="utf-8")
        assert newest_against(PaperStateStore(tmp_path)) is None
