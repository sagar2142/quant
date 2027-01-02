"""Shares that leave the ordinary group, and prices that stop (§9, §20).

HFCL moved to NSE's trade-for-trade group on 3 September 2026 and vanished from
a panel that kept only `EQ`. The paper book bought it that evening and sold it
two months later, both at the close of 2 September. These hold the two halves
of the fix: an old price is never traded, and the real one is kept.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest

from apps.api.marks import _tail
from apps.cli import ingest_nse
from apps.cli.paper import announce
from apps.cli.paper_cycle import Market, run_cycle_for
from apps.cli.paper_market import latest_prices, traded_in_latest
from core.clock import UTC, as_decision_time, utc_now
from core.instruments import InstrumentId
from core.orders import Side
from data.store.panel import RESTRICTED_VENUE, PanelStore
from engine.accounting import Fill, Portfolio
from engine.costs.model import CostBreakdown
from ops.alerts import Alert, AlertRouter
from trading.paper.state import PaperState

MOVED = InstrumentId("NSE:INE548A01028")
STEADY = InstrumentId("NSE:INE000A01011")
SESSIONS = 70
LAST_ORDINARY = 65

HEADER = "TradDt,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol,TtlNbOfTxsExctd\n"


def bars(instrument_id: str, symbol: str, days: range, start: float) -> list[dict[str, object]]:
    first = datetime(2026, 6, 1, 10, tzinfo=UTC)
    return [
        {
            "event_time": first + timedelta(days=day),
            "receive_time": first + timedelta(days=day),
            "instrument_id": instrument_id,
            "symbol": symbol,
            "open": start + day,
            "high": start + day,
            "low": start + day,
            "close": start + day,
            "volume": 5_000_000.0,
        }
        for day in days
    ]


@pytest.fixture
def history() -> pl.DataFrame:
    """One steady share, and one that rose faster and then left the group."""
    return pl.DataFrame(
        bars(STEADY, "STEADY", range(SESSIONS), 250.0)
        + bars(MOVED, "HFCL", range(LAST_ORDINARY), 100.0)
    )


@pytest.fixture
def restricted() -> pl.DataFrame:
    return pl.DataFrame(bars(MOVED, "HFCL", range(LAST_ORDINARY, SESSIONS), 50.0))


def args(top: int = 2) -> argparse.Namespace:
    return argparse.Namespace(
        lookback=60,
        skip=5,
        gross=Decimal("0.9"),
        top=top,
        lake=None,
        rebalance_every=1,
        earnings=False,
    )


def book(quantity: int = 0) -> PaperState:
    state = PaperState("test", Portfolio(cash=Decimal(500_000)), peak_equity=Decimal(500_000))
    if quantity:
        state.portfolio.apply_fill(
            Fill(MOVED, Side.BUY, Decimal(quantity), Decimal(100), CostBreakdown(), utc_now())
        )
    return state


class TestAnOldPriceIsNotAPrice:
    def test_every_price_carries_its_session(self, history) -> None:
        prices = latest_prices(history)
        assert prices.unpriced == {MOVED}
        assert prices.dates[MOVED] < prices.session == prices.dates[STEADY]

    def test_a_share_with_no_price_today_is_not_a_candidate(self, history) -> None:
        assert traded_in_latest(history, (MOVED, STEADY)) == (STEADY,)

    def test_the_book_does_not_buy_it(self, history) -> None:
        """It ranks first on its frozen history. It used to be bought for that."""
        state = book()
        report = run_cycle_for(state, Market(history, (MOVED, STEADY), pl.DataFrame()), args())
        assert state.portfolio.position(MOVED).is_flat
        assert [fill.instrument_id for fill in report.filled] == [STEADY]

    def test_a_holding_is_valued_but_not_sold_at_it(self, history) -> None:
        state = book(quantity=10)
        report = run_cycle_for(state, Market(history, (MOVED, STEADY), pl.DataFrame()), args())
        assert state.portfolio.position(MOVED).quantity == Decimal(10)
        assert report.unpriced == [MOVED]
        assert "NOT TRADED" in report.format()

    def test_the_operator_is_told(self, history) -> None:
        sent: list[Alert] = []

        class Sink:
            def send(self, alert: Alert) -> bool:
                sent.append(alert)
                return True

        state = book(quantity=10)
        report = run_cycle_for(state, Market(history, (STEADY,), pl.DataFrame()), args())
        announce(AlertRouter([Sink()]), state, report)
        assert any("no price" in alert.title and MOVED in alert.body for alert in sent)


class TestTheRealPriceIsKept:
    def test_a_holding_is_sold_at_what_it_trades_at(self, history, restricted) -> None:
        state = book(quantity=400)
        report = run_cycle_for(state, Market(history, (MOVED, STEADY), restricted), args())
        sale = next(fill for fill in report.filled if fill.instrument_id == MOVED)
        assert sale.side is Side.SELL
        # 50 + 69, the restricted group's last close, less a tick of slippage.
        assert Decimal(118) < sale.price <= Decimal(119)
        assert report.unpriced == []

    def test_the_console_values_it_the_same_way(self, history, restricted) -> None:
        tail = _tail(history, restricted)
        assert tail.marks[MOVED] == Decimal(119)
        assert tail.dates[MOVED] == tail.session
        assert tail.restricted == {MOVED}

    def test_a_share_that_came_back_is_ordinary_again(self, history, restricted) -> None:
        earlier = pl.DataFrame(bars(STEADY, "STEADY", range(10, 20), 1.0))
        tail = _tail(history, pl.concat([restricted, earlier]))
        assert STEADY not in tail.restricted
        assert tail.marks[STEADY] == Decimal(319)


class TestTheDownload:
    DAY = date(2026, 9, 3)
    PAYLOAD = (
        HEADER
        + "2026-09-03,INE002A01018,RELIANCE,EQ,1200,1210,1190,1205,1000,50\n"
        + "2026-09-03,INE548A01028,HFCL,BE,229.99,233,218,220.42,6710150,900\n"
    ).encode()

    def read(self, root, venue: str) -> dict[str, float]:
        frame = PanelStore(root, venue=venue).view(as_of=as_decision_time(utc_now()))
        return dict(zip(frame["instrument_id"], frame["close"], strict=True))

    def test_both_groups_are_kept_apart_under_one_identity(self, tmp_path) -> None:
        source = tmp_path / "files"
        source.mkdir()
        (source / "BhavCopy_NSE_CM_0_0_0_20260903_F_0000.csv").write_bytes(self.PAYLOAD)
        lake = tmp_path / "lake"

        ok, failed = ingest_nse.ingest_directory(PanelStore(lake), source)
        assert (ok, failed) == (1, 0)
        assert self.read(lake, "NSE") == {"NSE:INE002A01018": 1205.0}
        assert self.read(lake, RESTRICTED_VENUE) == {"NSE:INE548A01028": 220.42}

    def test_filling_in_old_sessions_leaves_the_panel_alone(self, tmp_path) -> None:
        source = tmp_path / "files"
        source.mkdir()
        (source / "BhavCopy_NSE_CM_0_0_0_20260903_F_0000.csv").write_bytes(self.PAYLOAD)
        store = PanelStore(tmp_path / "lake", venue=RESTRICTED_VENUE)

        assert ingest_nse.ingest_directory(store, source) == (1, 0)
        assert PanelStore(tmp_path / "lake").sessions() == []

    def test_a_file_without_any_does_not_fail_the_session(self, tmp_path) -> None:
        panel = PanelStore(tmp_path)
        only_ordinary = self.PAYLOAD.rsplit(b"\n", 2)[0] + b"\n"
        assert ingest_nse.ingest_restricted(panel, only_ordinary, self.DAY) == 0
