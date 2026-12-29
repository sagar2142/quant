"""Backtest CLI — MASTER_PLAN §M3.

    python -m apps.cli.backtest --strategy momentum --top 30
    python -m apps.cli.backtest --strategy hold --cost-multiple 3

Runs against the NSE panel ingested by `apps.cli.ingest_nse`. `--cost-multiple`
runs gauntlet check 7 (§5.4): a strategy that dies at 3x modelled costs was
never viable.

**The list is chosen again every session**, from what was known that evening,
and the strategy ranks on prices with splits taken out. Both come from
`apps.cli.panels`, which the console and the final test use too.

**Costs are the Indian schedule by default**, because that is where live capital
goes (§0.1). A strategy validated against US costs and pointed at NSE will be
destroyed by the ~50x difference (§7.3).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal

import polars as pl

from apps.cli.panels import ENTRY, NSE_TICK, build_panel, nse_instrument, with_dividends
from core.clock import UTC, as_decision_time, utc_now
from core.config import settings
from core.instruments import Instrument, InstrumentId
from data.corpactions.actions import CorporateActionBook
from data.feeds.yahoo import YahooActionsLoader
from data.store.bars import NoDataError
from data.store.panel import PanelStore
from data.universe.pit import UniverseBuilder
from engine.backtest import BacktestConfig, BacktestEngine, MarketModel, NextOpenFill
from engine.costs.india import NseEquityCostModel
from engine.costs.model import ScaledCostModel
from quant.strategies.base import Strategy
from quant.strategies.baselines import BuyAndHold, CrossSectionalMomentum, SmaCrossover
from trading.risk.limits import RiskLimits

__all__ = [
    "ENTRY",
    "NSE_TICK",
    "build_strategy",
    "build_universe",
    "load_actions",
    "load_panel",
    "nse_instrument",
    "parse_args",
    "run",
]


def load_panel(store: PanelStore) -> pl.DataFrame:
    """Everything in the panel, long format.

    A whole-history read is correct here: the engine re-filters per bar on
    `receive_time`, which is where point-in-time discipline actually lives
    (§14.1.4).
    """
    return store.view(as_of=as_decision_time(utc_now()))


def build_universe(
    store: PanelStore, top_n: int, until: date | None = None
) -> tuple[InstrumentId, ...]:
    """The most-traded shares as of the panel's most recent session.

    **Anchored to the last session, not to wall-clock now.** A panel covering
    2024 queried in 2026 has nothing in the trailing liquidity window, and the
    universe comes back empty — which looks like a configuration problem rather
    than the date arithmetic it actually is.

    **One list, for looking at today.** A backtest must not use it for earlier
    years: `apps.cli.panels.build_panel` gives each session its own.

    Args:
        until: Choose as of the last session on or before this day instead, for
            a test that may not know anything later.
    """
    sessions = [s for s in store.sessions() if until is None or s <= until]
    if not sessions:
        return ()

    # End of the last session's publication window, so that session is
    # observable. Bhavcopy publishes ~2.5h after the 10:00 UTC close.
    last = sessions[-1]
    anchor = datetime(last.year, last.month, last.day, 23, 59, tzinfo=UTC)

    universe = UniverseBuilder(store).build(
        as_decision_time(anchor),
        replace(ENTRY, top_n=top_n),
    )
    return tuple(InstrumentId(m) for m in universe.members)


def load_actions(
    instruments: dict[InstrumentId, Instrument],
    symbols: dict[str, str],
    enabled: bool = True,
) -> CorporateActionBook:
    """Dividends for the universe, from the free Yahoo source.

    It lists splits too, and `with_dividends` leaves those: a backtest takes
    its splits from the prices, which also show the demergers Yahoo does not.
    """
    if not enabled:
        print("dividends LEFT OUT — a share that pays one will only show the fall")
        return CorporateActionBook([])

    wanted = {iid: symbols.get(iid, iid) for iid in instruments}
    result = YahooActionsLoader().fetch_book(wanted)
    book = result.book
    print(f"corporate actions: {len(book)} events, {len(book.instruments)}/{len(wanted)} names")

    # Printed rather than logged. A failed fetch is not the same as "no
    # dividends": names with genuinely none are silent by design.
    if result.failures:
        print(f"  UNCOVERED (fetch failed): {', '.join(result.failures)}")
        print("  no dividend is credited for those")
    return book


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a backtest on the NSE panel")
    parser.add_argument("--strategy", default="momentum", choices=["momentum", "sma", "hold"])
    parser.add_argument("--top", type=int, default=30, help="Universe size")
    parser.add_argument("--fast", type=int, default=20)
    parser.add_argument("--slow", type=int, default=50)
    parser.add_argument("--lookback", type=int, default=60, help="Momentum lookback in bars")
    parser.add_argument("--skip", type=int, default=5, help="Momentum skip window in bars")
    parser.add_argument("--cash", type=Decimal, default=Decimal(1_000_000))
    parser.add_argument("--cost-multiple", type=Decimal, default=Decimal(1))
    parser.add_argument("--lake", default=None)
    parser.add_argument(
        "--venue",
        choices=["NSE", "BSE"],
        default="NSE",
        help="Exchange to read. BSE history begins 2024-01-01; NSE begins 2019.",
    )
    parser.add_argument(
        "--no-actions",
        action="store_true",
        help="Leave dividends out, and the download they need. Splits always apply.",
    )
    return parser.parse_args(argv)


def build_strategy(args: argparse.Namespace) -> Strategy:
    if args.strategy == "hold":
        return BuyAndHold()
    if args.strategy == "sma":
        return SmaCrossover(fast=args.fast, slow=args.slow)
    return CrossSectionalMomentum(
        lookback_bars=args.lookback,
        skip_bars=args.skip,
        top_fraction=Decimal("0.3"),
        # The same cap the paper book trades under. Drift between backtest and
        # paper is the most informative number this system produces (§35), and
        # it only means anything when the two books are sized identically -- a
        # backtest holding 11.25% positions that paper is forbidden to take
        # would report a gap that is entirely configuration.
        max_position=RiskLimits().max_position_pct,
    )


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = PanelStore(args.lake if args.lake is not None else settings.lake, venue=args.venue)

    try:
        history = load_panel(store)
    except NoDataError as exc:
        print(f"{exc}\nRun: python -m apps.cli.ingest_nse --start 2024-01-01")
        return 1

    if history.is_empty():
        print("panel is empty")
        return 1

    panel = build_panel(history, args.top)
    if panel is None:
        print("universe is empty — ingest more sessions, or lower --top")
        return 1

    strategy = build_strategy(args)
    base_costs = NseEquityCostModel()
    costs = (
        base_costs if args.cost_multiple == 1 else ScaledCostModel(base_costs, args.cost_multiple)
    )

    panel = with_dividends(
        panel, load_actions(panel.instruments, panel.symbols, enabled=not args.no_actions)
    )

    engine = BacktestEngine(
        strategy=strategy,
        market=MarketModel(
            cost_model=costs,
            fill_model=NextOpenFill(costs),
            instruments=panel.instruments,
            actions=panel.actions,
        ),
        config=BacktestConfig(initial_cash=args.cash),
    )
    result = engine.run(panel.history, universe=panel.universe, shown=panel.shown)

    if result.equity_curve.is_empty():
        print("no equity curve produced — not enough history for the lookback")
        return 1

    curve = result.equity_curve
    start_equity = float(curve["equity"][0])
    end_equity = float(curve["equity"][-1])
    fees = float(curve["fees_paid"][-1])

    print(f"strategy      : {strategy.name} {strategy.spec.parameters}")
    print(f"cost model    : {costs.name}")
    print(
        f"universe      : {panel.choices} most traded each session, "
        f"{len(panel.universe)} shares in all"
    )
    print(f"period        : {curve['event_time'][0]} -> {curve['event_time'][-1]}")
    print(f"sessions      : {result.bars_processed}")
    print()
    print(f"start equity  : {start_equity:>15,.2f}")
    print(f"end equity    : {end_equity:>15,.2f}")
    print(f"total return  : {result.total_return:>15.2%}")
    print(f"max drawdown  : {result.max_drawdown:>15.2%}")
    print(f"fees paid     : {fees:>15,.2f}  ({fees / start_equity:.2%} of start)")
    print()
    print(
        f"orders        : {result.orders_generated} generated, "
        f"{result.orders_filled} filled, {result.orders_rejected} rejected, "
        f"{result.orders_no_market} no market, {result.orders_unfunded} unfunded"
    )
    print(f"trades        : {result.trades.height}")
    if result.liquidity_failures:
        print(f"liquidity     : {result.liquidity_failures} order(s) refused by volume")
    return 0


if __name__ == "__main__":
    sys.exit(run())
