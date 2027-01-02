"""One paper cycle, assembled -- MASTER_PLAN §20.

Split from `apps.cli.paper`, which reads arguments, loads and saves the book and
decides what a halt means. This only answers "what would this account do, given
this market", and saves nothing.

**That is what makes a preview honest.** The console shows the orders the
algorithm would place by running this same function on a copy of the account.
A second version of the decision, written for the screen, would one day show an
order the evening run did not make.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property

import polars as pl

from apps.cli.panels import nse_instrument
from apps.cli.paper_book import rebalance_due, strategy_for
from apps.cli.paper_earnings import MINUTES
from apps.cli.paper_market import (
    SESSIONS_READ,
    Prices,
    announced_results,
    latest_prices,
    latest_session,
    latest_view,
    newest_sessions,
    traded_in_latest,
    trailing_adv,
)
from core.instruments import Instrument, InstrumentId
from data.corpactions.continuity import Continuity, follow_companies
from engine.costs.india import NseEquityCostModel
from quant.analytics.clusters import CLUSTER_WINDOW, MIN_OBS_PER_NAME, assign_clusters
from quant.strategies.base import Strategy
from trading.execution.broker import BrokerPosition, PaperBroker
from trading.paper.carry import carry_over
from trading.paper.session import CycleInputs, CycleReport, PaperSession
from trading.paper.state import PaperState
from trading.risk.engine import RiskEngine

__all__ = ["Market", "rebuild_broker", "run_cycle_for"]


@dataclass(frozen=True)
class Market:
    """The market as one cycle sees it.

    Args:
        history: The ordinary panel, as traded.
        members: The most-traded shares, before asking which traded today.
        restricted: Trade-for-trade shares, used to value and sell what is
            already held. Empty when none were ingested.
    """

    history: pl.DataFrame
    members: tuple[InstrumentId, ...]
    restricted: pl.DataFrame

    @cached_property
    def companies(self) -> Continuity:
        """The panel with every company joined across splits and re-listings."""
        return follow_companies(newest_sessions(self.history, SESSIONS_READ))

    @property
    def signals(self) -> pl.DataFrame:
        """Prices with splits taken out. All a strategy may look at.

        It ranked on the raw ones, where a share that gives a bonus has halved,
        and sold it for that.
        """
        return self.companies.adjusted

    @cached_property
    def universe(self) -> tuple[InstrumentId, ...]:
        """What the strategy chooses from: members with a price this session."""
        return traded_in_latest(self.history, self.members)

    @cached_property
    def priced(self) -> pl.DataFrame:
        """Every row that carries a price, whichever group the share was in."""
        if self.restricted.is_empty():
            return self.history
        return pl.concat([self.history, self.restricted.select(self.history.columns)])

    @cached_property
    def prices(self) -> Prices:
        return latest_prices(self.priced, latest_session(self.history))

    @cached_property
    def adv(self) -> dict[InstrumentId, Decimal]:
        return trailing_adv(self.priced)


def rebuild_broker(state: PaperState, instruments: dict[InstrumentId, Instrument]) -> PaperBroker:
    """A broker whose positions mirror the persisted book.

    `PaperBroker` is in-memory and this process is one cycle long, so the
    venue's positions are re-seeded from state. Injected via the sanctioned
    test hook: this is the one legitimate caller outside tests, and it exists
    precisely so reconciliation starts from agreement and any divergence within
    the cycle is the cycle's own doing.
    """
    broker = PaperBroker(instruments=instruments)
    for instrument_id, position in state.portfolio.positions.items():
        if position.is_flat:
            continue
        broker.inject_position(
            BrokerPosition(
                instrument_id=instrument_id,
                quantity=position.quantity,
                average_price=position.average_price,
            )
        )
    return broker


def _compared(
    covered: tuple[InstrumentId, ...], wanted: tuple[InstrumentId, ...]
) -> tuple[InstrumentId, ...]:
    """The shares to look for groups among, for the limit on any one group.

    Past a few dozen there are too few days to say which move together, and the
    limit would go unchecked. Then only the shares to be held are compared: what
    the account will own once tonight's sales are done.
    """
    return covered if len(covered) <= CLUSTER_WINDOW / MIN_OBS_PER_NAME else wanted


def run_cycle_for(
    state: PaperState,
    market: Market,
    args: argparse.Namespace,
    no_buys: frozenset[InstrumentId] = frozenset(),
    strategy: Strategy | None = None,
) -> CycleReport:
    """Run one cycle. Moves `state.portfolio` and saves nothing.

    Args:
        no_buys: Shares to leave out of tonight's purchases. Only the account
            that listens to the AI check passes any.
        strategy: The account's own, when the caller has already built it.
    """
    trade = rebalance_due(state, market.history, args.rebalance_every)
    prices = market.prices
    carried = carry_over(
        state.portfolio, market.companies, prices.marks, state.last_session, prices.session
    )
    symbols = dict(market.priced.select("instrument_id", "symbol").unique().iter_rows())

    # The universe *and* whatever is already held. A name that ranked into the
    # top 30 last cycle and out of it this one is still on the book, and a book
    # that cannot be valued cannot be traded: `Portfolio.equity` refuses to
    # guess at a missing mark, so building this from the universe alone crashes
    # the cycle the first time a holding drops out of the ranking.
    #
    # Found by running the simulation forward, which is what it is for — the
    # backtester never sees it, because there the universe and the book are
    # rebuilt from the same frame on every bar.
    held = tuple(
        instrument_id
        for instrument_id, position in state.portfolio.positions.items()
        if not position.is_flat
    )
    covered = dict.fromkeys((*market.universe, *held))
    instruments = {InstrumentId(i): nse_instrument(i, symbols.get(i, i)) for i in covered}

    strategy = strategy or strategy_for(args, state, market.history)
    weights = strategy(latest_view(market.signals, market.universe))

    if trade and args.rebalance_every > 1:
        state.last_rebalance = prices.session
    cycle = PaperSession(
        instruments=instruments,
        cost_model=NseEquityCostModel(),
        risk=RiskEngine(),
        broker=rebuild_broker(state, instruments),
        strategy_id=state.strategy_id,
    )
    report = cycle.run_cycle(
        state.portfolio,
        state.peak_equity,
        CycleInputs(
            session=prices.session,
            weights=weights.weights,
            marks={k: v for k, v in prices.marks.items() if k in instruments},
            unpriced=prices.unpriced & instruments.keys(),
            adv=market.adv,
            # The announced calendar, so the risk engine can refuse to add risk
            # into a scheduled event. Absent leaves every order unmeasured
            # rather than clear -- the same distinction the alert rules draw.
            days_to_results=announced_results(args, market.history),
            # Correlation groups over the traded universe. `max_cluster_pct`
            # has been configured and enforced since the risk engine was
            # written, and was skipped on every order ever placed because
            # nothing supplied a cluster to check.
            clusters=assign_clusters(
                market.signals, _compared(tuple(instruments), tuple(weights.weights))
            ),
            no_buys=no_buys,
            trade=trade,
            minutes=MINUTES if args.earnings else 1,
        ),
        # Broker is rebuilt fresh each run, so its fill log starts empty and
        # the persisted marker must not be applied to it.
        fill_marker=None,
    )
    report.carried = carried
    return report
