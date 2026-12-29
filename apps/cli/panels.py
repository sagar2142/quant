"""The market a backtest is run in -- MASTER_PLAN §M2, §9, §14.

Every backtest in this project starts here, so that none of them can start from
a different market. Three mistakes were each made in more than one place:

**One list for the whole period.** The shares most traded at the end were
offered from the first day. Of the 200 most traded on 1 January 2020 only 114
were still on the list in June 2025, and the others are the ones that fell. The
list is now the one that stood on the evening of each decision.

**Raw prices for the ranking.** A share that gave a bonus looked like a crash.

**No splits for the account.** The gauntlet's own backtests passed none, so a
holding that split lost most of its value on paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import Decimal

import polars as pl

from core.instruments import AssetClass, Currency, Exchange, Instrument, InstrumentId
from data.corpactions.actions import ActionType, CorporateActionBook
from data.corpactions.continuity import follow_companies
from data.universe.moving import moving_list
from data.universe.pit import UniverseSpec
from engine.backtest import Shown

__all__ = ["ENTRY", "NSE_TICK", "Panel", "build_panel", "nse_instrument", "with_dividends"]

#: NSE cash equities trade in 5-paisa ticks.
NSE_TICK = Decimal("0.05")

#: What a share must clear before its size is compared with the others'. Named
#: so a screen explaining why one was left out reads the rule and not a copy.
ENTRY = UniverseSpec(min_sessions=20, lookback_days=60)


def nse_instrument(instrument_id: str, symbol: str) -> Instrument:
    return Instrument(
        instrument_id=InstrumentId(instrument_id),
        symbol=symbol,
        asset_class=AssetClass.EQUITY,
        exchange=Exchange.NSE,
        currency=Currency.INR,
        tick_size=NSE_TICK,
    )


@dataclass(frozen=True)
class Panel:
    """A market, ready to run a strategy in.

    What never varies across a sweep, grouped so it does not have to be
    threaded through every call individually (§14.2).
    """

    #: Prices as traded. What orders pay.
    history: pl.DataFrame
    instruments: dict[InstrumentId, Instrument]
    #: Every share that could be held at some point.
    universe: tuple[InstrumentId, ...]
    #: The list as it stood each evening, and prices with splits taken out.
    shown: Shown = field(default_factory=Shown)
    actions: CorporateActionBook = field(default_factory=lambda: CorporateActionBook([]))

    @property
    def signals(self) -> pl.DataFrame:
        """Prices for anything that compares one day with another."""
        return self.history if self.shown.prices is None else self.shown.prices

    @property
    def symbols(self) -> dict[str, str]:
        """What each share is called now."""
        return {str(name): share.symbol for name, share in self.instruments.items()}

    @property
    def choices(self) -> int:
        """How many shares there are to choose from at once."""
        members = self.shown.members
        return len(self.universe) if members is None else members.longest

    def only(self, names: tuple[InstrumentId, ...]) -> Panel:
        """The same market with every other share taken off the list."""
        members = self.shown.members
        kept = None if members is None else members.only(names)
        return replace(self, universe=names, shown=replace(self.shown, members=kept))


def with_dividends(panel: Panel, published: CorporateActionBook) -> Panel:
    """The same market with the dividends of `published` paid in it.

    Its splits are left out. The panel's own come from the prices the strategy
    is shown, and a split applied from two sources is applied twice.
    """
    paid = [
        action
        for name in panel.universe
        for action in published.for_instrument(name)
        if action.action_type is ActionType.DIVIDEND
    ]
    splits = [action for name in panel.universe for action in panel.actions.for_instrument(name)]
    return replace(panel, actions=CorporateActionBook([*splits, *paid]))


def build_panel(history: pl.DataFrame, top: int) -> Panel | None:
    """The `top` most-traded shares of every session, and what is needed to trade them.

    Args:
        history: Prices as traded, over the span to test.

    Returns:
        None when no share ever passes the filters.
    """
    companies = follow_companies(history)
    members = moving_list(companies.traded, replace(ENTRY, top_n=top))
    everyone = members.everyone
    if not everyone:
        return None

    # Shares that were never on the list cannot be chosen, held or valued, and
    # they are four fifths of the rows.
    traded = companies.traded.filter(pl.col("instrument_id").is_in(everyone))
    prices = companies.adjusted.filter(pl.col("instrument_id").is_in(everyone))
    called = traded.group_by("instrument_id").agg(pl.col("symbol").sort_by("event_time").last())
    symbols = dict(called.iter_rows())
    return Panel(
        history=traded,
        instruments={name: nse_instrument(name, symbols[name]) for name in everyone},
        universe=everyone,
        shown=Shown(prices, members),
        actions=companies.splits,
    )
