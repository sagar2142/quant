"""What a cycle has committed while its orders go out -- MASTER_PLAN §8, §20.

The book does not move until the fills are applied, which is after the last
order is sent. Until then the exposure and the cash already spoken for have to
be counted somewhere, or thirty orders are each judged against the same stale
account.

**The cash includes costs.** The planner sizes purchases to the money there is
and leaves a little over for the costs of the last one. The costs of the others
come out of the same money. An account that keeps a tenth in cash never notices.
One that is fully invested could be sent orders it cannot pay for, and the
cycle ended in an error with nothing saved.
"""

from __future__ import annotations

from decimal import Decimal

from core.instruments import Instrument, InstrumentId
from core.orders import Side
from engine.accounting import Portfolio
from engine.backtest.sizing import OrderPlanner
from engine.costs.model import CostModel, TradeContext

__all__ = ["InFlight", "cluster_exposure"]

#: How much worse than the close a fill may be, on top of rounding to a tick.
WORSE_FILL = Decimal("0.0005")


class InFlight:
    """Orders sent so far this cycle, and the money left for the rest.

    Args:
        portfolio: The account as it stands before the first order.
        planner: Cuts a purchase to a sum of money, as it does in a backtest.
        adv: Average daily traded value, which the cost estimate depends on.
    """

    def __init__(
        self,
        portfolio: Portfolio,
        planner: OrderPlanner,
        cost_model: CostModel,
        adv: dict[InstrumentId, Decimal],
    ) -> None:
        self.cash = portfolio.cash + portfolio.margin_allowance
        #: Signed value of what was sent. Sales are negative.
        self.notional: dict[InstrumentId, Decimal] = {}
        self._planner = planner
        self._cost_model = cost_model
        self._adv = adv

    def payable(self, name: InstrumentId, delta: Decimal, price: Decimal) -> Decimal:
        """`delta`, or the part of a purchase there is still money for."""
        if delta < 0:
            return delta
        instrument = self._planner.instruments[name]
        bought = self._planner.affordable(
            Portfolio(cash=self.cash),
            instrument,
            self._fill_price(instrument, delta, price),
            delta,
            lambda quantity, at: self._costs(instrument, quantity, at),
        )
        worth = bought * price * instrument.multiplier
        return bought if worth >= self._planner.config.min_order_value else Decimal(0)

    def sent(self, name: InstrumentId, delta: Decimal, price: Decimal) -> None:
        """Count an order the broker has accepted."""
        instrument = self._planner.instruments[name]
        self.notional[name] = (
            self.notional.get(name, Decimal(0)) + delta * price * instrument.multiplier
        )
        at = self._fill_price(instrument, delta, price)
        self.cash -= delta * at * instrument.multiplier + self._costs(instrument, delta, at)

    @staticmethod
    def _fill_price(instrument: Instrument, delta: Decimal, price: Decimal) -> Decimal:
        against = price * WORSE_FILL + instrument.tick_size / 2
        return price + against if delta > 0 else max(price - against, Decimal(0))

    def _costs(self, instrument: Instrument, delta: Decimal, price: Decimal) -> Decimal:
        if price <= 0:
            return Decimal(0)
        return self._cost_model.cost(
            TradeContext(
                instrument=instrument,
                side=Side.BUY if delta > 0 else Side.SELL,
                quantity=abs(delta),
                price=price,
                adv_value=self._adv.get(instrument.instrument_id, Decimal(0)),
            )
        ).total


def cluster_exposure(
    notionals: dict[InstrumentId, Decimal], clusters: dict[InstrumentId, str]
) -> dict[str, Decimal]:
    """Exposure per correlation group, from the same notionals the position
    limit reads.

    Derived rather than tracked separately: a second running total of the same
    book is a second thing to drift, and the concentration limit disagreeing
    with the position limit about what is held would be worse than having
    neither.
    """
    exposure: dict[str, Decimal] = {}
    for instrument_id, notional in notionals.items():
        group = clusters.get(instrument_id)
        if not group:
            continue
        exposure[group] = exposure.get(group, Decimal(0)) + notional
    return exposure
