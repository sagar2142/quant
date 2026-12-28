"""The algorithm's current answer, worked out once per evening -- MASTER_PLAN §20.

Ranking the market takes about two seconds and its inputs change once a day, so
the orders list and every share's decision page read one copy. Keyed on the
lake's own state, as the panel is: an ingest replaces it and nothing else does.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

from apps.api.marks import _restricted
from apps.api.panel_source import _lake_fingerprint, _panel
from apps.cli.backtest import build_universe
from apps.cli.paper import parse_args
from apps.cli.paper_cycle import Market
from apps.cli.paper_plan import Ranking, rank_market
from core.config import settings
from core.instruments import InstrumentId
from data.store.panel import RESTRICTED_VENUE, PanelStore

__all__ = ["Algorithm", "current_algorithm", "evening_args"]

#: Enough to rank every share that passes the filters, not only the top thirty.
WHOLE_MARKET = 5_000


@dataclass(frozen=True)
class Algorithm:
    market: Market
    ranking: Ranking
    #: Every share that passes the size and price filters, most traded first.
    #: The algorithm takes the head of this list.
    by_trading: tuple[InstrumentId, ...]

    def trading_place(self, name: InstrumentId) -> int | None:
        return self.by_trading.index(name) + 1 if name in self.by_trading else None


def evening_args() -> argparse.Namespace:
    """The settings the scheduled run uses. Its own defaults, not a copy of them."""
    return parse_args([])


_building = Lock()


@lru_cache(maxsize=1)
def _build(fingerprint: tuple[int, str], restricted: tuple[int, str]) -> Algorithm:
    del fingerprint, restricted  # cache identity only
    args = evening_args()
    by_trading = build_universe(PanelStore(settings.lake), WHOLE_MARKET)
    market = Market(_panel(), by_trading[: args.top], _restricted())
    return Algorithm(market, rank_market(market, args), by_trading)


def current_algorithm() -> Algorithm:
    """Built by whoever asks first; the others wait for that one."""
    with _building:
        return _build(_lake_fingerprint(), _lake_fingerprint(RESTRICTED_VENUE))
