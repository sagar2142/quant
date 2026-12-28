"""Why the algorithm holds what it holds -- MASTER_PLAN §20, §12.6.

The evening run turns prices into orders and keeps only the orders. Somebody
looking at one share asks the question the other way round: was it considered,
where did it come, and what would have changed the answer. This reads the same
strategy object the run trades with, so the explanation cannot disagree with
the trade.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from apps.cli.paper_book import build_strategy
from apps.cli.paper_cycle import Market, run_cycle_for
from apps.cli.paper_market import latest_view
from core.instruments import InstrumentId
from quant.strategies.baselines import CrossSectionalMomentum
from trading.paper.session import CycleReport
from trading.paper.state import PaperState

__all__ = ["Ranking", "preview", "rank_market", "score_alone"]


@dataclass(frozen=True)
class Ranking:
    """The order the algorithm put its candidates in, and where it drew the line."""

    session: date
    strategy: str
    lookback: int
    skip: int
    #: Past return per candidate, best first.
    scores: dict[InstrumentId, float]
    #: Share of the account per chosen name.
    weights: dict[InstrumentId, Decimal]
    #: How many are held at once.
    places: int

    def place(self, instrument_id: InstrumentId) -> int | None:
        """1 for the strongest. None when it was not ranked."""
        for position, name in enumerate(self.scores, start=1):
            if name == instrument_id:
                return position
        return None

    @property
    def last_chosen_score(self) -> float | None:
        """What the weakest chosen share scored: the bar to clear."""
        chosen = [score for name, score in self.scores.items() if name in self.weights]
        return min(chosen, default=None)


def rank_market(market: Market, args: argparse.Namespace) -> Ranking:
    strategy = build_strategy(args)
    assert isinstance(strategy, CrossSectionalMomentum)
    view = latest_view(market.history, market.universe)
    scores = strategy.scores(view)
    held = {name: weight for name, weight in strategy(view).weights.items() if weight != 0}
    return Ranking(
        session=market.prices.session,
        strategy=strategy.name,
        lookback=strategy.lookback_bars,
        skip=strategy.skip_bars,
        scores=dict(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))),
        weights=held,
        places=strategy.places(len(scores)) if scores else 0,
    )


def score_alone(market: Market, args: argparse.Namespace, name: InstrumentId) -> float | None:
    """What one share outside the running would have scored, on the same measure."""
    strategy = build_strategy(args)
    assert isinstance(strategy, CrossSectionalMomentum)
    return strategy.scores(latest_view(market.history, (name,))).get(name)


def preview(
    state: PaperState, market: Market, args: argparse.Namespace
) -> tuple[PaperState, CycleReport]:
    """What one cycle would do to this account, without doing it.

    Returns the account as it would then stand, and the orders that got it there.
    """
    after = copy.deepcopy(state)
    return after, run_cycle_for(after, market, args)
