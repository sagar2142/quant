"""Holding the best-scored shares of a list that moves -- MASTER_PLAN §6, §14.

`SignalStrategy` looks scores up by ticker and carries a share's last score
forward until a new one arrives. Neither suits a score that expires. An earnings
surprise counts for ninety days, and a company that stops reporting would have
kept its last one, and its place in the account, for years.

Here a share has the score stamped on the newest scored session or it has none,
and scores are keyed by the share's identity.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime
from decimal import Decimal

import numpy as np
import polars as pl

from core.instruments import InstrumentId
from quant.strategies.base import MarketView, Strategy, StrategySpec, TargetWeights
from quant.strategies.signal import FORWARD_PREFIX, ForwardLeakError
from quant.strategies.weighting import capped

__all__ = ["TopScores"]


class TopScores(Strategy):
    """Equal amounts of the top fraction of the shares that have a score.

    Args:
        scores: `event_time`, `instrument_id`, `signal`. A session's scores may
            use what was public by that evening: the order goes in next morning.
        top_fraction: Share of the scored members to hold.
    """

    def __init__(
        self,
        scores: pl.DataFrame,
        *,
        top_fraction: Decimal,
        max_position: Decimal = Decimal("0.10"),
    ) -> None:
        leaked = [c for c in scores.columns if c.startswith(FORWARD_PREFIX)]
        if leaked:
            raise ForwardLeakError(leaked)
        if not 0 < top_fraction <= 1:
            raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")
        super().__init__(
            StrategySpec(
                name="top_scores",
                universe="dynamic",
                timeframe="1d",
                parameters={"top_fraction": str(top_fraction)},
                lookback=1,
                max_position=max_position,
                max_gross=Decimal(1),
            )
        )
        self.top_fraction = top_fraction
        ordered = scores.sort(["event_time", "instrument_id"])
        stamps = ordered["event_time"]
        self._sessions: list[datetime] = stamps.unique().sort().to_list()
        self._starts = [
            *stamps.search_sorted(pl.Series(self._sessions, dtype=stamps.dtype)).to_list(),
            ordered.height,
        ]
        self._names = ordered["instrument_id"].to_list()
        self._signals = ordered["signal"].to_numpy()

    def scores_at(self, view: MarketView) -> dict[InstrumentId, float]:
        """The newest session's scores by the decision, for shares on the list."""
        found = bisect_right(self._sessions, view.as_of) - 1
        if found < 0:
            return {}
        rows = range(self._starts[found], self._starts[found + 1])
        offered = frozenset(view.universe)
        return {
            InstrumentId(self._names[row]): float(self._signals[row])
            for row in rows
            if self._names[row] in offered and np.isfinite(self._signals[row])
        }

    def generate(self, view: MarketView) -> TargetWeights:
        # Ties break on the identifier, so two runs hold the same shares.
        ranked = sorted(self.scores_at(view).items(), key=lambda kv: (-kv[1], kv[0]))
        if not ranked:
            return TargetWeights(view.as_of, {})
        chosen = ranked[: max(1, int(len(ranked) * self.top_fraction))]
        weight = Decimal(1) / Decimal(len(chosen))
        return TargetWeights(
            view.as_of, capped({name: weight for name, _ in chosen}, self.spec.max_position)
        )
