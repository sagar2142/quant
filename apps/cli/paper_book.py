"""How the paper book is configured — MASTER_PLAN §8, §35.

Separated from the cycle itself because it answers a different question. The
cycle asks *what happened this session*; this asks *what book is being traded*,
which is a claim that has to agree with the risk engine and with the backtest
the drift is measured against. Keeping it beside the orchestration made that
agreement easy to miss, and it was missed.
"""

from __future__ import annotations

import argparse
from decimal import Decimal

import polars as pl

from quant.strategies.base import Strategy
from quant.strategies.baselines import CrossSectionalMomentum
from trading.paper.state import PaperState
from trading.risk.limits import RiskLimits

__all__ = ["book_name", "build_strategy", "rebalance_due"]


def build_strategy(args: argparse.Namespace) -> Strategy:
    """The book this cycle trades, sized to fit the risk engine.

    **The position cap is read from the limits, not restated here.** The
    strategy used to carry its own 0.15 while the engine enforced 0.10, and
    `gross / count` honoured neither: 0.9 over the eight names the universe
    actually produced came to 0.1125 each, so every order was rejected on
    `position_size` and the cycle submitted nothing while reporting success.

    Two numbers that must agree are now one number. Whatever the limit is, the
    strategy fits inside it -- under-deployed if the name count is low, which
    is the direction that cannot breach a limit (§8).
    """
    return CrossSectionalMomentum(
        lookback_bars=args.lookback,
        skip_bars=args.skip,
        top_fraction=Decimal("0.3"),
        gross=args.gross,
        max_position=RiskLimits().max_position_pct,
    )


def rebalance_due(state: PaperState, history: pl.DataFrame, every: int) -> bool:
    """Whether this session re-decides the book or only values it.

    Counted in sessions the market held, not cycles this machine ran: a missed
    evening must not push the next decision back a day.
    """
    if every <= 1 or state.last_rebalance is None:
        return True
    since = history.filter(pl.col("event_time").dt.date() > state.last_rebalance)
    return since["event_time"].dt.date().n_unique() >= every


def book_name(args: argparse.Namespace) -> str:
    """What to call this account. The daily one keeps the name it started with."""
    every = args.rebalance_every
    if args.with_ai:
        return "paper-momentum-ai"
    return "paper-momentum" if every <= 1 else f"paper-momentum-{every}d"
