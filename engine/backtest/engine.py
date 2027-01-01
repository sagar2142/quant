"""The backtest event loop — MASTER_PLAN §14, PDF §14.

The scientific instrument. Everything else in the research plane exists to feed
it or to interrogate its output, which is why the plan budgets more time here
than anywhere else.

**The central invariant, enforced structurally:**

    decision on bar T  →  fill on bar T+1

The strategy is handed a `MarketView` built from `receive_time <= decision_time`
and nothing else. The fill simulator is handed bar T+1 and nothing else. There
is no code path by which the decision bar's prices can reach the fill, so the
commonest source of fake backtest profit (§7.6) is unreachable rather than
merely discouraged.

**Corporate actions apply to positions**, overnight — after the last session at
the old price is valued and decided on, and before anything fills at the new
one. A split multiplies your share count and halves your average price, exactly
as it does to a real holding (`data.corpactions`), and does the same to an order
sized the evening before.

**The strategy may be shown other prices than the account trades at.** A rule
that ranks on past return has to read prices with splits taken out, and an
order has to pay what the share cost that day. `Shown` carries the first.

**Determinism.** No wall-clock reads, no unseeded randomness, no dict-ordering
dependence. Two runs over the same data version with the same spec produce
byte-identical equity curves, which is the M3 gate.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import datetime
from decimal import Decimal

import numpy as np
import numpy.typing as npt
import polars as pl

from core.clock import as_decision_time
from core.instruments import Instrument, InstrumentId
from data.corpactions.actions import CorporateActionBook
from engine.accounting import Portfolio
from engine.backtest.context import (
    BacktestConfig,
    BacktestResult,
    MarketModel,
    RunState,
    Shown,
    validate_history,
)
from engine.backtest.execution import execute_order
from engine.backtest.fills import FillModel
from engine.backtest.ledger import equity_row, marks_from, safe_equity
from engine.backtest.overnight import apply_overnight, in_new_shares
from engine.backtest.sizing import OrderPlanner, SizingConfig, without_buys
from engine.backtest.slices import (
    rows_by_instrument,
    session_bounds,
    visible_prefix,
)
from engine.costs.model import CostModel
from quant.strategies.base import MarketView, Strategy, partition_by_instrument

__all__ = ["BacktestEngine"]


def _allowed(
    result: BacktestResult,
    planned: list[tuple[InstrumentId, Decimal]],
    barred: Collection[InstrumentId],
) -> list[tuple[InstrumentId, Decimal]]:
    """The planned orders less any purchase of a barred share, both counted."""
    orders = without_buys(planned, barred)
    result.orders_held_back += len(planned) - len(orders)
    result.orders_generated += len(orders)
    return orders


class BacktestEngine:
    """Bar-driven simulator.

    Args:
        strategy: Produces target weights. Never sees the portfolio.
        market: Costs, fills, instrument master and corporate actions.
        config: Sizing and turnover controls.
    """

    def __init__(
        self,
        strategy: Strategy,
        market: MarketModel,
        config: BacktestConfig | None = None,
    ) -> None:
        self.strategy = strategy
        self.market = market
        self.config = config or BacktestConfig()
        self.planner = OrderPlanner(
            market.instruments,
            SizingConfig(
                rebalance_threshold=self.config.rebalance_threshold,
                min_order_value=self.config.min_order_value,
                cost_headroom=self.config.cost_headroom,
            ),
        )

    @property
    def cost_model(self) -> CostModel:
        return self.market.cost_model

    @property
    def fill_model(self) -> FillModel:
        return self.market.fill_model

    @property
    def instruments(self) -> dict[InstrumentId, Instrument]:
        return self.market.instruments

    @property
    def actions(self) -> CorporateActionBook:
        return self.market.actions

    def run(
        self,
        history: pl.DataFrame,
        universe: tuple[InstrumentId, ...] | None = None,
        shown: Shown | None = None,
        no_buys: Mapping[datetime, Collection[InstrumentId]] | None = None,
    ) -> BacktestResult:
        """Replay `history` bar by bar.

        Args:
            history: Long format — event_time, receive_time, instrument_id,
                open, high, low, close, volume.
            universe: Tradable names. Defaults to everything in `history`.
                Where the list moves, everything that was ever on it.
            shown: What the strategy sees when it is not simply `history` and
                `universe`: prices with splits taken out, a list that changes.
            no_buys: Shares not to be bought, by the session decided on. May
                use that session's close: the order goes in the next morning.

        Raises:
            ValueError: if required columns are missing or history is empty.
        """
        validate_history(history)
        history = history.sort(["event_time", "instrument_id"])
        timestamps = history["event_time"].unique().sort().to_list()

        if universe is None:
            universe = tuple(sorted(history["instrument_id"].unique().to_list()))
        shown = shown or Shown()
        seen = (
            history if shown.prices is None else shown.prices.sort(["event_time", "instrument_id"])
        )

        portfolio = Portfolio(
            cash=self.config.initial_cash,
            margin_allowance=self.config.margin_allowance,
        )
        result = BacktestResult(
            equity_curve=pl.DataFrame(),
            trades=pl.DataFrame(),
            final_portfolio=portfolio,
            config=self.config,
            strategy_fingerprint=self.strategy.spec.fingerprint(),
        )

        state = RunState(portfolio=portfolio, result=result)

        # Cumulative last-seen close per name. Valuation reads THIS, never the
        # single session's cross-section: a held name that stops trading — a
        # suspension, a rename, a delisting — keeps its last traded mark, which
        # is exactly what a real ledger does. Falling back to average price
        # instead silently erases the position's entire unrealised P&L from the
        # curve and re-books it the day the mistake is noticed.
        last_marks: dict[InstrumentId, Decimal] = {}

        # Split once for the whole run: filtering the full frame per name per
        # bar made a backtest quadratic in its own length. The partition is
        # unfiltered; each view applies its own cutoff.
        partition = partition_by_instrument(seen, only=universe)

        # Row boundaries per session, and the prefix each decision can see.
        #
        # The frame is sorted by event_time, so a session is a contiguous slice
        # and binary search finds it, where a filter scanned the whole frame on
        # every bar. Nothing about what a strategy can observe changes.
        # Marks are cut from a universe-filtered copy, not from the whole
        # panel. Everything that reads them — valuation, borrow, sizing — is
        # scoped to names the book can hold, so converting the other two
        # thousand names in every session to `Decimal` was work whose result
        # was discarded. The strategy's own view is still built from the
        # unfiltered history, because a strategy may legitimately look outside
        # its tradable set for context.
        tradable = history.filter(pl.col("instrument_id").is_in(list(universe)))
        sessions = session_bounds(tradable, timestamps)
        visible = visible_prefix(seen, timestamps)

        # The last close *observable* at each decision point, folded forward
        # one prefix at a time.
        #
        # **Not `last_marks`.** That one is the valuation mark and includes the
        # decision session's own close, because the ledger values the book at
        # today's price. What a strategy may see is `receive_time <= as_of`,
        # which excludes a bar that closed at 15:30 and published at 18:00 —
        # today's close among them. Seeding a view from `last_marks` handed the
        # strategy the very bar it was deciding on, and the run's return went
        # from 3.61% to 4.64%: look-ahead, wearing the shape of an optimisation.
        #
        # The prefixes only grow, so each row is folded in once and the whole
        # run costs one pass over the frame rather than one aggregate per bar.
        observable_closes: dict[InstrumentId, float] = {}
        consumed = 0

        # Stop one short: the final bar can never be an execution bar, so it can
        # never be a decision bar either.
        for index in range(len(timestamps) - 1):
            decision_ts = timestamps[index]
            execution_ts = timestamps[index + 1]
            result.bars_processed += 1

            marks = marks_from(sessions[index])
            last_marks.update(marks)

            if visible:
                prefix = visible[index]
                if prefix.height > consumed:
                    # Sorted by (event_time, instrument_id), so a later row for
                    # a name overwrites an earlier one and the dict ends up
                    # holding each name's most recent observable close.
                    fresh = prefix.slice(consumed, prefix.height - consumed)
                    observable_closes.update(
                        zip(
                            fresh["instrument_id"].to_list(),
                            fresh["close"].to_list(),
                            strict=True,
                        )
                    )
                    consumed = prefix.height

            # Charged before the bar is valued, so the cost of carrying a short
            # lands on the session it was carried through. One session per bar:
            # a book held without trading still pays, which is the whole point
            # of pricing time rather than transactions.
            self._charge_borrow(portfolio, last_marks)

            # Recorded *before* this bar's orders execute, and that ordering is
            # the whole point. Orders placed here fill on bar T+1, and appending
            # afterwards booked the resulting position into the row stamped T
            # while marking it at T's close — a price from before the trade. A
            # buy filled at an open of 130 against a close of 100 showed a 23%
            # loss on the bar *preceding* the trade. The fill now lands in the
            # row for T+1, valued at T+1's close, where it happened.
            state.equity.append(equity_row(decision_ts, portfolio, last_marks))
            if not self._decides_on(index):
                apply_overnight(self.actions, portfolio, last_marks, (decision_ts, execution_ts))
                continue

            view = self._build_view(
                seen,
                decision_ts,
                universe if shown.members is None else shown.members.at(decision_ts),
                partition,
                prefix=visible[index] if visible else None,
                # A copy, so a strategy that mutates what it is handed cannot
                # corrupt the next bar's view. Only on rebalance bars, so the
                # copy is paid `n_sessions / rebalance_every` times.
                known_closes=dict(observable_closes) if visible else None,
            )
            targets = self.strategy(view)

            equity = safe_equity(portfolio, last_marks)
            # Sizing still uses the session's own marks: a name with no bar
            # today cannot be traded today, and pricing an order off a stale
            # close would be an order at a price that does not exist.
            planned = self.planner.plan(portfolio, targets.weights, marks, equity)
            orders = _allowed(result, planned, (no_buys or {}).get(decision_ts, ()))
            rebased = apply_overnight(
                self.actions,
                portfolio,
                last_marks,
                (decision_ts, execution_ts),
                ordered=[name for name, _ in orders],
            )

            # One index for the whole execution bar rather than a filter per
            # order. Built only when there are orders to fill.
            execution_rows = rows_by_instrument(sessions[index + 1]) if orders else {}
            for instrument_id, quantity in orders:
                if execute_order(
                    self,
                    state,
                    instrument_id,
                    in_new_shares(quantity, rebased.get(instrument_id)),
                    execution_rows.get(instrument_id),
                    execution_ts,
                ):
                    result.orders_filled += 1

        # Value the book on the final bar so the curve ends where the data does.
        # This is also where the last execution bar's fills are recorded, since
        # the loop stops one short of it.
        if timestamps:
            last_marks.update(marks_from(sessions[-1]))
            state.equity.append(equity_row(timestamps[-1], portfolio, last_marks))

        result.equity_curve = pl.DataFrame(state.equity) if state.equity else pl.DataFrame()
        result.trades = pl.DataFrame(state.trades) if state.trades else pl.DataFrame()
        result.final_portfolio = portfolio
        return result

    # ── internals ───────────────────────────────────────────────────────────

    def _decides_on(self, index: int) -> bool:
        """Whether the book is re-decided on this bar or only held.

        The strategy is skipped entirely between rebalances, not run and
        discarded: a threshold-filtered no-op still pays the planner's
        rounding, and over a long run those add up to a position the signal
        never asked for.
        """
        lookback = self.strategy.spec.lookback
        if index + 1 < lookback:
            return False
        return (index - lookback) % max(1, self.config.rebalance_every) == 0

    def _build_view(  # noqa: PLR0913, PLR0917 - a decision point is its inputs
        self,
        history: pl.DataFrame,
        decision_ts: datetime,
        universe: tuple[InstrumentId, ...],
        partition: dict[InstrumentId, tuple[pl.DataFrame, npt.NDArray[np.datetime64]]]
        | None = None,
        prefix: pl.DataFrame | None = None,
        known_closes: dict[InstrumentId, float] | None = None,
    ) -> MarketView:
        """Everything observable at the decision point, and nothing else.

        Filters on `receive_time`, not `event_time`: a bar that closed at 15:30
        but published at 18:00 is not observable at 15:30 (§3.3).

        Args:
            partition: The whole history split by instrument, built once for
                the run. Passed through to the view so `series` is a lookup
                rather than a scan of the entire frame; the view applies the
                same `receive_time` cutoff to it, so what a strategy can see is
                unchanged.
            prefix: The observable rows, already sliced. Supplied when
                receive_time is monotone, in which case the cutoff is a prefix
                and slicing it is a binary search rather than a full scan. Falls
                back to the filter when it is not, because a prefix would then
                be the wrong rows rather than merely a slower way to the right
                ones.
            known_closes: The running last-seen close per name, which the loop
                already maintains for valuation. Without it `latest_close`
                re-aggregates a growing prefix on every bar — 92% of a
                backtest's runtime, and quadratic in the length of the run.
        """
        decision_time = as_decision_time(decision_ts)
        observable = (
            prefix
            if prefix is not None
            else history.filter(pl.col("receive_time") <= decision_time)
        )
        return MarketView(
            as_of=decision_time,
            history=observable,
            universe=universe,
            partition=partition,
            known_closes=known_closes,
        )

    def _charge_borrow(self, portfolio: Portfolio, marks: dict[InstrumentId, Decimal]) -> None:
        """Deduct one session of borrow on every open short.

        Valued at last-seen marks, like everything else in the loop: a short in
        a name that stopped printing still has to be borrowed.

        A long-only run does no arithmetic here at all — the loop body never
        executes, because nothing is short — so this cannot change any result
        already measured.
        """
        shorts = {
            instrument_id: position.market_value(marks[instrument_id])
            for instrument_id, position in portfolio.open_positions().items()
            if position.is_short and instrument_id in marks
        }
        if not shorts:
            return
        charge = self.market.borrow.session_charge(shorts)
        if charge > 0:
            portfolio.apply_funding(charge)
