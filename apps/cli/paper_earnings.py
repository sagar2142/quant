"""The paper account that holds the best earnings surprises -- MASTER_PLAN §35.

The idea passed its one final test on 2 January 2027 and by little: in the
locked year the account was 0.6% ahead of the average of the shares it chose
from, which cannot be told from luck. What is left to find out is whether it
earns anything from here on, in an account that existed before the prices did.

**The rules are the tested ones.** The 200 most traded shares, the best-scored
fifth in equal amounts, chosen again every 21 sessions. They are read from the
test and not written out again, and the scores come from the function it used.

Two things differ from the test and are meant to. Orders go through the risk
checks every other account has and the test had none of: nothing is bought just
before its results, no more than three tenths go into shares that move together,
and no order is placed while the account is a tenth below its best. And orders
fill at the evening's close, like the other accounts', where the test paid the
next morning's price.

**It is judged against the average of its list, not on its own.** An account
that is always in shares rises when shares rise.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import date
from decimal import Decimal

import polars as pl

from apps.cli.fair_account import CHOICES, EVERY, TOP, scores_by_share
from apps.cli.panels import ENTRY, build_panel
from core.instruments import InstrumentId
from quant.research.factors import Factor
from quant.research.relative import average_of_list
from quant.strategies.top_scores import TopScores
from trading.paper.state import PaperStateStore
from trading.risk.limits import RiskLimits

__all__ = ["CHOICES", "EARNINGS_BOOK", "EVERY", "MINUTES", "AgainstList", "TooFewScoresError"]
__all__ += ["against_list", "earnings_strategy", "keep_against", "newest_against"]

#: The folder it lives in under the paper accounts, and its name in the console.
EARNINGS_BOOK = "earnings"

#: A full change is forty sales and forty purchases, and the risk engine allows
#: twenty orders a minute.
MINUTES = 4

#: Less of the list than this with a score means the filings did not arrive. In
#: the years it was tested on there were never fewer than three in ten.
FEWEST_SCORED = 0.25

AGAINST_FILE = "against_list.json"

NO_SCORES = pl.Schema(
    {"event_time": pl.Datetime("us", "UTC"), "instrument_id": pl.String(), "signal": pl.Float64()}
)


class TooFewScoresError(RuntimeError):
    """Nothing to choose by. Trading on it would sell whatever has no score."""

    def __init__(self, scored: int, listed: int) -> None:
        super().__init__(
            f"only {scored} of {listed} shares have an earnings score, so nothing was traded: "
            "look at the company results feed"
        )


def earnings_strategy(history: pl.DataFrame | None) -> TopScores:
    """The strategy, scored for the newest session of `history`.

    Args:
        history: Everything in the panel. None on an evening between choices,
            when scoring eight years of prices would change nothing.

    Raises:
        TooFewScoresError: When too little of the list has a score.
    """
    scores = pl.DataFrame(schema=NO_SCORES)
    if history is not None:
        scores = _newest_scores(history)
    return TopScores(scores, top_fraction=TOP, max_position=RiskLimits().max_position_pct)


def _newest_scores(history: pl.DataFrame) -> pl.DataFrame:
    """This evening's score of every share that has one."""
    panel = build_panel(history, CHOICES)
    members = panel.shown.members if panel else None
    if panel is None or members is None:
        raise TooFewScoresError(0, CHOICES)
    listed = members.lists[-1]
    chosen_from = replace(panel, history=_under_one_ticker(panel.history, listed))
    scores = scores_by_share(chosen_from, Factor.EARNINGS_SURPRISE)
    tonight = scores.filter(pl.col("event_time") == history["event_time"].max())
    if tonight.height < FEWEST_SCORED * len(listed):
        raise TooFewScoresError(tonight.height, len(listed))
    return tonight


def _under_one_ticker(history: pl.DataFrame, listed: tuple[InstrumentId, ...]) -> pl.DataFrame:
    """The listed companies' prices, each under the ticker it has tonight.

    Scoring asks for a year of prices under one ticker. Looking back over the
    tested years a company that had changed its ticker went on to have that year,
    so the test scored it. On the evening itself it has not, and the account
    would have passed over Motherson and Zydus for a year each.
    """
    return history.filter(pl.col("instrument_id").is_in(list(listed))).with_columns(
        pl.col("symbol").sort_by("event_time").last().over("instrument_id")
    )


@dataclass(frozen=True)
class AgainstList:
    """What the account and the average of its list have each made since it began."""

    since: date
    session: date
    #: After every cost, the first purchases' included.
    account: float
    #: Every share on the list in equal amounts, and no costs.
    average: float

    @property
    def ahead(self) -> float:
        return self.account - self.average

    def format(self) -> str:
        return (
            f"against its list: {self.account:+.2%} since {self.since}, "
            f"the average {self.average:+.2%}, so {self.ahead:+.2%}"
        )


def against_list(store: PaperStateStore, history: pl.DataFrame) -> AgainstList | None:
    """The account beside the average of the shares it chose from.

    Both are counted from the close of its first evening, where the account
    bought, to the close of its newest. None before the account has started.
    """
    rows = store.equity_history()
    if not rows:
        return None
    since, session = (date.fromisoformat(str(rows[i]["session"])[:10]) for i in (0, -1))
    day = pl.col("event_time").dt.date()
    until = history.filter(day <= session)
    sessions = until["event_time"].unique().sort()
    held = sessions.filter(sessions.dt.date() >= since)
    # The list of the first evening looks back this far.
    first = max(0, sessions.len() - held.len() - ENTRY.lookback_days)
    panel = build_panel(until.filter(pl.col("event_time") >= sessions[first]), CHOICES)
    if panel is None or panel.shown.members is None:
        return None
    moves = average_of_list(panel.signals, panel.shown.members, held.to_list())
    started = _began_with(store, rows[0])
    return AgainstList(
        since=since,
        session=session,
        account=float(Decimal(str(rows[-1]["equity"])) / started - 1),
        average=float((1 + moves).prod() - 1),
    )


def _began_with(store: PaperStateStore, first: dict[str, object]) -> Decimal:
    """The money it was given: what the first evening left over, and what it spent."""
    spent = [
        Decimal(fill["quantity"]) * Decimal(fill["price"]) + Decimal(fill["costs"])
        for fill in store.fill_history()
        if fill["session"] == first["session"]
    ]
    return Decimal(str(first["cash"])) + sum(spent, start=Decimal(0))


def keep_against(store: PaperStateStore, found: AgainstList) -> None:
    """Saved for the console, which cannot wait for the prices to be read."""
    path = store.root / AGAINST_FILE
    scratch = path.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(asdict(found), default=str), encoding="utf-8")
    scratch.replace(path)


def newest_against(store: PaperStateStore) -> AgainstList | None:
    """The comparison of the newest evening, or None when there is none to show."""
    try:
        raw = json.loads((store.root / AGAINST_FILE).read_text(encoding="utf-8"))
        return AgainstList(
            since=date.fromisoformat(raw["since"]),
            session=date.fromisoformat(raw["session"]),
            account=float(raw["account"]),
            average=float(raw["average"]),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
