"""Ask Claude to look over the evening's choices -- MASTER_PLAN §20.

    python -m apps.cli.review            # once per session, after the prices land
    python -m apps.cli.review --show     # what it would be told, without asking

Run by the evening job after the ordinary account has traded, so nothing that
goes wrong here can cost that account its evening. The answer is written down
for `apps.cli.paper --with-ai`, which trades a second account on it.

Exit codes: 0 there is an answer on record, or the check is switched off;
1 there is not.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import polars as pl

from ai.claude import MODEL, Answer, NoAnswerError, Question, ask
from ai.review import ShareFacts, check_answer, review_question
from apps.cli.ai_notes import AI_BOOK, Asked, Note, keep_note, note_for, too_late
from apps.cli.backtest import load_panel
from apps.cli.paper import parse_args as paper_args
from apps.cli.paper_cycle import Market
from apps.cli.paper_market import most_traded, results_ahead
from apps.cli.paper_plan import Ranking, rank_market
from core.clock import as_decision_time, utc_now
from core.config import settings
from core.instruments import InstrumentId
from data.store.bars import NoDataError
from data.store.panel import PanelStore
from data.store.sectors import SectorStore

__all__ = ["run", "share_facts"]

SESSIONS_A_YEAR = 250
WEEK = 5
MONTH = 20
#: Figures are read by a person's eye in the record, so not to twelve places.
PLACES = 4


def _change(closes: pl.Series, sessions: int) -> float | None:
    if closes.len() <= sessions:
        return None
    return round(float(closes[-1] / closes[-1 - sessions] - 1), PLACES)


def _volatility(closes: pl.Series) -> float | None:
    if closes.len() <= MONTH:
        return None
    spread = closes.tail(MONTH + 1).pct_change().drop_nulls().std()
    if not isinstance(spread, float):
        return None
    return round(float(spread * SESSIONS_A_YEAR**0.5), PLACES)


def _below_high(closes: pl.Series) -> float | None:
    high = closes.tail(SESSIONS_A_YEAR).max()
    if not isinstance(high, float) or not high:
        return None
    return round(1 - float(closes[-1]) / high, PLACES)


def share_facts(
    market: Market, ranking: Ranking, lake: Path
) -> tuple[list[ShareFacts], dict[str, InstrumentId]]:
    """What is said about each chosen share, strongest first."""
    symbols = dict(market.priced.select("instrument_id", "symbol").iter_rows())
    due = results_ahead(lake)
    industries = SectorStore(lake).view(as_of=as_decision_time(utc_now()))
    facts, chosen = [], {}
    for rank, (name, score) in enumerate(ranking.scores.items(), start=1):
        if name not in ranking.weights:
            continue
        closes = market.signals.filter(pl.col("instrument_id") == name).sort("event_time")["close"]
        symbol = symbols.get(name, str(name))
        chosen[symbol] = name
        facts.append(
            ShareFacts(
                symbol=symbol,
                industry=industries.industry_of(str(name)),
                rank=rank,
                rise_ranked_on=round(score, PLACES),
                change_1_session=_change(closes, 1),
                change_5_sessions=_change(closes, WEEK),
                change_20_sessions=_change(closes, MONTH),
                below_year_high=_below_high(closes),
                yearly_volatility=_volatility(closes),
                results_in_days=due.get(name),
            )
        )
    return facts, chosen


def _ask_in_time(question: Question, session: date) -> Answer:
    """The answer, unless the market opened again before it came.

    Looked at twice, because the machine can sleep between the two.
    """
    missed = NoAnswerError("the market has opened again since these were picked")
    if too_late(session, utc_now()):
        raise missed
    answer = ask(question)
    if too_late(session, utc_now()):
        raise missed
    return answer


def _report(note: Note) -> None:
    print(f"AI check of {note.session}, {note.searches} web search(es)\n\n{note.summary}\n")
    for share in note.shares:
        source = f" ({share.source})" if share.source else ""
        print(f"  {share.view.upper():<8}{share.symbol:<14}{share.reason}{source}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask Claude to look over tonight's choices")
    parser.add_argument("--state-dir", type=Path, default=Path("paper") / AI_BOOK)
    parser.add_argument("--show", action="store_true", help="Print the question and stop")
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not settings.ai_check and not args.show:
        print("the AI check is switched off (NEUTRON_AI_CHECK=0)")
        return 0

    rule = paper_args([])
    panel = PanelStore(settings.lake, venue="NSE")
    try:
        history = load_panel(panel)
    except NoDataError as exc:
        print(exc)
        return 1
    # No trade-for-trade prices: the rule never chooses one of those.
    market = Market(history, most_traded(history, rule.top), pl.DataFrame())
    ranking = rank_market(market, rule)

    done = note_for(args.state_dir, ranking.session)
    if done is not None and done.checked and not args.show:
        print(f"the choices of {ranking.session} have been checked already")
        return 0

    facts, chosen = share_facts(market, ranking, settings.lake)
    question = review_question(ranking.session, facts)
    if args.show:
        print(f"{question.role}\n\n{question.text}")
        return 0

    asked = Asked(ranking.session, MODEL, chosen)
    try:
        answer = _ask_in_time(question, ranking.session)
        note = keep_note(args.state_dir, asked, check_answer(answer.data, facts), answer.searches)
    except NoAnswerError as exc:
        keep_note(args.state_dir, asked, str(exc))
        print(f"no AI check tonight: {exc}")
        return 1
    _report(note)
    return 0


if __name__ == "__main__":
    sys.exit(run())
