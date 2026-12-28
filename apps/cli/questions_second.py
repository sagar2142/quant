"""The second round of registered questions -- MASTER_PLAN §5.1.

Written before any of them was measured on this panel, and not to be edited
since: a question that needs rewording is abandoned on the record and asked
again.

The first round was price and volume throughout, and so was everything it
rejected. Three of these read quarterly results instead. The fourth changes no
opinion about which shares to hold, only how much of them.
"""

from __future__ import annotations

from apps.cli.question import question, standard_kill, standard_success
from engine.experiments.registry import Hypothesis

__all__ = ["SECOND_ROUND"]

SECOND_ROUND: tuple[Hypothesis, ...] = (
    question(
        "Quarterly earnings yield predicts cross-sectional returns on NSE equities",
        "Buyers pay for growth stories and shun dull or troubled companies, so shares with high "
        "earnings against their price carry a discount that corrects as results keep arriving. "
        "The counterparty is the holder selling a disappointing name to buy an exciting one, and "
        "the risk being paid for is that some of the cheap ones are cheap for a reason.",
        "Top-quintile E/P, on the newest published quarter, outperforms the bottom at 21 days",
        standard_success(),
        standard_kill(),
    ),
    question(
        "Net margin predicts cross-sectional returns on NSE equities",
        "A company that keeps more of what it sells has pricing power that persists longer than "
        "the market assumes, because investors extrapolate the headline growth and neglect how "
        "profitable it is. The counterparty buys low-margin turnover growth at a price that "
        "needs the margin to arrive later.",
        "Top-quintile net margin outperforms the bottom by a positive net spread at 21 days",
        standard_success(),
        standard_kill(),
    ),
    question(
        "Prices keep drifting in the direction of an earnings surprise after NSE results",
        "Attention is limited in results season, when hundreds of companies report in the same "
        "week, so a change in earnings is absorbed over weeks and not on the day. The "
        "counterparty is the holder who sells into the first move, treating it as complete, and "
        "the investor who reads the filing late and buys after most of it has gone.",
        "EPS growth on the year-ago quarter, over price, has positive 21d IC for 90 days",
        standard_success(),
        standard_kill(),
    ),
    question(
        "Holding less of a momentum book in volatile markets improves its Sharpe ratio",
        "Volatility clusters and is not matched by higher returns, so a book of constant size "
        "takes its largest risk when it is paid least for it. Momentum is worst affected: its "
        "crashes come in the rebound after a turbulent fall. The counterparty is the investor "
        "constrained to stay fully invested. The scale only ever reduces: no leverage is used.",
        "Scaled to 15% annual volatility, the book has a higher net Sharpe and a smaller drawdown",
        {
            "dev_sharpe_gain": ">= 0.1",
            "dev_max_drawdown": "smaller than unscaled",
            "note": "15% target, 60-session estimate, 10% band, scale capped at 1",
        },
        {"dev_sharpe_gain": "<= 0", "or_dev_max_drawdown": "not smaller"},
    ),
)
