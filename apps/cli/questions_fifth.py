"""The fifth round of registered questions -- MASTER_PLAN §5.1, §12.7.

One question: should the evening algorithm stop buying a share that has just
crashed?

**Where it came from.** CUPID lost 23% on 30 December 2026 and 32% the day
after, and the main paper account, which already held it, bought more on the
second evening. Both days are after every session this question is judged on, so
they suggested the rule and are no evidence for it.

**What was looked at before it was written.** How often the brake would have
been on, and how large the falls were. Of 285 falls among the shares the
algorithm would have held, one was a bonus issue too small for the split
detector to tell from a crash. The brake would take it for a crash on a live
evening too, so it is left in. Nothing that happened after a fall was looked at.

**Why neither number was chosen by trying several.** A tenth is the fall the
opening screen already warned about. Five sessions is the stretch the ranking
leaves out, so the brake ends when the ranking can see the fall for itself.
"""

from __future__ import annotations

from apps.cli.question import question
from engine.experiments.registry import Hypothesis

__all__ = ["BRAKE_QUESTION", "FIFTH_ROUND"]

#: How the statement begins, which is what ties it to its test.
BRAKE_QUESTION = "Not buying a share for five sessions from a one-day fall of a tenth"

FIFTH_ROUND: tuple[Hypothesis, ...] = (
    question(
        f"{BRAKE_QUESTION} or more improves the evening algorithm",
        "Bad news takes days to be sold on: funds sell in parts, lenders sell shares pledged "
        "against loans, and buyers wait to learn more. The algorithm leaves out the last five "
        "sessions, so it sees none of this and buys the share back up to its usual size from "
        "holders who are still selling. The case against is as well known: a fall that was only "
        "a rush to sell is followed by a bounce, and then the brake keeps the account out of it.",
        "Shares the algorithm holds that fell so within five sessions earn less over the next "
        "day than the others it holds, and the evening account has a higher Sharpe with the brake",
        {
            "after_fall_excess": "< 0",
            "t_stat": "<= -3.0",
            "sharpe_gain": "> 0",
            "counted_on": "what the algorithm would hold of the 200 most traded, chosen again "
            "every session, each session counting once",
            "account": "the evening account: the 30 most traded, 90% invested, none above 10%",
            "basis": "2019-01-01 to 2025-06-30, after costs; how often it acts was counted first",
            "then": "a paper account of its own, not a change to the main one: the ranking "
            "underneath is rejected, and a brake does not repair it",
        },
        {
            "after_fall_excess": ">= 0",
            "or_sharpe_gain": "<= 0",
            "not_judged": "yearly return and worst fall, which are printed. The worst fall comes "
            "from days when nearly everything fell, so it says little about this rule",
        },
    ),
)
