"""The fourth round of registered questions -- MASTER_PLAN §5.1.

One question, and it should have been the first: does the ranking the evening
run has traded since September 2026 pick better shares than it leaves behind?

**This was asked late, and the answer has to be read that way.** Momentum had
been scored on this panel before, and the same rule had been through exploratory
gauntlet runs, on a list of shares fixed at the end of the period. What had not
been done when this was written is measuring the rule on the list as it stood
each evening. So the years up to June 2025 can reject it, and passing them is
weak evidence. The locked year is what could confirm it.

The numbers in the question are the algorithm's own settings when it was asked.
A test fails if the algorithm moves away from them, because a verdict on one
rule says nothing about another.
"""

from __future__ import annotations

from apps.cli.question import question, standard_kill, standard_success
from engine.experiments.registry import Hypothesis

__all__ = ["ALGORITHM_QUESTION", "FOURTH_ROUND"]

#: How the statement begins, which is what ties it to its test and its badge.
ALGORITHM_QUESTION = "Past return over sixty sessions ranks the most-traded NSE shares"

FOURTH_ROUND: tuple[Hypothesis, ...] = (
    question(
        f"{ALGORITHM_QUESTION} by what they return next",
        "News about a company reaches its price over weeks, because many holders act late or "
        "wait to see others act first, so a share that has risen for a quarter has part of the "
        "move left. The counterparty is the holder who sells a winner early to bank the gain, "
        "and the one who keeps a loser to avoid admitting it. The last week is left out because "
        "short moves tend to reverse.",
        "Ranked by return over 60 sessions less the last 5, higher places have positive 21d IC, "
        "and the top 30% beats the average of the list after costs",
        {
            **standard_success(),
            "held_excess_after_costs": "> 0",
            "list": "the 200 most traded, chosen again every session by the algorithm's filter",
            "basis": "seen before on a fixed list; passing here is weak evidence, see the module",
        },
        {**standard_kill(), "or_held_excess": "<= 0"},
    ),
)
