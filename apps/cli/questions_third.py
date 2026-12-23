"""The third round of registered questions -- MASTER_PLAN §5.1.

Written before the file it reads had been downloaded.
"""

from __future__ import annotations

from apps.cli.question import question, standard_kill, standard_success
from engine.experiments.registry import Hypothesis

__all__ = ["THIRD_ROUND"]

THIRD_ROUND: tuple[Hypothesis, ...] = (
    question(
        "A rise in the share of volume taken to delivery precedes higher returns on NSE",
        "Most volume is squared off within the day. When more of it than usual for a company is "
        "taken home, somebody is building a position, and a large buyer needs weeks to finish. "
        "The counterparty is the day trader and the holder selling into that demand, neither of "
        "whom acts on a figure published after the close.",
        "The five-session delivered share less its sixty-session norm has positive 21d IC",
        standard_success(),
        standard_kill(),
    ),
)
