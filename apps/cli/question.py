"""The shape every registered question takes -- MASTER_PLAN §5.1, §5.3.

One split and one set of thresholds, shared by every catalogue, so that no
question can be given an easier test than its neighbours.
"""

from __future__ import annotations

from datetime import date

from engine.experiments.registry import Hypothesis

__all__ = ["DEV", "TEST", "VAL", "question", "standard_kill", "standard_success"]

#: The panel runs 2019-01-01 to 2026-07-31. Development takes the first five
#: years, validation the next eighteen months, and the final year is locked
#: (§5.3) — touched once per strategy, ever, through the repository's UNIQUE
#: constraint rather than through good intentions.
DEV = (date(2019, 1, 1), date(2023, 12, 31))
VAL = (date(2024, 1, 1), date(2025, 6, 30))
TEST = (date(2025, 7, 1), date(2026, 7, 31))


def question(
    statement: str,
    mechanism: str,
    prediction: str,
    success: dict[str, object],
    kill: dict[str, object],
) -> Hypothesis:
    """One pre-registered question, on the standard three-way split."""
    return Hypothesis(
        statement=statement,
        economic_mechanism=mechanism,
        prediction=prediction,
        success_criteria=success,
        kill_criteria=kill,
        dev_start=DEV[0],
        dev_end=DEV[1],
        val_start=VAL[0],
        val_end=VAL[1],
        test_start=TEST[0],
        test_end=TEST[1],
    )


#: Success criteria are deliberately uniform and modest: a 21-day IC of 0.02
#: with a t-statistic above 3, and a quantile spread that survives the round
#: trip the cost model actually charges. Uniformity is the point — a threshold
#: tuned per idea is a threshold tuned to the answer.
def standard_success(ic: float = 0.02, horizon: int = 21) -> dict[str, object]:
    return {
        f"ic_{horizon}d": f">= {ic}",
        "t_stat": ">= 3.0",
        "net_spread_after_costs": "> 0",
    }


def standard_kill(ic: float = 0.005, horizon: int = 21) -> dict[str, object]:
    return {
        f"ic_{horizon}d": f"< {ic}",
        "or_net_spread": "<= 0",
        "or_sign": "opposite to prediction",
    }
