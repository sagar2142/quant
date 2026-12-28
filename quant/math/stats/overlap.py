"""The t-statistic of a mean whose observations share data -- MASTER_PLAN §5.4.

A 21-day forward return measured every day shares twenty of its days with the
next one. Treated as independent, a year of them claims 250 observations and
holds about twelve, and the t-statistic comes out four or five times too large.
A bar of three is then no bar at all.

Newey and West's estimate of the variance of the mean is used, which adds back
the covariance between nearby observations with weights that decline to zero.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["overlapping_t_stat"]


def overlapping_t_stat(values: npt.NDArray[np.float64], horizon: int) -> float:
    """t-statistic of the mean of `values`, each spanning `horizon` steps.

    Args:
        values: One finite observation per step, in order.
        horizon: Steps each observation covers. One means no overlap, and gives
            the ordinary statistic.

    The window runs to twice the overlap. The weights halve the contribution of
    a covariance half way along, so a window that ended with the overlap would
    miss a third of the variance it is there to find.
    """
    n = values.size
    if n <= 1:
        return 0.0
    centred = values - np.mean(values)
    variance = float(np.dot(centred, centred)) / (n - 1)
    # No spread, no evidence either way: a constant cannot be told from a bug.
    if variance <= np.finfo(np.float64).eps * float(np.mean(values)) ** 2:
        return 0.0
    lags = min(2 * (max(1, horizon) - 1), n - 1)
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1)
        variance += 2.0 * weight * float(np.dot(centred[lag:], centred[:-lag])) / (n - 1)
    # Bartlett weights keep this positive in theory; rounding is not theory.
    return float(np.mean(values) / np.sqrt(variance / n)) if variance > 0 else 0.0
