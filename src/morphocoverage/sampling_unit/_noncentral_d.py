"""The exact interval of Cohen's d of independent values (private; ``contrast_sampling``, which
gives it for tables with one observation per field and no wells)."""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def noncentral_d_interval(d: float, n1: int, n2: int, level: float = 0.95) -> tuple[float, float]:
    """The exact ``level`` interval of Cohen's d of two independent normal samples of ``n1``
    and ``n2`` values (Hedges and Olkin 1985; Steiger and Fouladi 1997): ``t = d sqrt(n1 n2 /
    (n1 + n2))`` follows the noncentral t with ``n1 + n2 - 2`` degrees of freedom, and the
    interval inverts it for its noncentrality, scaled back to d. NaN without a d or below
    two values a side."""
    if not np.isfinite(d) or n1 < 2 or n2 < 2:
        return np.nan, np.nan
    scale = np.sqrt(n1 * n2 / (n1 + n2))
    t, df, tail = d * scale, n1 + n2 - 2, (1 - level) / 2

    def gap(ncp: float, target: float) -> float:
        # The cdf as the upper tail of the mirrored t: scipy's noncentral t cdf returns NaN
        # far in its tail (scipy 1.17), its sf stays exact there (as in repeat_plan).
        value = float(stats.nct.sf(-t, df, -ncp))
        return (value if np.isfinite(value) else float(stats.nct.cdf(t, df, ncp))) - target

    def bound(target: float) -> float:
        # The cdf at t falls as the noncentrality grows: widen a bracket around t to the root.
        width = 2.0
        while gap(t - width, target) * gap(t + width, target) > 0 and width < 1e3:
            width *= 2
        return float(optimize.brentq(gap, t - width, t + width, args=(target,)))

    return float(bound(1 - tail) / scale), float(bound(tail) / scale)


__all__ = ["noncentral_d_interval"]
