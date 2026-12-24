"""Intervals for the share of cells that carry a label, from the labelled cells and all cells of
each field, P6 (question ``share``), and for the share of fields that hold one (``occupancy``).

- ``wilson_cells``: Wilson's interval as if every cell were independent (the usual shortcut);
- ``ratio_t``: the share with the SE of a ratio over fields (``statistics.object_weighted_mean_se``)
  and a t quantile, cut at 0 and 1;
- ``logit_t``: the same SE on the logit scale;
- ``field_bootstrap``: whole fields resampled (percentile), labelled cells and cells together;
- ``effective_size``: Clopper-Pearson on the number of independent cells the fields are worth
  (Korn and Graubard 1998: cells divided by the design effect, corrected for few fields);
- ``beta_binomial``: maximum likelihood with a share that varies between fields (Williams
  1975), a t quantile on the logit scale.

Without a labelled cell no spread can be measured: every interval that counts fields is then 0 to
``1 - (alpha / 2)^(1 / fields)``, the bound on the share of *fields* that hold one, which the
share of cells does not exceed when the fields hold about as many cells each. Each returns
``(estimate, low, high)``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import betaln, expit, logit

from morphocoverage.statistics import object_weighted_mean_se

Interval = tuple[float, float, float]


def wilson(positive: float, n: float, alpha: float = 0.05) -> Interval:
    """Wilson's interval of ``positive`` in ``n`` independent trials."""
    z = stats.norm.ppf(1 - alpha / 2)
    p = positive / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def clopper_pearson(positive: float, n: float, alpha: float = 0.05) -> Interval:
    """The exact binomial interval; ``n`` need not be whole."""
    low = stats.beta.ppf(alpha / 2, positive, n - positive + 1) if positive > 0 else 0.0
    high = stats.beta.ppf(1 - alpha / 2, positive + 1, n - positive) if positive < n else 1.0
    return positive / n, float(low), float(high)


def wilson_cells(positive: np.ndarray, cells: np.ndarray, alpha: float = 0.05) -> Interval:
    """Every cell as independent."""
    return wilson(positive.sum(), cells.sum(), alpha)


def _none_seen(cells: np.ndarray, alpha: float) -> Interval:
    """The interval when no cell carries the label (see the module)."""
    return 0.0, 0.0, 1 - (alpha / 2) ** (1 / (cells > 0).sum())


def ratio_t(positive: np.ndarray, cells: np.ndarray, alpha: float = 0.05) -> Interval:
    """The SE of a ratio over fields."""
    if positive.sum() == 0:
        return _none_seen(cells, alpha)
    share, se, k = object_weighted_mean_se(positive, cells)
    half = stats.t.ppf(1 - alpha / 2, k - 1) * se
    return share, max(0.0, share - half), min(1.0, share + half)


def logit_t(positive: np.ndarray, cells: np.ndarray, alpha: float = 0.05) -> Interval:
    """The SE of a ratio over fields, on the logit scale."""
    if positive.sum() == 0:
        return _none_seen(cells, alpha)
    share, se, k = object_weighted_mean_se(positive, cells)
    if share >= 1:
        return share, 0.0, 1.0
    half = stats.t.ppf(1 - alpha / 2, k - 1) * se / (share * (1 - share))
    return share, float(expit(logit(share) - half)), float(expit(logit(share) + half))


def field_bootstrap(
    positive: np.ndarray,
    cells: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
    alpha: float = 0.05,
) -> Interval:
    """Whole fields resampled, the labelled cells and all cells of a field together."""
    if positive.sum() == 0:
        return _none_seen(cells, alpha)
    k = len(cells)
    drawn = rng.multinomial(k, np.full(k, 1 / k), size=n_boot).astype(float)
    total = drawn @ cells
    shares = (drawn @ positive)[total > 0] / total[total > 0]
    low, high = np.quantile(shares, [alpha / 2, 1 - alpha / 2])
    return float(positive.sum() / cells.sum()), float(low), float(high)


def effective_size(positive: np.ndarray, cells: np.ndarray, alpha: float = 0.05) -> Interval:
    """Clopper-Pearson on the independent cells the fields are worth."""
    if positive.sum() == 0:
        return _none_seen(cells, alpha)
    share, se, k = object_weighted_mean_se(positive, cells)
    n = cells.sum()
    if share >= 1 or se == 0:
        return clopper_pearson(share * k, k, alpha)
    worth = share * (1 - share) / se**2
    t = stats.t.ppf(1 - alpha / 2, [n - 1, k - 1])
    worth = min(n, worth * (t[0] / t[1]) ** 2)
    return clopper_pearson(share * worth, worth, alpha)


def beta_binomial(positive: np.ndarray, cells: np.ndarray, alpha: float = 0.05) -> Interval:
    """A share that varies between fields, by maximum likelihood."""
    if positive.sum() == 0:
        return _none_seen(cells, alpha)
    kept = cells > 0
    y, n = positive[kept], cells[kept]

    def cost(at: np.ndarray) -> float:
        share, spread = expit(at)
        size = (1 - spread) / spread
        a, b = share * size, (1 - share) * size
        return -float((betaln(y + a, n - y + b) - betaln(a, b)).sum())

    start = np.array([logit(min(0.99, y.sum() / n.sum())), logit(0.05)])
    limits = [(-15, 15), (-12, 6)]
    found = minimize(cost, start, method="L-BFGS-B", bounds=limits)
    step = 1e-3 * np.eye(2)
    curve = np.array([[cost(found.x + a + b) - cost(found.x + a - b) - cost(found.x - a + b)
                       + cost(found.x - a - b) for b in step] for a in step]) / 4e-6  # fmt: skip
    if curve[1, 1] <= 1e-8 or np.linalg.det(curve) <= 0:  # no spread between fields measurable
        variance = 1 / curve[0, 0] if curve[0, 0] > 0 else math.nan
    else:
        variance = np.linalg.inv(curve)[0, 0]
    half = stats.t.ppf(1 - alpha / 2, len(n) - 1) * math.sqrt(variance)
    at = found.x[0]
    return float(expit(at)), float(expit(at - half)), float(expit(at + half))


def corrected(interval: Interval, sensitivity: float, specificity: float) -> Interval:
    """``interval`` of the recorded label's share as that of the true one, its error rates known
    (Rogan and Gladen 1978)."""
    gain = sensitivity + specificity - 1
    if gain <= 0:
        return math.nan, 0.0, 1.0
    found = [min(1.0, max(0.0, (v + specificity - 1) / gain)) for v in interval]
    return found[0], found[1], found[2]
