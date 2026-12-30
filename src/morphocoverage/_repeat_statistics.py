"""The statistics of a comparison across biological repeats, and the shape of a sample
(private; re-exported by ``statistics``, where every shared statistic is looked up).

- ``paired_t``: the paired t-test on one value per biological repeat;
- ``welch_t``: Welch's t-test between the repeat means of two sides held in different
  biological repeats (the declared unpaired design, MorphoBricks-Spec ADR 0017);
- ``log_scale`` and ``repeat_values``: the values that test compares, the one place the
  rule is written: the log ratios of the repeat means to the control's (a fold change) when
  every observation of the feature is positive, else their differences, chosen once per
  feature so every condition is tested on the same scale (owner, 2026-10-06, audit 8);
- ``repeat_effect`` and ``contrasts_text``: the per-repeat contrasts on that scale and the
  t-based 95% interval of their mean (plan v2, owner, 2026-10-06);
- ``bimodality_coefficient``: Sarle's coefficient, above ``BIMODAL`` (5/9) when the values
  may form two groups; ``excess_kurtosis`` tells a heavy tail apart from two groups;
- ``column_spreads`` and ``rank_correlations``: each feature's mean and SD, and Spearman's
  correlation of every two features, missing values left out;
- ``clustered_median_se``: the standard error of a median whose values come in clusters;
- ``resampled``: a statistic of each resample of whole units (``statistics.bootstrap_fields``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import cache

import numpy as np
from scipy import stats

from ._binary_scale import RELATIVE_TOLERANCE, binary_exponent, scaled_by_power_of_two
from ._checks import is_share


def paired_t(differences: np.ndarray) -> float:
    """The two-sided paired t-test of ``differences`` (one per biological repeat); NaN when a
    value is missing or they do not vary. The t statistic is invariant to a common scale, so
    finite differences are first multiplied by one power of two: their mean and SD do not
    overflow (six differences near 1e308; ChatGPT review bv, B4), and every other p is
    unchanged."""
    differences = np.asarray(differences, dtype=float)
    if not len(differences) or np.isnan(differences).any() or np.ptp(differences) == 0:
        return float("nan")
    if np.isfinite(differences).all():
        (differences,) = scaled_by_power_of_two(differences)
    return float(stats.ttest_1samp(differences, 0.0).pvalue)


def column_spreads(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean and the sample SD of each column of ``values``, its missing values left out."""
    return np.nanmean(values, axis=0), np.nanstd(values, axis=0, ddof=1)


def rank_correlations(values: np.ndarray) -> np.ndarray:
    """Spearman's rho of every two columns of ``values``, each pair on the rows that have both
    (ranked within its column); 0 for a constant column, 1 on the diagonal."""
    ranks = stats.rankdata(values, axis=0, nan_policy="omit")
    ranks = ranks - np.nanmean(ranks, axis=0)
    seen = np.isfinite(ranks).astype(float)
    ranks = np.where(seen > 0, ranks, 0.0)
    length = np.square(ranks).T @ seen
    scale = np.sqrt(length * length.T)
    product = ranks.T @ ranks
    rho = np.divide(product, scale, out=np.zeros_like(product), where=scale > 0)
    rho = np.clip((rho + rho.T) / 2, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    return rho


def _constant(means: np.ndarray) -> bool:
    """Whether one side's repeat means are all equal, up to rounding (``RELATIVE_TOLERANCE``):
    the same observations summed in another order give means a few last digits apart."""
    (means,) = scaled_by_power_of_two(means)
    return bool(np.ptp(means) <= RELATIVE_TOLERANCE * np.abs(means).mean())


def welch_t(
    means: np.ndarray, controls: np.ndarray, log: bool, level: float = 0.95
) -> dict[str, float]:
    """Welch's two-sided t-test between two sides' repeat means, one value per biological
    repeat and side, the repeats of the sides different (ADR 0017, UD3 and UD5).

    On the logs of the means when ``log`` (the feature's scale, ``log_scale``), else on the
    means. ``effect`` is the fold change ``exp(mean(log means) - mean(log controls))``, else
    the difference of the means; ``ci_low`` and ``ci_high`` its Welch ``level`` interval
    (back-transformed for a fold change); then ``t``, ``df`` (Welch-Satterthwaite) and ``p``.
    When neither side varies there is nothing to test with: the effect alone, the rest NaN;
    with one side constant, the other is tested against its value.
    Differences are computed on the means times one power of two (exact), so they do not
    overflow. Fewer than 2 values on a side, a value that is not finite, or one that is not
    positive with ``log``, raise ``ValueError``."""
    sides = [np.asarray(side, dtype=float) for side in (means, controls)]
    if min(len(side) for side in sides) < 2:
        raise ValueError("Welch's test needs at least 2 biological repeats on each side")
    if not all(np.isfinite(side).all() for side in sides):
        raise ValueError("the repeat means must be finite")
    if log and any((side <= 0).any() for side in sides):
        raise ValueError("the log scale needs positive repeat means")
    if not is_share(level):
        raise ValueError(f"level must be a number in (0, 1), not {level!r}")
    constant = all(_constant(side) for side in sides)
    exponent = 0 if log else binary_exponent(np.concatenate(sides))
    first, second = (np.log(side) if log else np.ldexp(side, exponent) for side in sides)

    def shown(value: float) -> float:
        return float(np.exp(value) if log else np.ldexp(value, -exponent))

    found = {"effect": shown(first.mean() - second.mean())}
    if constant:
        return found | dict.fromkeys(("ci_low", "ci_high", "t", "df", "p"), float("nan"))
    with warnings.catch_warnings():
        # fallback: scipy warns when one side is constant; that case is tested, as documented
        warnings.simplefilter("ignore", RuntimeWarning)
        test = stats.ttest_ind(first, second, equal_var=False)
    interval = test.confidence_interval(level)
    return found | {
        "ci_low": shown(interval.low),
        "ci_high": shown(interval.high),
        "t": float(test.statistic),
        "df": float(test.df),
        "p": float(test.pvalue),
    }


# The scales a feature can be declared on (``Setup.scales``; plan v2, owner, 2026-10-06).
SCALES = ("ratio", "difference")


def log_scale(values: np.ndarray, declared: str | None = None, feature: str = "") -> bool:
    """Whether the paired test across repeats reads a feature as log ratios. ``declared``,
    the feature's scale in the Setup (``scales``; plan v2, owner, 2026-10-06): ``"ratio"``
    (refused, ``ValueError``, when a value is not positive) or ``"difference"``. Undeclared,
    the automatic rule: every one of its observations ``values`` positive (missing values
    aside), else differences. Chosen once per feature from all its observations, the same
    for every condition (owner, 2026-10-06, audit 8: chosen per condition from its means, an
    offset of the feature changed the test's power)."""
    if declared not in (None, *SCALES):
        raise ValueError(f"a scale is one of {SCALES}, not {declared!r}")
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    positive = bool(len(values)) and bool((values > 0).all())
    if declared == "ratio" and not positive:
        lowest = f"{values.min():g}" if len(values) else "no value"
        raise ValueError(
            f"{feature or 'a feature'} is declared on the ratio scale (scales), but holds a "
            f"value that is not positive ({lowest}): a ratio to the control needs positive "
            "values; declare it 'difference'"
        )
    return positive if declared is None else declared == "ratio"


def has_negative(values: np.ndarray) -> bool:
    """Whether a feature has negative values (a deep feature, a signed speed). Its zero is a
    place on a scale, not an absence, so dividing by the mean of the control has no meaning:
    Cohen's d and the exploratory p are calculated on its raw values, as the paired test is
    (owner, 29 December 2026). From all its observations, the same for every condition; a count
    with zeros is divided."""
    return bool((np.asarray(values, dtype=float) < 0).any())


def repeat_values(
    means: np.ndarray, controls: np.ndarray, log: bool | None = None
) -> tuple[str, np.ndarray, float]:
    """The values the paired test across repeats compares, from each repeat's mean of the
    condition and of its control: ``("normalised", log ratios, fold change)`` on the log
    scale (the fold change the geometric mean of the ratios), else ``("raw", differences,
    mean difference)``. ``log`` is the feature's scale (``log_scale`` of all its
    observations); ``None``, where they are not at hand, reads it from these means: the log
    scale when every mean is positive. The one place this rule is written (owner,
    2026-10-01: the paired t-test on the repeat means, normalised to the control)."""
    means, controls = np.asarray(means, dtype=float), np.asarray(controls, dtype=float)
    if log is None:
        log = bool(len(means)) and bool((means > 0).all() and (controls > 0).all())
    if log:
        ratios = np.log(means / controls)
        return "normalised", ratios, float(np.exp(ratios.mean()))
    differences = means - controls
    return "raw", differences, float(differences.mean()) if len(differences) else float("nan")


def repeat_effect(values: str, compared: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """The per-repeat contrasts in the feature's own terms (fold changes for ``normalised``
    log ratios, else differences) and the t-based ``level`` interval of their mean effect
    (``n - 1`` degrees of freedom, back-transformed for fold changes): ``ci_low`` and
    ``ci_high``, NaN below 2 repeats or with a missing value (plan v2, owner, 2026-10-06: with
    3 repeats each verdict shows them). ``level`` must be in (0, 1), and an infinite
    contrast is refused: it has no mean to give an interval of (#528)."""
    if not is_share(level):
        raise ValueError(f"level must be a number in (0, 1), not {level!r}")
    compared = np.asarray(compared, dtype=float)
    if np.isinf(compared).any():
        raise ValueError("the per-repeat contrasts must be finite or missing, not infinite")
    shown = np.exp(compared) if values == "normalised" else compared
    low = high = float("nan")
    if len(compared) >= 2 and not np.isnan(compared).any():
        half = stats.t.ppf(0.5 + level / 2, len(compared) - 1) * stats.sem(compared)
        low, high = compared.mean() - half, compared.mean() + half
        if values == "normalised":
            low, high = float(np.exp(low)), float(np.exp(high))
    return {"contrasts": shown, "ci_low": float(low), "ci_high": float(high)}


def contrasts_text(repeats: list, contrasts: np.ndarray) -> str:
    """``R1: 0.82; R2: 0.75; R3: 0.91``, each repeat's contrast for a CSV (4 significant
    digits)."""
    return "; ".join(f"{r}: {float(v):.4g}" for r, v in zip(repeats, contrasts, strict=True))


# Sarle's bimodality coefficient above this suggests two groups of values (5/9, its value
# for a uniform distribution).
BIMODAL = 5 / 9


def bimodality_coefficient(values: np.ndarray) -> float:
    """Sarle's bimodality coefficient ``(g1**2 + 1) / (G2 + 3 (n-1)**2 / ((n-2)(n-3)))`` with
    the bias-corrected skewness and excess kurtosis (``scipy.stats``, ``bias=False``); NaN
    below 4 values or without spread. Above ``BIMODAL`` the values may form two groups (a
    strongly skewed distribution can also reach it)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 4 or np.ptp(values) == 0:
        return float("nan")
    skew = float(stats.skew(values, bias=False))
    kurtosis = float(stats.kurtosis(values, bias=False))
    return sarle(skew, kurtosis, n)


def sarle(skew: float, kurtosis: float, n: int) -> float:
    """Sarle's bimodality coefficient from the bias-corrected skewness and excess kurtosis
    of ``n`` values (the one formula, shared with the averaging CV's incremental path)."""
    return (skew**2 + 1) / (kurtosis + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def excess_kurtosis(values: np.ndarray) -> float:
    """The bias-corrected excess kurtosis (``scipy.stats``, ``bias=False``); NaN below 4
    values or without spread."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 4 or np.ptp(values) == 0:
        return float("nan")
    return float(stats.kurtosis(values, bias=False))


# Resamples behind ``clustered_median_se`` (itself known to about 2%).
_SE_RESAMPLES = 2000


def clustered_median_se(
    values: np.ndarray, clusters: np.ndarray, n_clusters: int, random_state: int
) -> float | None:
    """The standard error of the median of ``values``, whose clusters (codes from 0) are the
    independent unit.

    A bootstrap of that very median: each resample draws ``n_clusters`` clusters with
    replacement, each with all its values, times ``sqrt(n / (n - 1))`` for the ``n`` clusters,
    as a cluster-robust variance has. A cluster may hold no value (it counts among
    ``n_clusters``); a resample without a value has no median and is left out. ``None`` when
    fewer than two clusters hold a value.
    """
    if len(np.unique(clusters)) < 2:
        return None
    order = np.argsort(values, kind="stable")
    values, own = values[order], clusters[order]
    rng = np.random.default_rng(random_state)
    drawn = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=_SE_RESAMPLES)
    reached = np.cumsum(drawn[:, own], axis=1)  # each value as often as its cluster was drawn
    total = reached[:, -1]
    reached, total = reached[total > 0], total[total > 0]
    low, high = (
        values[np.sum(reached <= place[:, None], axis=1)]
        for place in ((total - 1) // 2, total // 2)
    )
    spread = np.std((low + high) / 2, ddof=1)
    return float(spread * np.sqrt(n_clusters / (n_clusters - 1)))


def resampled(
    units: list[np.ndarray], statistic: Callable, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """``statistic`` of each resample of ``units``, NaN without a value; one met again (of few
    units, most are) is not worked out again."""

    @cache
    def read(*chosen: int) -> float:
        sample = np.concatenate([units[i] for i in chosen])
        return statistic(sample) if len(sample) else np.nan

    k = len(units)
    return np.array([read(*rng.integers(0, k, size=k).tolist()) for _ in range(n_boot)], float)
