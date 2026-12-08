"""The field-level test's sums (private; ``_units.permutation_p`` reads them): each
assignment's difference of field means and pooled variance, by fast sums or in two passes,
with the bounds of each arithmetic's error, and the scoring that puts them together
(``_null_counts``; ChatGPT reviews bo and bs).
"""

from __future__ import annotations

import numpy as np

from ._null_counts import Parts, direct_band, fast_band, scored, separations


def _fast_parts(items: list[np.ndarray], inside: np.ndarray) -> Parts:
    """The difference of field means and pooled variance of each assignment, all at once, by
    fast sums, with their error bounds (``_null_counts.fast_band``).

    ``items`` hold the field means of each shuffled unit (one each when fields
    are shuffled), on values centred before averaging (``_shuffled_items``); row ``a`` of
    ``inside`` marks the treated units of assignment ``a``. Sums are taken around the grand
    mean, and a side's sums are computed the same way as its mirror's, so an assignment and
    its mirror give the same |d|. A nearly perfect separation can cancel its spread here,
    which ``_direct_parts`` does not; the bound says when (``_null_counts``).
    """
    means = np.concatenate(items)
    centre = float(means.mean())
    counts = np.array([len(i) for i in items], dtype=float)
    sums = np.array([np.sum(i - centre) for i in items])
    squares = np.array([np.sum((i - centre) ** 2) for i in items])

    def side(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        weight = mask.astype(float)
        return (weight * counts).sum(1), (weight * sums).sum(1), (weight * squares).sum(1)

    n1, s1, q1 = side(inside)
    n2, s2, q2 = side(~inside)
    # fallback: an empty side: NaN, masked by the callers (_valid)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1, m2 = s1 / n1, s2 / n2
        pooled = ((q1 - s1 * m1) + (q2 - s2 * m2)) / (n1 + n2 - 2)
        absolute = float(np.abs(means - centre).sum())
        return fast_band(
            m1 - m2, pooled, (n1, n2), len(means) + len(items), absolute, float(squares.sum())
        )


def _direct_parts(items: list[np.ndarray], inside: np.ndarray) -> Parts:
    """``_fast_parts`` in two passes: each side's mean, then the squares of the deviations
    from it, so a nearly perfect separation keeps its spread (``_null_counts``); with the
    bounds of that arithmetic (``_null_counts.direct_band``)."""
    means = np.concatenate(items)
    owner = np.repeat(np.arange(len(items)), [len(i) for i in items])
    mask = inside[:, owner]
    n1, n2 = mask.sum(1), (~mask).sum(1)
    # fallback: an empty side: NaN, masked by the callers (_valid)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = np.where(mask, means, 0.0).sum(1) / n1
        m2 = np.where(mask, 0.0, means).sum(1) / n2
        deviation = np.where(mask, means - m1[:, None], means - m2[:, None])
        pooled = (deviation**2).sum(1) / (n1 + n2 - 2)
    top = float(np.abs(means).max()) if len(means) else 0.0
    return direct_band(m1 - m2, pooled, len(means), top)


def _valid(items: list[np.ndarray], inside: np.ndarray) -> np.ndarray:
    """The assignments with at least two field means on each side (a statistic at all)."""
    counts = np.array([len(i) for i in items])
    n1 = (inside * counts).sum(1)
    return (n1 >= 2) & (counts.sum() - n1 >= 2)


def _separations(items: list[np.ndarray], inside: np.ndarray, scale: float) -> np.ndarray:
    """``|separation_d|`` of the field means for each assignment by fast sums
    (``_fast_parts``); rounding-noise spreads and differences are judged as in
    ``separation_d``, against ``scale``, the mean absolute value of the field means as
    given (``_null_counts.separations``)."""
    parts = _fast_parts(items, inside)
    d = separations(parts.difference, parts.pooled, scale)
    return np.where(_valid(items, inside), d, np.nan)


def _direct_separations(items: list[np.ndarray], inside: np.ndarray, scale: float) -> np.ndarray:
    """``_separations`` in two passes (``_direct_parts``)."""
    parts = _direct_parts(items, inside)
    d = separations(parts.difference, parts.pooled, scale)
    return np.where(_valid(items, inside), d, np.nan)


def _scored(
    items: list[np.ndarray], inside: np.ndarray, scale: float, observed: float
) -> tuple[np.ndarray, bool]:
    """Each assignment's |d|, by fast sums where their bound certifies its decision against
    ``observed``, else directly, and whether one stays undecided (``_null_counts.scored``)."""
    valid = _valid(items, inside)

    def again(mask: np.ndarray) -> Parts:
        return _direct_parts(items, inside[mask])

    null, unsure = scored(_fast_parts(items, inside), again, scale, observed, valid)
    return np.where(valid, null, np.nan), unsure


__all__ = ["_direct_parts", "_direct_separations", "_fast_parts", "_scored", "_separations"]
