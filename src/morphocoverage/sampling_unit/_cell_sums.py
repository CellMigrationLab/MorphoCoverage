"""The cell-level randomization test's sums (private): every labelling's |d| from the pooled
observations, centred once (``contrast_cells.cell_randomization``)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._null_counts import magnitude, separations


@dataclass(frozen=True)
class CentredSums:
    """The pooled observations of a cell-level test shifted to their centre (d unchanged), so
    the sums of squares below do not cancel, with their squares and totals; zero spread is
    judged on the values as given (``scale``), as ``cohen_d`` and the field-level test judge
    it (``_null_counts``)."""

    centred: np.ndarray
    squared: np.ndarray
    n: int
    size: int
    scale: float

    @classmethod
    def of(cls, treated: np.ndarray, control: np.ndarray) -> CentredSums:
        """The sums of ``treated`` then ``control``, pooled and centred once."""
        pooled = np.concatenate([treated, control])
        centred = pooled - pooled.mean()
        return cls(centred, centred**2, len(treated), len(pooled), magnitude(pooled))

    def separations(self, side: np.ndarray, small: bool) -> np.ndarray:
        """The |d| of each labelling whose summed side (treated when ``small``, else
        control) holds the positions of a row of ``side``."""
        n, size = self.n, self.size
        total, total_squared = self.centred.sum(), self.squared.sum()
        first = self.centred[side].sum(axis=1)
        first_squared = self.squared[side].sum(axis=1)
        if not small:
            first, first_squared = total - first, total_squared - first_squared
        second, second_squared = total - first, total_squared - first_squared
        pooled_var = (first_squared - first**2 / n + second_squared - second**2 / (size - n)) / (
            size - 2
        )
        return separations(first / n - second / (size - n), pooled_var, self.scale)


__all__ = ["CentredSums"]
