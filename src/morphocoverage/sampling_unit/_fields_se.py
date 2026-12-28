"""How far a difference moves when other fields of the same wells are taken (private;
``contrast_sampling``, whose draws of the fields it reads; owner, 27 December 2026).

The standard error is in the pooled SD of the observations, as Cohen's d. Drawing the ``n``
fields of a well again, with replacement, shows ``(n - 1) / n`` of their variance, so each side's
variance is multiplied by its fields over its fields less its wells (``n / (n - 1)`` with ``n``
fields in each). The bootstrap's own widening (``_cell_chance.few_fields_widening``) is not
applied on top: it holds the same correction, for the fields of a side drawn from one pool, and
the quantile of t, which an interval needs and a size of movement does not.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._binary_scale import exponent_of, mean_and_var, pooled_sd
from ._cell_chance import equal_sides


def fields_se(draws: Any, treated: Any, control: Any) -> float:
    """The standard error of the difference from the fields alone, in pooled SD, from the draws of
    the two sides (``contrast_sampling._Draws``, ``_Side``): those of the fields within the wells
    as acquired, which with one well a side are all the draws. NaN when a side has one field in
    every well, which shows nothing of it, or without spread."""
    means = draws.fields if len(draws.fields) else draws.values
    variance, held = 0.0, []
    for side, column in ((treated, 1), (control, 2)):
        fields, wells = sum(len(unit) for unit in side.units), len(side.units)
        if fields == wells or len(means) < 2:
            return np.nan
        variance += float(mean_and_var(means[:, column])[1]) * fields / (fields - wells)
        held.append((side, tuple((i, None) for i in range(wells))))
    scale = exponent_of(max(side.read(whole)[2] for side, whole in held))
    first, second = ((side.read(w)[0], *side.scaled(w, scale)) for side, w in held)
    sd = float(np.ldexp(pooled_sd(first, second), -scale))
    return float(np.sqrt(variance)) / sd if sd > 0 else np.nan


def one_in_each(units: list[list[np.ndarray]]) -> bool:
    """Whether a side is one unit (no wells) whose fields hold at most one observation each:
    nothing groups its observations."""
    units = [u for u in units if u]
    return len(units) == 1 and all(len(field) <= 1 for field in units[0])


def fields_per_well(treated: Any, control: Any) -> float:
    """The fields in each well (in all where no well is named), the mean of each side's wells;
    sides of unequal numbers as the equal ones that compare as precisely."""
    return equal_sides(*(np.mean([len(unit) for unit in s.units]) for s in (treated, control)))


__all__ = ["fields_per_well", "fields_se", "one_in_each"]
