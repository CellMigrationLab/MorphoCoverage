"""The values normalised to the control mean (private; ``Setup.prepared``, owner, 23 December 2026).

A feature left out for its missing values (``_missing_features``) may have no control mean to
divide by. It never stops the report: the others are normalised, and it is "not assessed"
there, with why.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .._wording import listing
from ..normalize import normalize_to_control, normalize_to_own
from ._contrasts import not_divided

if TYPE_CHECKING:
    from .setup import Setup


def normalised_values(setup: Setup, objects: pd.DataFrame, fovs: pd.DataFrame) -> pd.DataFrame:
    """``objects`` with every explainable feature divided by its control mean
    (``Setup.prepared``). A feature left out for its missing values that cannot be divided is
    not assessed there: it has no value (NaN; owner, 23 December 2026)."""
    lost = not_divided(setup, objects, fovs, setup.left_out_features or ())
    columns = [c for c in setup.columns if c not in lost]
    shared = {"feature_cols": columns, "repeat_col": setup.pairing_col(fovs), **setup.common}
    if not columns:
        values = objects.copy()
    elif (own := setup.own_references) is not None:
        values = normalize_to_own(objects, fovs, own=own, **shared)
    else:
        assert setup.control is not None
        values = normalize_to_control(objects, fovs, control=setup.control, **shared)
    values[list(lost)] = np.nan
    return values


def not_divided_note(setup: Setup, objects: pd.DataFrame, fovs: pd.DataFrame) -> str:
    """The features left out that have no normalised value, said once with why; empty without
    any, or without a declared normalisation."""
    if setup.normalize is None or not setup.left_out_features:
        return ""
    lost = not_divided(setup, objects, fovs, setup.left_out_features)
    if not lost:
        return ""
    named = [f"{feature} ({why})" for feature, why in lost.items()]
    return (
        f"Not assessed on the values normalised to the control: {listing(named, 4)}. The other "
        "features are normalised without it."
    )


__all__ = ["normalised_values", "not_divided", "not_divided_note"]
