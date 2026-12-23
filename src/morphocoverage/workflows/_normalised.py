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
from ._missing_features import constant_features, not_read

if TYPE_CHECKING:
    from .setup import Setup


def normalised_values(setup: Setup, objects: pd.DataFrame, fovs: pd.DataFrame) -> pd.DataFrame:
    """``objects`` with every explainable feature divided by its control mean
    (``Setup.prepared``). A feature ``not_read`` that cannot be divided is not assessed
    there: it has no value (NaN; owner, 23 December 2026)."""
    lost = not_divided(setup, objects, fovs, not_read(objects, setup))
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


def not_assessed_note(setup: Setup, objects: pd.DataFrame, fovs: pd.DataFrame) -> str:
    """The features the report does not assess (owner, 23 December 2026), said once with why:
    those with one value, never above 0, in every observation (``constant_features``), and,
    with a declared normalisation, those left out that have no normalised value. Empty without
    any."""
    constant = constant_features(objects, setup)
    text = ""
    if constant:
        named = [f"{feature} ({why})" for feature, why in constant.items()]
        where = "" if setup.normalize else " by the maps and the populations"
        text = f"Not assessed{where}: {listing(named, 4)}."
    if setup.normalize is None:
        return text
    left = [c for c in setup.left_out_features or {} if c not in constant]
    lost = not_divided(setup, objects, fovs, left)
    if lost:
        named = [f"{feature} ({why})" for feature, why in lost.items()]
        text += f" Not assessed on the values normalised to the control: {listing(named, 4)}."
    without = "it" if len(constant) + len(lost) == 1 else "them"
    return f"{text.strip()} The other features are normalised without {without}." if text else ""


__all__ = ["normalised_values", "not_assessed_note"]
