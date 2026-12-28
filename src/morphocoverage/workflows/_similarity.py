"""How similar the conditions are to each other over all the features, in the report (private;
``results["similarity"]``; owner, 28 December 2026).

``similarity_in_report`` reads the tables as the tests do and gives ``condition_similarity`` its
observations on the control's scale; the page draws it and the text says it. Past
``MOST_CONDITIONS`` conditions, the control and those furthest from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._unpaired_declared import UNPAIRED_DESIGN
from ..embedding import MIN_FEATURES
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, sorted_labels
from ..sampling_unit._condition_similarity import (
    Observed,
    Similarity,
    Tree,
    condition_similarity,
    feature_tree,
    furthest,
    scaled,
)
from ..schema import validate_input_tables
from ._feature_space import space
from ._missing_features import read_together
from ._pairing import Paired
from .setup import Setup

# As many conditions as the figures stay readable with.
MOST_CONDITIONS = 20
# As few features as a clustered order says something of.
MIN_CLUSTERED = 3


@dataclass(frozen=True)
class ConditionsAlike:
    """The conditions compared over all the features: what was ``found`` (None: too few of them
    or of their fields, or not ``matched``, without repeats made together), of how many
    ``conditions`` in all, the ``control`` and the number of feature ``tables``; and the
    ``features`` tested one by one with their ``tree`` (None: too few)."""

    found: Similarity | None
    matched: bool
    conditions: int
    control: Any
    tables: int
    features: list[str]
    tree: Tree | None


def similarity_in_report(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, paired: Paired | None, discovery: Any
) -> ConditionsAlike | None:
    """The conditions compared (see the module) in the tables of the report; None without
    ``MIN_FEATURES`` features, conditions or repeats."""
    # As the tests of the report (``_pairing``): nothing is compared within unmatched repeats.
    refused = paired is not None and paired.refused is not None
    matched = not refused and setup.design != UNPAIRED_DESIGN
    setup = read_together(setup)
    columns, blocks = space(setup)
    if len(columns) < MIN_FEATURES:
        return None
    data = validate_input_tables(objects, fovs=fovs, feature_cols=columns, **setup.common)
    frame = data.objects
    if CONDITION_COLUMN not in frame or REPEAT_COLUMN not in frame:
        return None
    condition, repeat = (frame[c].to_numpy(object) for c in (CONDITION_COLUMN, REPEAT_COLUMN))
    field = frame.groupby(list(data.fov_key), dropna=False).ngroup().to_numpy()
    control = (setup.single_control or {}).get(CONDITION_COLUMN)
    with np.errstate(invalid="ignore", divide="ignore"):  # fallback: no spread: NaN, left out
        z = scaled(data.feature_matrix(), condition, repeat, control)
    every = shown = sorted_labels(pd.Series(condition), control)
    others = [c for c in every if c != control]
    if len(every) > MOST_CONDITIONS:
        most = MOST_CONDITIONS - (len(every) - len(others))
        near = set(furthest(z, condition, field, others, most))
        shown = [c for c in every if c == control or c in near]
    place = {c: i for i, c in enumerate(columns)}
    tables = [[place[c] for c in block] for block in (blocks or {"": columns}).values()]
    found = None
    if matched:
        found = condition_similarity(
            z, Observed(condition, repeat, field), conditions=shown, control=control, tables=tables,
            random_state=setup.random_state,
        )  # fmt: skip
    ranking, tree = getattr(discovery, "ranking", None), None
    ranked = [] if ranking is None or "feature" not in ranking else ranking["feature"]
    features = [str(f) for f in ranked if f in place]
    if len(features) >= MIN_CLUSTERED:
        tree = feature_tree(z[:, [place[f] for f in features]], setup.random_state)
    return ConditionsAlike(found, matched, len(every), control, len(tables), features, tree)


__all__ = ["ConditionsAlike", "similarity_in_report"]
