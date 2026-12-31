"""How similar the conditions are to each other over all the features, in the report (private;
``results["similarity"]``; owner, 28 December 2026).

``similarity_in_report`` reads the tables as the tests do and gives ``condition_similarity`` its
observations on the control's scale; the page draws it and the text says it. Past
``MOST_CONDITIONS`` conditions, the control and those furthest from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .._table_weights import Tables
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
    table_tree,
)
from ..schema import validate_input_tables
from ._feature_space import space, space_names, weight_words
from ._missing_features import read_together
from ._pairing import Paired
from ._whole_table import rows_of_tables
from .setup import Setup

# As many conditions as the figures stay readable with.
MOST_CONDITIONS = 20
# As few features as a clustered order says something of.
MIN_CLUSTERED = 3


@dataclass(frozen=True)
class ConditionsAlike:
    """The conditions compared over all the features: what was ``found`` (None: too few of them
    or of their fields, or not ``matched``, without repeats made together), of how many
    ``conditions`` in all, the ``control`` and how much each feature table counts (``weight``);
    and the ``features`` tested one by one with their ``tree`` (None: too few). ``tables``: each
    other table and its parts, with their ``table_tree`` (None: too few). ``alone``: the
    same found in one table at a time, by the name that the maps give it, when the report reads
    several."""

    found: Similarity | None
    matched: bool
    conditions: int
    control: Any
    weight: str
    features: list[str]
    tree: Tree | None
    alone: dict[str, Similarity] = field(default_factory=dict)
    tables: list[str] = field(default_factory=list)
    table_tree: Tree | None = None


def _found(
    z: np.ndarray, observed: Observed, setup: Setup, columns: list[str], given: dict[str, Any]
) -> tuple[Similarity | None, dict[str, Similarity]]:
    """The conditions compared in every table together, then in each one alone
    (``ConditionsAlike.alone``); ``z`` holds the ``columns``."""
    place = {c: i for i, c in enumerate(columns)}

    def alike(read: list[str], blocks: Tables | None) -> Similarity | None:
        tables = blocks if blocks is not None else Tables({"": read}, named=())
        return condition_similarity(z, observed, tables=tables.placed(place), **given)

    blocks = space(setup)[1]
    each = {
        name: alike(read, held)
        for name, (read, held) in (space_names(setup) if blocks else {}).items()
        if list(read) != columns and len(read) >= MIN_FEATURES
    }
    alone = {name: found for name, found in each.items() if found is not None}
    return alike(columns, blocks), alone


def similarity_in_report(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, paired: Paired | None, discovery: Any
) -> ConditionsAlike | None:
    """The conditions compared (see the module) in the tables of the report; None without
    ``MIN_FEATURES`` features, conditions or repeats."""
    # As the tests of the report (``_pairing``): nothing is compared within unmatched repeats.
    refused = paired is not None and paired.refused is not None
    matched = not refused and setup.design != UNPAIRED_DESIGN
    setup = read_together(setup)
    columns = space(setup)[0]
    if len(columns) < MIN_FEATURES:
        return None
    data = validate_input_tables(objects, fovs=fovs, feature_cols=columns, **setup.common)
    frame = data.objects
    if CONDITION_COLUMN not in frame or REPEAT_COLUMN not in frame:
        return None
    condition, repeat = (frame[c].to_numpy(object) for c in (CONDITION_COLUMN, REPEAT_COLUMN))
    fields = frame.groupby(list(data.fov_key), dropna=False).ngroup().to_numpy()
    control = (setup.single_control or {}).get(CONDITION_COLUMN)
    with np.errstate(invalid="ignore", divide="ignore"):  # fallback: no spread: NaN, left out
        z = scaled(data.feature_matrix(), condition, repeat, control)
    every = shown = sorted_labels(pd.Series(condition), control)
    others = [c for c in every if c != control]
    if len(every) > MOST_CONDITIONS:
        most = MOST_CONDITIONS - (len(every) - len(others))
        near = set(furthest(z, condition, fields, others, most))
        shown = [c for c in every if c == control or c in near]
    place = {c: i for i, c in enumerate(columns)}
    found, alone = None, {}
    if matched:
        observed = Observed(condition, repeat, fields)
        given = {"conditions": shown, "control": control, "random_state": setup.random_state}
        found, alone = _found(z, observed, setup, columns, given)
    ranking, tree = getattr(discovery, "ranking", None), None
    ranked = [] if ranking is None or "feature" not in ranking else ranking["feature"]
    features = [str(f) for f in ranked if f in place]
    if len(features) >= MIN_CLUSTERED:
        tree = feature_tree(z[:, [place[f] for f in features]], setup.random_state)
    rows = {
        name: [place[c] for c in held if c in place] for name, held in rows_of_tables(setup).items()
    }
    joined = None
    if len(rows) >= MIN_CLUSTERED:
        joined = table_tree(z, list(rows.values()), setup.random_state)
    weight = weight_words(setup)
    return ConditionsAlike(
        found, matched, len(every), control, weight, features, tree, alone, list(rows), joined
    )


__all__ = ["ConditionsAlike", "similarity_in_report"]
