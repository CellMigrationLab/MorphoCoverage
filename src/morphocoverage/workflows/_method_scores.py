"""How well each set of features separates the conditions, to compare the extraction methods
(private; ``html_report``; owner, 30 December 2026).

Two scores of a parameter search (``score_parameter_trial``, the mean over the conditions), on the
values as measured, so a number here and one of an Optuna search mean the same: ``distance``, how
far apart the conditions are, without an upper limit, and ``neighbour``, the share of neighbours,
which stops at 1. Every set is scored on the same fields: a field where one of them has no complete
observation is left out for all of them, and counted. The combined space has its own weights
(``_feature_space``). A description: nothing is tested, and no method is called the best.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from .._control import comparison_label
from ..data_check import validate_input_tables
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit.trial_score import (
    SCORED,
    Compared,
    Scoring,
    TrialScoreOptions,
    compared_trial,
    scored_trial,
)
from ..schema import fov_positions
from ._feature_space import space_names, space_weights
from ._missing_features import read_together
from ._whole_table import table_pairs

if TYPE_CHECKING:
    from .setup import Setup


MEASURES = ("distance", "neighbour")
_KEPT = ["condition", "reference", "score", "repeats"]


class MethodScores(NamedTuple):
    """The ``scores`` of the methods for each measure that could be read (``MEASURES``), the highest
    first; the score of each comparison (``pairs``: measure, method, condition, reference, score,
    repeats); how many fields were left out; the neighbours read (``k``)."""

    scores: dict[str, dict[str, float]]
    pairs: pd.DataFrame
    left_out: int
    k: int

    @property
    def names(self) -> list[str]:
        """Each comparison by its name: the condition, with its control when they differ."""
        several = self.pairs["reference"].nunique() > 1
        pairs = self.pairs[["condition", "reference"]].itertuples(index=False)
        return [comparison_label(a, b) if several else str(a) for a, b in pairs]


def _same_fields(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, spaces: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The tables without the fields where a space has no complete observation."""
    columns = list(dict.fromkeys(c for held, _ in spaces.values() for c in held))
    data = validate_input_tables(objects, fovs=fovs, feature_cols=columns, **setup.common)
    positions = fov_positions(data, data.fovs)
    keep = np.ones(len(fovs), dtype=bool)
    for held, _ in spaces.values():
        complete = data.objects[held].notna().all(axis=1).to_numpy()
        keep &= np.isin(np.arange(len(fovs)), positions[complete])
    return objects[keep[positions]], fovs[keep]


def _shared_pairs(setup: Setup, fovs: pd.DataFrame) -> list[tuple[Any, Any]] | None:
    """Each condition and its control that share a repeat; ``None`` (every two conditions) without
    any."""
    repeats = fovs.groupby(CONDITION_COLUMN)[REPEAT_COLUMN].agg(set)
    pairs = [
        (a, b)
        for a, b in table_pairs(setup, fovs)
        if a in repeats and b in repeats and repeats[a] & repeats[b]
    ]
    return pairs or None


def method_scores(objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup) -> MethodScores | None:
    """The scores of every space of features (see the module); ``None`` with fewer than two scored,
    or without conditions or repeats to compare."""
    setup = read_together(setup)
    spaces = space_names(setup)
    if len(spaces) < 2 or not {CONDITION_COLUMN, REPEAT_COLUMN} <= set(fovs):
        return None
    kept, fields = _same_fields(objects, fovs, setup, spaces)
    if fields[CONDITION_COLUMN].nunique() < 2:
        return None
    pairs = _shared_pairs(setup, fields)
    options = TrialScoreOptions(aggregate="mean", random_state=setup.random_state, **setup.common)
    scores: dict[str, dict[str, float]] = {measure: {} for measure in MEASURES}
    rows = []
    for name, (columns, blocks) in spaces.items():
        weights = blocks and space_weights(kept, fields, setup, columns, blocks)
        scoring = Scoring(columns, pairs=pairs, weights=weights, options=options)
        compared = compared_trial(kept, fields, scoring)
        for measure in MEASURES if isinstance(compared, Compared) else ():
            asked = compared.scoring._replace(method=measure)
            found = scored_trial(compared._replace(scoring=asked))
            if found.status == SCORED:
                scores[measure][name] = found.score
                held = found.pairs.loc[found.pairs["status"] == SCORED, _KEPT]
                rows.append(held.assign(measure=measure, method=name))
    ranked = {
        measure: dict(sorted(found.items(), key=lambda item: -item[1]))
        for measure, found in scores.items()
        if len(found) > 1
    }
    if not ranked:
        return None
    read = pd.concat(rows, ignore_index=True)[["measure", "method", *_KEPT]]
    read = read[read["measure"].isin(list(ranked))].reset_index(drop=True)
    return MethodScores(ranked, read, len(fovs) - len(fields), options.k)


__all__ = ["MEASURES", "MethodScores", "method_scores"]
