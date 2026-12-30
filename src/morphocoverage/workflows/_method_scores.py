"""How well each set of features separates the conditions, to compare the extraction methods
(private; ``html_report``; owner, 30 December 2026).

Two questions, each a score of a parameter search (``score_parameter_trial``, the mean), on the
values as measured, so a number here and one of an Optuna search mean the same: ``itself``, is each
condition like itself (method ``neighbour_all``), and ``apart``, are the conditions different from
each other (method ``distance``, every two conditions, without an upper limit). ``overall`` is the
one score advised for a search: the distances on a log scale (``mean_log``). Every set is scored on
the same fields: a field where one of them has no complete observation is left out for all of them,
and counted. The combined space has its own weights (``_feature_space``). A description: nothing is
tested, and no method is called the best.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from ..data_check import validate_input_tables
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit.trial_score import (
    SCORED,
    TrialScoreOptions,
    mean_log,
    score_parameter_trial,
)
from ..schema import fov_positions
from ._feature_space import space_names, space_weights
from ._missing_features import read_together

if TYPE_CHECKING:
    from .setup import Setup


# Each question with the search's method that answers it; ``OVERALL`` is one score for both.
MEASURES = {"itself": "neighbour_all", "apart": "distance"}
OVERALL = "overall"
_KEPT = ["condition", "reference", "score", "repeats"]
# The repeats two conditions must share for their distance.
_REPEATS = 2


class MethodScores(NamedTuple):
    """The ``scores`` of the methods for each question that could be read (``MEASURES``, then
    ``OVERALL``), the highest first; the score of each condition, or of each two conditions
    (``pairs``: measure, method, condition, reference, score, repeats); how many fields were left
    out; the neighbours read (``k``)."""

    scores: dict[str, dict[str, float]]
    pairs: pd.DataFrame
    left_out: int
    k: int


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


def _shared_pairs(fovs: pd.DataFrame, least: int) -> list[tuple[Any, Any]]:
    """Every two conditions that share ``least`` repeats."""
    repeats = fovs.groupby(CONDITION_COLUMN, sort=False)[REPEAT_COLUMN].agg(set)
    return [
        (a, b) for a, b in combinations(repeats.index, 2) if len(repeats[a] & repeats[b]) >= least
    ]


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
    asked = {m: _shared_pairs(fields, _REPEATS if m == "apart" else 1) for m in MEASURES}
    options = TrialScoreOptions(aggregate="mean", random_state=setup.random_state, **setup.common)
    scores: dict[str, dict[str, float]] = {measure: {} for measure in (*MEASURES, OVERALL)}
    rows = []
    for name, (columns, blocks) in spaces.items():
        weights = blocks and space_weights(kept, fields, setup, columns, blocks)
        same = {"features": columns, "weights": weights, "options": options}
        for measure, method in MEASURES.items():
            if not asked[measure]:
                continue
            found = score_parameter_trial(kept, fields, method=method, pairs=asked[measure], **same)
            if found.status == SCORED:
                scores[measure][name] = found.score
                rows.append(found.pairs[_KEPT].assign(measure=measure, method=name))
                if measure == "apart":
                    paired = found.pairs["score"].dropna().to_numpy(float)
                    scores[OVERALL][name] = mean_log(paired)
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


__all__ = ["MEASURES", "OVERALL", "MethodScores", "method_scores"]
