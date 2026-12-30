"""How well each set of features separates the conditions, to compare the extraction methods
(private; ``html_report``; owner, 30 December 2026).

Two questions and both together, each a score of a parameter search (``score_parameter_trial``, the
mean), on the values as measured, so a number here and one of an Optuna search mean the same:
``itself``, is each condition like itself (method ``neighbour_all``), and ``apart``, are the
conditions different from each other (method ``distance``, every two conditions, without an upper
limit). ``both`` is the one score for the two questions together (method ``both``), advised for a
search. Every set is scored on the same fields: a field where one of them has no complete
observation is left out for all of them, and counted. The combined space has its own weights
(``_feature_space``). A description: nothing is tested, and no method is called the best.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from .._repeat_groups import PairingRefused
from ..data_check import validate_input_tables
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit._trial_methods import MIN_FIELDS, both_together
from ..sampling_unit.trial_score import (
    SCORED,
    TrialScoreOptions,
    score_parameter_trial,
)
from ..schema import fov_positions
from ._feature_space import space_names, space_weights
from ._missing_features import read_together

if TYPE_CHECKING:
    from .setup import Setup


# Each question with the search's method that answers it; ``both`` is made from the two.
MEASURES = {"itself": "neighbour_all", "apart": "distance", "both": "both"}
_KEPT = ["condition", "reference", "score", "repeats"]
# The repeats two conditions must share for their distance.
_REPEATS = 2


class MethodScores(NamedTuple):
    """The ``scores`` of the methods for each of ``MEASURES`` that could be read, the highest
    first; the score of each condition, or of each two conditions (``pairs``: measure, method,
    condition, reference, score, repeats); how many fields were left out; the most neighbours read
    (``k``); the pairs of conditions without a distance (``unpaired``) and why a set of features
    has no score (``unscored``, by its name)."""

    scores: dict[str, dict[str, float]]
    pairs: pd.DataFrame
    left_out: int
    k: int
    unpaired: list[tuple[Any, Any]]
    unscored: dict[str, str]


def same_fields(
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


def held_repeats(fovs: pd.DataFrame) -> dict[Any, set[Any]]:
    """The repeats of each condition with ``MIN_FIELDS`` fields of it."""
    fields = fovs.groupby([CONDITION_COLUMN, REPEAT_COLUMN], sort=False).size()
    held = {c: set() for c in pd.unique(fovs[CONDITION_COLUMN])}
    for condition, repeat in fields.index[fields >= MIN_FIELDS]:
        held[condition].add(repeat)
    return held


def shared_pairs(fovs: pd.DataFrame, least: int) -> list[tuple[Any, Any]]:
    """Every two conditions that share ``least`` repeats with ``MIN_FIELDS`` fields of each."""
    held = held_repeats(fovs)
    return [(a, b) for a, b in combinations(held, 2) if len(held[a] & held[b]) >= least]


def method_scores(objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup) -> MethodScores | None:
    """The scores of every space of features (see the module); ``None`` with fewer than two, or
    without conditions or repeats to compare. ``scores`` is empty without two sets scored, or when
    the repeats cannot be paired across the conditions."""
    try:
        return _scored(objects, fovs, setup)
    except PairingRefused:  # fallback: no ranking, and the page says why (``with_ranking``)
        return MethodScores({}, pd.DataFrame(), 0, 0, [], {})


def _scored(objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup) -> MethodScores | None:
    """``method_scores`` of repeats that can be paired."""
    setup = read_together(setup)
    spaces = space_names(setup)
    if len(spaces) < 2 or not {CONDITION_COLUMN, REPEAT_COLUMN} <= set(fovs):
        return None
    kept, fields = same_fields(objects, fovs, setup, spaces)
    if fields[CONDITION_COLUMN].nunique() < 2:
        return None
    asked = {"itself": shared_pairs(fields, 1), "apart": shared_pairs(fields, _REPEATS)}
    options = TrialScoreOptions(aggregate="mean", random_state=setup.random_state, **setup.common)
    rows, unscored = [], {}
    for name, (columns, blocks) in spaces.items():
        weights = blocks and space_weights(kept, fields, setup, columns, blocks)
        same = {"features": columns, "weights": weights, "options": options}
        read = {}
        for measure, pairs in asked.items():
            if not pairs:
                continue
            method = MEASURES[measure]
            found = score_parameter_trial(kept, fields, method=method, pairs=pairs, **same)
            if found.status == SCORED:
                read[measure] = found.pairs
            else:
                unscored[name] = found.reason
        if len(read) == len(asked):
            read["both"] = both_together(read["itself"], read["apart"])
        rows += [t[_KEPT].assign(measure=m, method=name) for m, t in read.items()]
    columns = ["measure", "method", *_KEPT]
    pairs = pd.concat(rows, ignore_index=True)[columns] if rows else pd.DataFrame(columns=columns)
    scores = {}
    for measure in MEASURES:
        means = pairs[pairs["measure"] == measure].groupby("method", sort=False)["score"].mean()
        if len(means) > 1:
            scores[measure] = means.sort_values(ascending=False, kind="stable").to_dict()
    pairs = pairs[pairs["measure"].isin(list(scores))].reset_index(drop=True)
    every = combinations(pd.unique(fields[CONDITION_COLUMN]), 2)
    unpaired = [pair for pair in every if pair not in asked["apart"]]
    return MethodScores(scores, pairs, len(fovs) - len(fields), options.k, unpaired, unscored)


__all__ = [
    "MEASURES",
    "MethodScores",
    "held_repeats",
    "method_scores",
    "same_fields",
    "shared_pairs",
]
