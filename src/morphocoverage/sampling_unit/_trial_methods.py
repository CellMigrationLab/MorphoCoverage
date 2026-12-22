"""The three scores of one parameter-search trial, per pair of conditions and biological
repeat (``trial_score``; ported from fiberfeatures' optimizer study, draft PR #363).

- ``neighbour`` (A): the observations' features robustly standardised over the compared
  conditions (``embedding.robust_scale``), then weighted; per repeat, each observation's
  ``k`` nearest neighbours among the two conditions' other observations outside its own
  field (or well, ``separation._blocks``), the share with its condition against chance
  (``separation._scores``). The field is the sampling unit: shares and chances are averaged
  per field, then over the fields, and read as ``separation.lift``.
- ``energy`` (B): each field's mean of the raw values, robustly standardised over the
  compared fields, then weighted; per repeat, the energy distance between the two
  conditions' fields (``distances.energy_distance``), at least two fields a side.
- ``whole_table`` (C): the whole-table test's mean projection of each repeat's shift on the
  other repeats' (``whole_table.whole_table_tests``); weights are not applied, as its
  scaling by the within-group residuals would cancel them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._identity import typed_labels
from .._seeds import group_rng
from ..distances import energy_distance
from ..embedding import _sample, robust_scale
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..separation import _blocks, _scores, lift
from .whole_table import _table_rows, whole_table_tests

# Fields a side the energy distance needs in a repeat (its within-side term needs a pair).
MIN_FIELDS = 2


class Trial(NamedTuple):
    """The complete observations of the compared conditions in a canonical order: raw
    ``values``, field ``fields`` (positions), ``meta`` (condition, repeat, technical repeat),
    feature ``weights`` and ``(k, max_points, random_state)``."""

    values: np.ndarray
    fields: np.ndarray
    meta: pd.DataFrame
    weights: np.ndarray
    settings: tuple[int, int, int]


def scaled(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``values`` robustly standardised, columns that do not vary left out, then weighted."""
    centre, scale = robust_scale(values)
    varies = scale > 0
    return (values[:, varies] - centre[varies]) / scale[varies] * weights[varies]


def varies(values: np.ndarray) -> bool:
    """Whether any column of ``values`` varies (two rows at least)."""
    return len(values) > 1 and bool((robust_scale(values)[1] > 0).any())


def _side(meta: pd.DataFrame, pair: tuple[Any, Any], repeat: Any) -> np.ndarray:
    """The rows of ``meta`` of either condition of ``pair`` in ``repeat``."""
    here = (meta[REPEAT_COLUMN] == repeat) & meta[CONDITION_COLUMN].isin(list(pair))
    return np.flatnonzero(here.to_numpy())


def _field_mean(values: np.ndarray, fields: np.ndarray) -> float:
    """The mean over fields of each field's mean of ``values``: fields weigh equally."""
    return float(pd.Series(values).groupby(fields).mean().mean())


def _own_elsewhere(labels: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Whether each observation has another of its label outside its block: its label holds more
    observations than its label within its block."""
    label = np.unique(labels, return_inverse=True)[1].reshape(-1)
    block = np.unique(blocks, return_inverse=True)[1].reshape(-1)
    pair = label * (block.max(initial=0) + 1) + block
    return np.bincount(label)[label] > np.bincount(pair)[pair]


def neighbour_lift(trial: Trial, z: np.ndarray, pair: tuple[Any, Any], repeat: Any) -> float:
    """Score A of ``pair`` in ``repeat`` (module); NaN when no observation has a possible
    neighbour of its own condition outside its field."""
    k, max_points, random_state = trial.settings
    members = _side(trial.meta, pair, repeat)
    labels = typed_labels(trial.meta[CONDITION_COLUMN].iloc[members])
    rng = group_rng(random_state, {"pair": "\x1f".join(map(str, pair)), "repeat": str(repeat)})
    picked = _sample(labels, max_points, rng)
    chosen, labels = members[picked], labels[picked]
    blocks = _blocks(trial.meta.iloc[chosen].reset_index(drop=True), trial.fields[chosen])
    found = _scores(z[chosen], labels, blocks, k, share_ties=False)
    if found is None:
        return np.nan
    shares, chance, _ = found
    # The observations _scores read: those with a neighbour of their own label outside their block.
    own = _own_elsewhere(labels, blocks)
    fields = trial.fields[chosen][own]
    return lift(_field_mean(shares, fields), _field_mean(chance, fields))


def neighbour_values(trial: Trial, plan: pd.DataFrame) -> list[dict[str, Any]]:
    """Score A per pair to score and shared repeat."""
    z = scaled(trial.values, trial.weights)
    return [
        {"condition": a, "reference": b, "repeat": r, "value": neighbour_lift(trial, z, (a, b), r)}
        for a, b, shared in plan[["condition", "reference", "shared"]].itertuples(index=False)
        for r in shared
    ]


def energy_values(trial: Trial, plan: pd.DataFrame) -> list[dict[str, Any]]:
    """Score B per pair to score and shared repeat; NaN with fewer than ``MIN_FIELDS``
    fields a side."""
    means = pd.DataFrame(trial.values).groupby(trial.fields, sort=True).mean()
    meta = trial.meta.groupby(trial.fields, sort=True)[[CONDITION_COLUMN, REPEAT_COLUMN]].first()
    z = scaled(means.to_numpy(float), trial.weights)
    rows = []
    for a, b, shared in plan[["condition", "reference", "shared"]].itertuples(index=False):
        for r in shared:
            in_repeat = meta[REPEAT_COLUMN].to_numpy() == r
            x = z[in_repeat & (meta[CONDITION_COLUMN] == a).to_numpy()]
            y = z[in_repeat & (meta[CONDITION_COLUMN] == b).to_numpy()]
            enough = min(len(x), len(y)) >= MIN_FIELDS
            value = energy_distance(x, y) if enough else np.nan
            rows.append({"condition": a, "reference": b, "repeat": r, "value": value})
    return rows


def whole_table_values(
    tables: tuple[pd.DataFrame, pd.DataFrame],
    features: Sequence[str],
    plan: pd.DataFrame,
    common: dict[str, Any],
) -> dict[tuple[Any, Any], tuple[float, str]]:
    """Score C per pair to score: the mean projection and the test's status (#363 ran it with
    one permutation: only the repeat-level reading is used)."""
    pairs = [(a, b) for a, b in plan[["condition", "reference"]].itertuples(index=False)]
    if not pairs:
        return {}
    found = whole_table_tests(
        tables[0],
        tables[1],
        tables={"trial": list(features)},
        pairs=pairs,
        permutations=1,
        **common,
    )
    return {
        (row.condition, row.control): (float(row.mean_projection), str(row.status))
        for row in found.tests.itertuples(index=False)
    }


def relabelled_whole_table_values(
    trial: Trial, plan: pd.DataFrame
) -> dict[tuple[Any, Any], tuple[float, str]]:
    """Score C of a trial whose conditions were shuffled (``trial_reference``), by the same
    engine as ``whole_table_values`` on the trial's own rows. The columns are centred first,
    which changes no shift, so a large offset does not round one labelling unlike its mirror."""
    values = trial.values - trial.values.mean(axis=0)
    pairs = [(a, b) for a, b in plan[["condition", "reference"]].itertuples(index=False)]
    rows = _table_rows("trial", values, trial.meta.assign(field=trial.fields), pairs, 1, 0)
    return {
        (row["condition"], row["control"]): (
            float(row.get("mean_projection", np.nan)),
            str(row["status"]),
        )
        for row in rows
    }


__all__ = [
    "MIN_FIELDS",
    "Trial",
    "energy_values",
    "neighbour_lift",
    "neighbour_values",
    "relabelled_whole_table_values",
    "scaled",
    "varies",
    "whole_table_values",
]
