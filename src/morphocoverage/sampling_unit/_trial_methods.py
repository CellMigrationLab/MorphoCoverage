"""The six scores of one parameter-search trial, per pair of conditions and biological
repeat (``trial_score``; ported from fiberfeatures' optimizer study, draft PR #363).

- ``neighbour`` (A): the observations' features robustly standardised over the compared
  conditions (``embedding.robust_scale``), then weighted; per repeat, each observation's
  ``k`` nearest neighbours among the two conditions' other observations outside its own
  field (or well, ``separation._blocks``), the share with its condition against chance
  (``separation._scores``). The field is the sampling unit: shares and chances are averaged
  per field, then over the fields, and read as ``separation.lift``.
- ``neighbour_all`` (E): the same for each condition alone, its neighbours searched among every
  compared condition of the repeat: is a condition like itself more than like any other?
- ``energy`` (B): each field's mean of the raw values, robustly standardised over the
  compared fields, then weighted; per repeat, the energy distance between the two
  conditions' fields (``distances.energy_distance``), at least two fields a side.
- ``whole_table`` (C): the whole-table test's mean projection of each repeat's shift on the
  other repeats' (``whole_table.whole_table_tests``); weights are not applied, as its
  scaling by the within-group residuals would cancel them.
- ``distance`` (D): the fields' means as in B; per repeat, Cohen's d between the two conditions'
  fields along the direction of the shift in the other repeats. It has no upper limit, is 0 when
  the repeats show no shift in common. Copies of a column do not change it; new columns that
  differ raise it and columns of noise lower it.
- ``both`` (F): log2(1 + s x d) of a pair's scores, ``s`` the mean of its two conditions' E (0 when
  below chance) and ``d`` its D, each the median of its repeats; as much below 0 when ``d`` is
  below 0 (the repeats do not shift the same way). It depends on the conditions compared, as E does.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._identity import typed_labels
from .._seeds import group_rng
from ..distances import energy_distance
from ..embedding import _sample, robust_scale
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..separation import _blocks, _scores, lift
from ..statistics import cohen_d
from .whole_table import _table_rows, whole_table_tests

# Fields a side the energy distance and the distance need in a repeat (a spread needs a pair).
MIN_FIELDS = 2
# The reference of a condition compared with all the others together (a condition has a name).
ALL = ""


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


def _side(meta: pd.DataFrame, conditions: Sequence[Any], repeat: Any) -> np.ndarray:
    """The rows of ``meta`` of ``conditions`` in ``repeat``."""
    here = (meta[REPEAT_COLUMN] == repeat) & meta[CONDITION_COLUMN].isin(list(conditions))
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


def _own_shares(
    trial: Trial, z: np.ndarray, conditions: Sequence[Any], repeat: Any, seed: dict[str, str]
) -> pd.DataFrame | None:
    """The observations of ``conditions`` in ``repeat`` with a possible neighbour of their own
    condition outside their block: each one's ``condition``, ``field``, ``share`` and ``chance``."""
    k, max_points, random_state = trial.settings
    members = _side(trial.meta, conditions, repeat)
    labels = typed_labels(trial.meta[CONDITION_COLUMN].iloc[members])
    picked = _sample(labels, max_points, group_rng(random_state, {**seed, "repeat": str(repeat)}))
    chosen, labels = members[picked], labels[picked]
    blocks = _blocks(trial.meta.iloc[chosen].reset_index(drop=True), trial.fields[chosen])
    found = _scores(z[chosen], labels, blocks, k, share_ties=False)
    if found is None:
        return None
    own = chosen[_own_elsewhere(labels, blocks)]
    condition = trial.meta[CONDITION_COLUMN].to_numpy()[own]
    columns = {"condition": condition, "field": trial.fields[own]}
    return pd.DataFrame({**columns, "share": found[0], "chance": found[1]})


def _field_lift(read: pd.DataFrame) -> float:
    """The lift of the observations ``read``, every field weighing the same."""
    fields = read["field"].to_numpy()
    share, chance = (_field_mean(read[c].to_numpy(), fields) for c in ("share", "chance"))
    return lift(share, chance)


def neighbour_lift(trial: Trial, z: np.ndarray, pair: tuple[Any, Any], repeat: Any) -> float:
    """Score A of ``pair`` in ``repeat`` (module); NaN when no observation has a possible
    neighbour of its own condition outside its field."""
    read = _own_shares(trial, z, pair, repeat, {"pair": "\x1f".join(map(str, pair))})
    return np.nan if read is None else _field_lift(read)


def own_lifts(trial: Trial, z: np.ndarray, conditions: Sequence[Any], repeat: Any) -> dict:
    """Score E of each of ``conditions`` in ``repeat`` (module): those that have one."""
    read = _own_shares(trial, z, conditions, repeat, {})
    if read is None:
        return {}
    return {c: _field_lift(mine) for c, mine in read.groupby("condition", sort=False)}


def alone(plan: pd.DataFrame) -> pd.DataFrame:
    """The plan of ``neighbour_all``: each compared condition, with the repeats it shares."""
    held: dict[Any, dict[Any, None]] = {}
    for a, b, shared in plan.itertuples(index=False):
        for condition in (a, b):
            held.setdefault(condition, {}).update(dict.fromkeys(shared))
    rows = [{"condition": c, "reference": ALL, "shared": tuple(r)} for c, r in held.items()]
    return pd.DataFrame(rows, columns=["condition", "reference", "shared"])


def own_neighbour_values(trial: Trial, plan: pd.DataFrame) -> list[dict[str, Any]]:
    """Score E per condition to score and repeat it shares with another."""
    z = scaled(trial.values, trial.weights)
    shared = dict(zip(plan["condition"], plan["shared"], strict=True))
    repeats = dict.fromkeys(r for held in shared.values() for r in held)
    lifts = {r: own_lifts(trial, z, [c for c in shared if r in shared[c]], r) for r in repeats}
    return [
        {"condition": c, "reference": ALL, "repeat": r, "value": lifts[r].get(c, np.nan)}
        for c, held in shared.items()
        for r in held
    ]


def neighbour_values(trial: Trial, plan: pd.DataFrame) -> list[dict[str, Any]]:
    """Score A per pair to score and shared repeat."""
    z = scaled(trial.values, trial.weights)
    return [
        {"condition": a, "reference": b, "repeat": r, "value": neighbour_lift(trial, z, (a, b), r)}
        for a, b, shared in plan[["condition", "reference", "shared"]].itertuples(index=False)
        for r in shared
    ]


Sides = dict[Any, tuple[np.ndarray, np.ndarray]]


def _field_sides(trial: Trial, plan: pd.DataFrame) -> Iterator[tuple[Any, Any, Sides]]:
    """Each pair to score with, per shared repeat, the standardised means of the fields of its two
    conditions."""
    means = pd.DataFrame(trial.values).groupby(trial.fields, sort=True).mean()
    meta = trial.meta.groupby(trial.fields, sort=True)[[CONDITION_COLUMN, REPEAT_COLUMN]].first()
    z = scaled(means.to_numpy(float), trial.weights)
    condition, repeat = (meta[c].to_numpy() for c in (CONDITION_COLUMN, REPEAT_COLUMN))
    for a, b, shared in plan[["condition", "reference", "shared"]].itertuples(index=False):
        yield (
            a,
            b,
            {r: tuple(z[(repeat == r) & (condition == side)] for side in (a, b)) for r in shared},
        )


def energy_values(trial: Trial, plan: pd.DataFrame) -> list[dict[str, Any]]:
    """Score B per pair to score and shared repeat; NaN with fewer than ``MIN_FIELDS``
    fields a side."""
    return [
        {
            "condition": a,
            "reference": b,
            "repeat": r,
            "value": energy_distance(x, y) if min(len(x), len(y)) >= MIN_FIELDS else np.nan,
        }
        for a, b, sides in _field_sides(trial, plan)
        for r, (x, y) in sides.items()
    ]


def distance_values(trial: Trial, plan: pd.DataFrame) -> list[dict[str, Any]]:
    """Score D per pair to score and shared repeat; NaN with fewer than ``MIN_FIELDS`` fields a
    side, or without another repeat to show the direction."""
    rows = []
    for a, b, sides in _field_sides(trial, plan):
        shifts = {r: x.mean(axis=0) - y.mean(axis=0) for r, (x, y) in sides.items()}
        for r, (x, y) in sides.items():
            others = [shift for other, shift in shifts.items() if other != r]
            value = np.nan
            if others:
                direction = np.mean(others, axis=0)
                value = cohen_d(x @ direction, y @ direction)
            rows.append({"condition": a, "reference": b, "repeat": r, "value": value})
    return rows


def both_together(own: pd.DataFrame, apart: pd.DataFrame) -> pd.DataFrame:
    """Score F of each pair of ``apart`` (D's pairs, with their scores) from the scores E of its two
    conditions (``own``): log2(1 + s x d) of the two medians, so it can be checked from them."""
    itself = own.set_index("condition")["score"]
    s = (apart["condition"].map(itself) + apart["reference"].map(itself)) / 2
    product = s.clip(lower=0) * apart["score"]
    return apart.assign(score=np.sign(product) * np.log2(1 + product.abs()))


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
