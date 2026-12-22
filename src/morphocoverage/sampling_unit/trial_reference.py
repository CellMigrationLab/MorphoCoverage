"""The best trial of a parameter search against chance: its score beside the best score the same
search finds when the conditions are shuffled (#747).

A search keeps its best trial, and the best of many scores is high even without an effect (the
winner's curse): compared with one trial's shuffled scores it would look better than chance on
null data. ``max_over_trials_reference`` therefore repeats the choice under each shuffle:

- **Shuffle**: the conditions are given in another order to the compared units of each
  biological repeat (``_label_shuffles``), so every repeat keeps its number of units of each
  condition and a batch between repeats never counts. The unit is the highest one below the
  repeat the data name, as in the whole-table test (``whole_table._units``): the technical
  repeat, else the analysis groups beyond the condition and the repeat, else the field;
  ``unit_col`` names another. A well moves whole.
- **Maximum**: every scored trial is scored again under the same assignment
  (``score_parameter_trial``'s own method, pairs and aggregation) and the best score kept.
- **p**: when at most ``n_shuffles`` distinct assignments exist, all are enumerated and
  ``share`` is the exact share of them whose best score is at least the observed best, the
  observed assignment among them; else ``(extreme + 1) / (n_shuffles + 1)`` over random ones.
  Ties count within ``1e-12 * max(observed, 1)``. ``p`` is ``share``, but NaN (``status``
  ``unresolved``) with fewer than ``MIN_ASSIGNMENTS`` distinct assignments: 3 fields against 3
  in one repeat, perfectly apart, give a ``share`` of 2/20 and no ``p``.

A shuffle under which a scored trial cannot be scored (wells of unequal numbers of fields can
leave a side too few) counts as at least the observed best, so it never lowers the p.

The reference asks whether these units differ more than relabelled ones would after the same
search, not whether the difference repeats: the biological repeat is the unit of
reproducibility. With more than two compared conditions the p is against no difference between
any of them; a low p does not say that the worst pair, or every pair, differs. For one pair, give
``pairs=[(condition, control)]``. Shuffling fields when the wells of a repeat differ is
anti-conservative; name the wells. ``limitation`` says so whenever fields are shuffled (undeclared
wells cannot be told from the tables) or several conditions compared, and when the smallest p these
assignments can give is above ``REACHABLE`` (many of them score alike).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._checks import as_count, check_seed
from .._frozen import owned
from .._seeds import group_rng
from .._wording import listing
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN, empty_values
from ..schema import canonical_fields
from ..statistics import monte_carlo_p
from ._label_shuffles import (
    MIN_ASSIGNMENTS,
    assignments,
    count_at_least,
    every_assignment,
    permuted_within,
)
from ._units import FIELD, is_exact
from .trial_score import (
    NOT_ASSESSED,
    SCORED,
    Compared,
    Scoring,
    TrialScore,
    TrialScoreOptions,
    compared_trial,
    relabelled_score,
    scored_trial,
)
from .whole_table import _units

N_SHUFFLES = 200
UNRESOLVED = "unresolved"
# The smallest p the assignments must be able to give; above it ``limitation`` says so.
REACHABLE = 0.05


@owned("maxima", "trials", "settings")
@dataclass(frozen=True)
class TrialReference:
    """The best trial (``best``, its key; ``observed``, its score) against the shuffled
    searches: ``p`` (NaN unless ``status`` is ``scored``), the ``share`` it is read from, kept
    when unresolved; ``exact``, whether every one of the ``assignments`` was enumerated;
    ``maxima``, the best score over the trials of each shuffle (NaN when one could not be
    scored); ``shuffled``, the unit moved and ``units``, how many; ``reason`` and
    ``limitation``; ``trials``, each trial's own score, status and reason; ``settings``."""

    p: float
    share: float
    observed: float
    best: Any
    status: str
    reason: str
    limitation: str
    exact: bool
    assignments: int
    shuffled: str
    units: int
    maxima: np.ndarray
    trials: pd.DataFrame
    settings: dict[str, Any]


class _Shuffled(NamedTuple):
    """What a shuffle moves: each field's condition code (``codes``, by ``Trial.fields``) into
    ``conditions``, the compared fields (``moved``) and each one's ``unit``, the units'
    ``labels`` and ``repeat``, and the unit's ``name``."""

    codes: np.ndarray
    conditions: np.ndarray
    moved: np.ndarray
    unit: np.ndarray
    labels: np.ndarray
    repeat: np.ndarray
    name: str

    def by_field(self, labels: np.ndarray) -> np.ndarray:
        """Each field's condition when the units carry ``labels``."""
        codes = self.codes.copy()
        codes[self.moved] = labels[self.unit]
        return self.conditions[codes]


def _check_unit(frame: pd.DataFrame, unit_col: str) -> None:
    """``unit_col`` names whole units: no empty value, one condition each within a repeat, and
    no technical repeat split between two."""
    if empty_values(frame[unit_col]).any():
        raise ValueError(f"unit_col {unit_col!r} is empty for some compared fields")
    held = frame.groupby([REPEAT_COLUMN, unit_col], observed=True)[CONDITION_COLUMN].nunique()
    if (held > 1).any():
        repeat, unit = held.index[held > 1][0]
        raise ValueError(
            f"{unit_col} {unit!r} holds fields of several conditions in repeat {repeat!r}: it "
            "cannot be moved whole; give each condition's units their own names"
        )
    if TECHNICAL_REPEAT_COLUMN not in frame or empty_values(frame[TECHNICAL_REPEAT_COLUMN]).all():
        return
    well = [CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN]
    split = frame.groupby(well, observed=True)[unit_col].nunique()
    if (split > 1).any():
        raise ValueError(
            f"unit_col {unit_col!r} splits technical repeat {split.index[split > 1][0][-1]!r}: "
            "a well moves whole"
        )


def _shuffled(found: Compared, unit_col: str | None) -> _Shuffled:
    """The compared units of the trials' common fields (see the module)."""
    data = found.data
    frame = data.fovs.iloc[canonical_fields(data)].reset_index(drop=True)
    codes, conditions = pd.factorize(frame[CONDITION_COLUMN].astype(object))
    cells = zip(frame[CONDITION_COLUMN], frame[REPEAT_COLUMN], strict=True)
    moved = np.array([cell in found.cells for cell in cells], dtype=bool)
    frame = frame[moved]
    if unit_col is None:
        name, columns = _units(data)
    else:
        if unit_col not in frame:
            raise ValueError(f"unit_col {unit_col!r} is not a column of the FOV table")
        _check_unit(frame, unit_col)
        name, columns = unit_col, [CONDITION_COLUMN, REPEAT_COLUMN, unit_col]
    unit = np.arange(len(frame))
    if columns:
        unit = frame.groupby(columns, sort=False, observed=True).ngroup().to_numpy()
    first = np.unique(unit, return_index=True)[1]
    repeat = pd.factorize(frame[REPEAT_COLUMN].astype(object))[0]
    labels = codes[moved][first]
    return _Shuffled(codes, np.asarray(conditions), moved, unit, labels, repeat[first], name)


def _wells_named_apart(found: Compared) -> Compared:
    """``found`` with each technical repeat named by its own number: well ``1`` of two
    conditions stays two wells when a shuffle gives both one condition."""
    meta = found.trial.meta
    if TECHNICAL_REPEAT_COLUMN not in meta or empty_values(meta[TECHNICAL_REPEAT_COLUMN]).all():
        return found
    well = [CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN]
    numbers = meta.groupby(well, observed=True).ngroup()
    meta = meta.assign(**{TECHNICAL_REPEAT_COLUMN: numbers})
    return found._replace(trial=found.trial._replace(meta=meta))


def _smallest_p(maxima: np.ndarray, observed: float, exact: bool) -> float:
    """The smallest p an assignment could have among those scored (all of them, or the draws and
    the observed one): the share at least as high as their best, those without a score included."""
    pool = maxima if exact else np.append(maxima, observed)
    top = float(np.nanmax(pool))
    return count_at_least(np.where(np.isnan(pool), np.inf, pool), top) / len(pool)


def _limitation(
    best: TrialScore,
    shuffled: _Shuffled,
    distinct: int,
    smallest: float,
    unscored: int,
    drawn: int | None,
) -> str:
    """What the reference cannot say: the best trial's own limitation, what the p is against with
    several conditions, fields shuffled one by one, too few assignments, too few of them
    ``drawn`` (``None`` when all were scored) or too many alike, the shuffles without a score."""
    notes = [best.limitation] if best.limitation else []
    conditions = len(np.unique(shuffled.labels))
    if conditions > 2:
        notes.append(
            f"{conditions} conditions compared: the p is against no difference between any of "
            "them; a low p does not say that the worst pair, or every pair, differs. For one "
            "pair, give pairs=[(condition, control)]"
        )
    if shuffled.name == FIELD:
        # Always: wells that were not declared cannot be told from the tables.
        notes.append(
            f"fields shuffled one by one: if fields share a well, name it "
            f"({TECHNICAL_REPEAT_COLUMN!r} or unit_col), or the p is too small"
        )
    if distinct < MIN_ASSIGNMENTS:
        notes.append(
            f"{distinct} distinct assignments, fewer than {MIN_ASSIGNMENTS}: the shuffles cannot "
            "resolve a difference"
        )
    elif drawn is not None and monte_carlo_p(0, drawn) > REACHABLE:
        notes.append(
            f"too few shuffles: raise n_shuffles ({drawn} random ones give no p below "
            f"{monte_carlo_p(0, drawn):.2g})"
        )
    elif smallest > REACHABLE:
        notes.append(
            f"many assignments score alike: the smallest p they can give is {smallest:.2g}, so a "
            "difference cannot reach a low p"
        )
    if unscored:
        notes.append(
            f"{unscored} shuffles left a trial without a score, counted as at least the best"
        )
    return "; ".join(notes)


def _reference(
    compared: dict[Any, Compared],
    scores: dict[Any, TrialScore],
    trials: pd.DataFrame,
    asked: dict[str, Any],
    seed: int,
) -> TrialReference:
    """The scored trials' reference (``max_over_trials_reference``)."""
    n = asked["n_shuffles"]
    shuffled = _shuffled(next(iter(compared.values())), asked["unit_col"])
    read = [_wells_named_apart(found) for found in compared.values()]

    def every_score(labels: np.ndarray) -> np.ndarray:
        conditions = shuffled.by_field(labels)
        return np.array([relabelled_score(found, conditions) for found in read])

    # The observed scores by the shuffles' own arithmetic, so a tie is a tie.
    own = every_score(shuffled.labels)
    best = list(compared)[int(np.argmax(own))]
    observed = float(own.max())
    distinct = assignments(shuffled.labels, shuffled.repeat)
    # No enumeration budget beyond n_shuffles: each assignment scores every trial again.
    exact = is_exact(distinct, n, budget=0)
    if exact:
        rows = every_assignment(shuffled.labels, shuffled.repeat)
    else:
        rng = group_rng(seed, {"reference": "max over trials"})
        rows = iter(permuted_within(shuffled.labels, shuffled.repeat, n, rng)[1:])
    # A trial without a score makes the shuffle's maximum NaN: unknown, counted as extreme.
    maxima = np.array([every_score(labels).max() for labels in rows])
    unscored = np.isnan(maxima)
    smallest = _smallest_p(maxima, observed, exact)
    extreme = count_at_least(np.where(unscored, np.inf, maxima), observed)
    share = extreme / distinct if exact else monte_carlo_p(extreme, n)
    resolved = distinct >= MIN_ASSIGNMENTS
    return TrialReference(
        p=share if resolved else np.nan,
        share=share,
        observed=observed,
        best=best,
        status=SCORED if resolved else UNRESOLVED,
        reason="" if resolved else f"fewer than {MIN_ASSIGNMENTS} distinct assignments",
        limitation=_limitation(
            scores[best], shuffled, distinct, smallest, int(unscored.sum()), None if exact else n
        ),
        exact=exact,
        assignments=distinct,
        shuffled=shuffled.name,
        units=len(shuffled.labels),
        maxima=maxima,
        trials=trials,
        settings={**scores[best].settings, **asked},
    )


def max_over_trials_reference(
    trials: Mapping[Any, pd.DataFrame],
    fovs: pd.DataFrame,
    *,
    n_shuffles: int = N_SHUFFLES,
    unit_col: str | None = None,
    **scoring: Any,
) -> TrialReference:
    """The best trial's score against the best score over all ``trials`` under each shuffle of
    the conditions (see the module).

    ``trials`` maps each trial's key to its observation table, all on the fields of ``fovs``.
    ``scoring``: ``score_parameter_trial``'s keyword arguments, the same for every trial
    (``features``, required; ``method``, ``control``, ``pairs``, ``weights``, ``options``,
    whose ``random_state`` seeds the shuffles too). ``n_shuffles``: the random shuffles, or the
    most assignments enumerated. ``unit_col``: the FOV-table column naming the units moved whole
    (a well); by default the unit the data name. Trials that are not ``scored`` are listed in
    the result's ``trials`` and take no part; with none scored, ``status`` is ``not_assessed``
    and the ``p`` NaN."""
    how = Scoring(**scoring)
    seed = check_seed((how.options or TrialScoreOptions()).random_state)
    n_shuffles = as_count(n_shuffles, "n_shuffles")
    asked = {"n_shuffles": n_shuffles, "unit_col": unit_col, "min_assignments": MIN_ASSIGNMENTS}
    if not trials:
        raise ValueError("trials must hold at least one trial's observation table")
    compared: dict[Any, Compared] = {}
    scores: dict[Any, TrialScore] = {}
    for key, objects in trials.items():
        found = compared_trial(objects, fovs, how)
        scores[key] = found if isinstance(found, TrialScore) else scored_trial(found)
        if isinstance(found, Compared) and scores[key].status == SCORED:
            compared[key] = found
    table = pd.DataFrame(
        {
            "trial": list(scores),
            "score": [s.score for s in scores.values()],
            "status": [s.status for s in scores.values()],
            "reason": [s.reason for s in scores.values()],
        }
    )
    if compared:
        return _reference(compared, scores, table, asked, seed)
    first = next(iter(scores.values()))
    return TrialReference(
        p=np.nan,
        share=np.nan,
        observed=np.nan,
        best=None,
        status=NOT_ASSESSED,
        reason=f"no trial was scored: {listing(list(dict.fromkeys(table['reason'])))}",
        limitation="",
        exact=False,
        assignments=0,
        shuffled="",
        units=0,
        maxima=np.array([]),
        trials=table,
        settings={**first.settings, **asked},
    )


__all__ = [
    "MIN_ASSIGNMENTS",
    "N_SHUFFLES",
    "REACHABLE",
    "UNRESOLVED",
    "TrialReference",
    "max_over_trials_reference",
]
