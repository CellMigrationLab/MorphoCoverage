"""How well one trial of a parameter search separates the conditions: one number to compare
the trials by (owner, 2026-12-19; ported from fiberfeatures' optimizer study, draft PR #363).

A parameter search (a segmentation or feature-extraction setting tried on the same fields)
needs a score per trial. ``score_parameter_trial`` reads one trial's observation table and
gives one of five scores (``_trial_methods``), all within a biological repeat, so a batch
between repeats never reads as a separation:

- ``neighbour`` (A, the default; none did clearly better, #606): the field-weighted lift of
  the share of nearest neighbours that share an observation's condition over chance;
- ``neighbour_all`` (E): the same for each condition alone, among the neighbours of every compared
  condition, so two conditions alike lower it even when both differ from the control; ``pairs``
  then holds a row per condition, its ``reference`` empty;
- ``energy`` (B): the energy distance between the two conditions' field means;
- ``whole_table`` (C): the whole-table test's mean projection of the repeats' shifts;
- ``distance`` (D): how far apart the two conditions' fields are, in SD, along the direction the
  other repeats show. It keeps rising once every neighbour shares its condition (A stops at 1).

**Pairs.** Each condition against ``control``; without one, or when a condition shares no
biological repeat with it (an unpaired design), every pair of conditions that share at least
one repeat (``design``: ``all_pairs``); pairs sharing none are listed as ``not_paired`` and
not scored. ``pairs`` names the pairs explicitly. A pair's score is the median over its
shared repeats; the trial's is the worst pair's (``aggregate="worst"``), their mean, or
their mean on a log scale (``mean_log``, made for ``distance``).

**Repeats.** The field is the sampling unit (fields weigh equally in A, B and D) and
reproducibility needs biological repeats. One shared repeat is scored, with the
limitation stated (``SINGLE_REPEAT``); C and D need two and are then not assessed.

**Statuses**, never a silent 0: ``scored``; ``not_comparable`` when a feature column is
absent, a field of the FOV table has no row in the observation table (#746), or a compared
field holds no observation with every feature, since trials must score the same fields;
``not_assessed`` when no feature varies, no pair shares a repeat, or a pair cannot be scored
(its reason). ``score`` is NaN unless scored.

**Batch.** With a batch column in the FOV table (``TrialScoreOptions.batch_col``), a pair
whose two conditions hold no batch in common within a shared repeat is flagged
(``batch_flag``; ``pairs["batch"]`` ``split in r1``, else ``none``, or ``not checked``
without the column): reported, not penalised (owner, 2026-12-19). A shared repeat where a
condition has no batch recorded reads ``not assessed in r1``, never ``none``.

**What was not scored** is named in ``limitation``: the pairs sharing no repeat, and a pair's
shared repeats without a value (fewer than two fields a side for B and D, no possible neighbour for
A), which its median leaves out. The repeats a design cannot score are the same for every trial
of its fields, except that an A score capped by ``max_points`` can miss a field with very few
observations; they are stated and the trial stays ``scored``. Compare ``limitation`` first:
trials that name different repeats must not be compared.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._checks import as_count, check_column, check_seed, is_number
from .._frozen import owned
from .._identity import canonical_codes
from .._repeat_groups import paired_tables
from .._wording import listing
from ..data_check import validate_input_tables
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN, empty_values
from ..schema import canonical_fields, fov_positions
from ..separation import MAX_POINTS, K
from ._text_bank import section
from ._trial_methods import (
    ALL,
    Trial,
    distance_values,
    energy_values,
    neighbour_values,
    own_neighbour_values,
    relabelled_whole_table_values,
    varies,
    whole_table_values,
)

TEXT = section("states").score

METHODS = ("neighbour", "neighbour_all", "energy", "whole_table", "distance")
AGGREGATES = ("worst", "mean", "mean_log")
SCORED, NOT_ASSESSED, NOT_COMPARABLE, NOT_PAIRED = (
    "scored",
    "not_assessed",
    "not_comparable",
    "not_paired",
)
# The batch column of a pair: no batch column given, or no shared repeat split by batch.
BATCH_NOT_CHECKED, BATCH_NONE = "not checked", "none"
# Some shared repeat with a condition whose fields record no batch (its names follow).
BATCH_NOT_ASSESSED = "not assessed"
# A scored pair's reason when its median leaves shared repeats out (their names follow).
NOT_SCORED = TEXT["too few"]
SINGLE_REPEAT = TEXT["one repeat"]
_PAIR_COLUMNS = [
    "condition",
    "reference",
    "shared",
    "repeats",
    "score",
    "status",
    "reason",
    "batch",
]


@dataclass(frozen=True)
class TrialScoreOptions:
    """``aggregate`` over pairs (``worst``, ``mean`` or ``mean_log``); A's ``k`` and
    ``max_points``; the seed; the validator's ``fov_col``, ``group_cols`` and
    ``observation_unit``; the FOV-table column naming each field's batch (``batch_col``)."""

    aggregate: str = "worst"
    k: int = K
    max_points: int = MAX_POINTS
    random_state: int = 0
    fov_col: str | None = None
    group_cols: Sequence[str] | None = None
    observation_unit: str | None = None
    batch_col: str = "batch"

    def __post_init__(self) -> None:
        as_count(self.k, "k")
        # One observation has no neighbour: a sample holds at least one of each condition.
        as_count(self.max_points, "max_points", minimum=2)
        check_seed(self.random_state)
        check_column(self.batch_col, "batch_col")


@owned("pairs", "repeats", "settings")
@dataclass(frozen=True)
class TrialScore:
    """``score`` (NaN unless ``status`` is ``scored``), why not (``reason``), what a scored
    value cannot say (``limitation``), whether a pair is confounded with a batch
    (``batch_flag``); ``pairs``: one row per pair (shared repeats, score, status, reason,
    batch); ``repeats``: per pair and repeat, the value of A, B or D; ``settings``."""

    score: float
    status: str
    reason: str
    limitation: str
    batch_flag: bool
    pairs: pd.DataFrame
    repeats: pd.DataFrame
    settings: dict[str, Any]


def _shared(frame: pd.DataFrame, a: Any, b: Any) -> tuple[Any, ...]:
    """The repeats holding both ``a`` and ``b``, in order of appearance."""
    held = frame.groupby(CONDITION_COLUMN, sort=False)[REPEAT_COLUMN].unique()
    other = set(held.get(b, ()))
    return tuple(r for r in held.get(a, ()) if r in other)


def _check_pairs(wanted: list[tuple[Any, ...]]) -> None:
    """Refuse no pair, a pair that is not two different conditions and a pair named twice."""
    if not wanted:
        raise ValueError("pairs must name at least one pair of conditions, or be None")
    bad = [p for p in wanted if len(p) != 2 or p[0] == p[1]]
    if bad:
        raise ValueError(f"each pair must be two different conditions, not {listing(bad)}")
    if len({frozenset(p) for p in wanted}) < len(wanted):
        raise ValueError("pairs names the same two conditions more than once")


def _plan(
    frame: pd.DataFrame, control: Any, pairs: Sequence[tuple[Any, Any]] | None
) -> tuple[pd.DataFrame, str]:
    """The pairs (condition, reference, shared repeats) and the design."""
    conditions = list(pd.unique(frame[CONDITION_COLUMN]))
    named = [c for p in (pairs or ()) for c in p] + ([] if control is None else [control])
    unknown = [c for c in named if c not in conditions]
    if unknown:
        raise ValueError(f"conditions not in the trial: {listing(unknown)}")
    if pairs is not None:
        wanted, design = [tuple(p) for p in pairs], "pairs"
        _check_pairs(wanted)
    else:
        wanted = [(c, control) for c in conditions if c != control]
        design = "control"
        if control is None or any(not _shared(frame, a, b) for a, b in wanted):
            # Their natural order, not the rows': a pair's name seeds its draw of max_points.
            codes, _ = canonical_codes(pd.Series(conditions, dtype=object))
            ordered = [conditions[i] for i in np.argsort(codes)]
            wanted, design = list(combinations(ordered, 2)), "all_pairs"
    rows = [{"condition": a, "reference": b, "shared": _shared(frame, a, b)} for a, b in wanted]
    return pd.DataFrame(rows, columns=["condition", "reference", "shared"]), design


def _named(condition: Any, reference: Any) -> str:
    """A comparison as the messages name it."""
    return str(condition) if reference == ALL else f"{condition} vs {reference}"


def _alone(plan: pd.DataFrame) -> pd.DataFrame:
    """The plan of ``neighbour_all``: each compared condition, with the repeats it shares."""
    held: dict[Any, dict[Any, None]] = {}
    for a, b, shared in plan.itertuples(index=False):
        for condition in (a, b):
            held.setdefault(condition, {}).update(dict.fromkeys(shared))
    rows = [{"condition": c, "reference": ALL, "shared": tuple(r)} for c, r in held.items()]
    return pd.DataFrame(rows, columns=["condition", "reference", "shared"])


def _batch(data: Any, positions: np.ndarray, plan: pd.DataFrame, batch_col: str) -> list[str]:
    """Per pair, the shared repeats where its two conditions hold no batch in common
    (``split in r1``) and those where one has no batch recorded (``not assessed in r2``), else
    ``BATCH_NONE``; ``BATCH_NOT_CHECKED`` without a batch column."""
    if batch_col not in data.fovs:
        return [BATCH_NOT_CHECKED] * len(plan)
    frame = data.objects.assign(_batch=data.fovs[batch_col].to_numpy()[positions])
    frame = frame[~empty_values(frame["_batch"]).to_numpy(dtype=bool)]
    held = frame.groupby([CONDITION_COLUMN, REPEAT_COLUMN])["_batch"].agg(set).to_dict()
    found = []
    for a, b, shared in plan[["condition", "reference", "shared"]].itertuples(index=False):
        others = [c for c in plan["condition"] if c != a] if b == ALL else [b]
        beside = {r: [held[c, r] for c in others if (c, r) in held] for r in shared}
        unknown = [r for r in shared if (a, r) not in held or not beside[r]]
        apart = [r for r in shared if r not in unknown and not held[a, r] & set().union(*beside[r])]
        notes = [f"split in {listing(apart)}"] if apart else []
        if unknown:
            notes.append(f"{BATCH_NOT_ASSESSED} in {listing(unknown)}")
        found.append("; ".join(notes) or BATCH_NONE)
    return found


def _trial(
    data: Any, matrix: np.ndarray, rows: np.ndarray, weights: np.ndarray, options: Any
) -> Trial:
    """The observations ``rows`` in a canonical order (field key, then values), so the row
    order of the tables never changes a score."""
    positions = fov_positions(data, data.fovs)[rows]
    rank = np.empty(len(data.fovs), dtype=int)
    rank[canonical_fields(data)] = np.arange(len(data.fovs))
    values = matrix[rows]
    order = np.lexsort((*values.T[::-1], rank[positions]))
    kept = [
        c for c in (CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN) if c in data.objects
    ]
    meta = data.objects[kept].iloc[rows[order]].reset_index(drop=True)
    settings = (options.k, options.max_points, options.random_state)
    return Trial(values[order], rank[positions][order], meta, weights, settings)


def _pair_rows(plan: pd.DataFrame, values: list[dict[str, Any]], design: str) -> pd.DataFrame:
    """Each pair's score: the median of its repeats' values, with its status and reason."""
    by_pair = pd.DataFrame(values, columns=["condition", "reference", "repeat", "value"])
    rows = []
    for a, b, shared in plan[["condition", "reference", "shared"]].itertuples(index=False):
        found = by_pair[(by_pair["condition"] == a) & (by_pair["reference"] == b)]["value"]
        finite = found[np.isfinite(found.astype(float))]
        lost = by_pair.loc[found.index.difference(finite.index), "repeat"]
        score, status, reason = np.nan, SCORED, ""
        if not shared:
            status = NOT_PAIRED if design == "all_pairs" else NOT_ASSESSED
            reason = TEXT["no shared repeat"]
        elif not len(finite):
            status, reason = NOT_ASSESSED, TEXT["no repeat scored"]
        else:
            score = float(finite.median())
            reason = f"{NOT_SCORED} {listing(lost)}" if len(lost) else ""
        rows.append(
            {
                "condition": a,
                "reference": b,
                "shared": shared,
                "repeats": len(finite),
                "score": score,
                "status": status,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows, columns=_PAIR_COLUMNS[:-1])


def mean_log(distances: np.ndarray) -> float:
    """The mean of log2(1 + distance) over the pairs, a distance below 0 counting as much below: one
    score that rises when the conditions differ more or when each is more like itself (the
    difference over the spread within a condition), as much from 1 to 3 SD as from 3 to 7, so an
    easy pair cannot carry it and a pair without a difference adds about 0."""
    return float(np.mean(np.sign(distances) * np.log2(1 + np.abs(distances))))


def _verdict(pairs: pd.DataFrame, aggregate: str) -> tuple[float, str, str, str]:
    """The trial's score, status, reason and limitation from its pairs."""
    paired = pairs[pairs["status"] != NOT_PAIRED]
    if not len(paired):
        return np.nan, NOT_ASSESSED, TEXT["no pair"], ""
    failed = paired[paired["status"] != SCORED]
    if len(failed):
        names = [_named(*own) for own in failed[["condition", "reference"]].itertuples(index=False)]
        return (
            np.nan,
            NOT_ASSESSED,
            f"not assessed: {listing(names)} ({failed['reason'].iloc[0]})",
            "",
        )
    scores = paired["score"].astype(float)
    read = {"worst": np.min, "mean": np.mean, "mean_log": mean_log}[aggregate]
    score = float(read(scores.to_numpy()))
    notes = [SINGLE_REPEAT] if (paired["repeats"] == 1).any() else []
    for a, b, reason in paired[["condition", "reference", "reason"]].itertuples(index=False):
        if reason:
            notes.append(f"{_named(a, b)}: {reason}")
    unpaired = pairs[pairs["status"] == NOT_PAIRED]
    if len(unpaired):
        names = [
            _named(*own) for own in unpaired[["condition", "reference"]].itertuples(index=False)
        ]
        notes.append(TEXT["not shared"].format(named=listing(names)))
    return score, SCORED, "", "; ".join(notes)


def _unscored(status: str, reason: str, settings: dict[str, Any]) -> TrialScore:
    empty = pd.DataFrame(columns=_PAIR_COLUMNS)
    repeats = pd.DataFrame(columns=["condition", "reference", "repeat", "value"])
    return TrialScore(np.nan, status, reason, "", False, empty, repeats, settings)


def _check(method: str, options: TrialScoreOptions, features: list[str]) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {listing(METHODS)}, not {method!r}")
    if options.aggregate not in AGGREGATES:
        raise ValueError(f"aggregate must be one of {listing(AGGREGATES)}")
    if not features:
        raise ValueError("features must name at least one column")


def _check_weights(weights: Mapping[str, float] | None, features: list[str]) -> None:
    """Refuse a weight for no declared feature, one that is not a finite number of at least 0,
    and weights that leave no feature."""
    if weights is None:
        return
    unknown = [name for name in weights if name not in features]
    if unknown:
        raise ValueError(f"weights name columns that are not features: {listing(unknown)}")
    bad = [f for f, w in weights.items() if not (is_number(w) and np.isfinite(w) and w >= 0)]
    if bad:
        raise ValueError(f"weights must be finite numbers of at least 0: {listing(bad)}")
    if not any(weights.get(f, 1.0) > 0 for f in features):
        raise ValueError("weights must leave at least one feature with a weight above 0")


def _incomplete(data: Any, complete: np.ndarray, compared: np.ndarray) -> list[Any]:
    """The compared fields with no observation holding every feature."""
    positions = fov_positions(data, data.fovs)
    seen = pd.Series(complete[compared]).groupby(positions[compared]).any()
    return [data.fovs[data.fov_col].iloc[p] for p in seen.index[~seen.to_numpy()]]


class Scoring(NamedTuple):
    """How every trial of a search is scored: ``score_parameter_trial``'s arguments."""

    features: Sequence[str]
    method: str = "neighbour"
    control: Any = None
    pairs: Sequence[tuple[Any, Any]] | None = None
    weights: Mapping[str, float] | None = None
    options: TrialScoreOptions | None = None


class Compared(NamedTuple):
    """A validated trial that can be scored: its ``data`` and paired ``tables``, the ``trial``
    read, the planned pairs (``plan``; ``to_score``, those sharing a repeat), the ``design``,
    the compared (condition, repeat) ``cells`` and the validator's arguments (``common``)."""

    data: Any
    tables: tuple[pd.DataFrame, pd.DataFrame]
    trial: Trial
    plan: pd.DataFrame
    to_score: pd.DataFrame
    design: str
    cells: set[tuple[Any, Any]]
    scoring: Scoring
    common: dict[str, Any]
    settings: dict[str, Any]


def _without_rows(data: Any) -> list[Any]:
    """The fields of the FOV table with no row in the observation table, compared or not."""
    held = np.isin(np.arange(len(data.fovs)), fov_positions(data, data.fovs))
    return list(data.fovs[data.fov_col][~held])


def score_parameter_trial(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    features: Sequence[str],
    method: str = "neighbour",
    control: Any = None,
    pairs: Sequence[tuple[Any, Any]] | None = None,
    weights: Mapping[str, float] | None = None,
    options: TrialScoreOptions | None = None,
) -> TrialScore:
    """One parameter-search trial's score (see the module): ``features`` read, ``method``
    (one of ``METHODS``), pairs from ``control`` or ``pairs``, fixed feature ``weights``
    (A, B and D, after standardisation; default 1)."""
    scoring = Scoring(features, method, control, pairs, weights, options)
    found = compared_trial(objects, fovs, scoring)
    return found if isinstance(found, TrialScore) else scored_trial(found)


def _settings(scoring: Scoring) -> dict[str, Any]:
    """The settings a score records before its tables are read."""
    options = scoring.options
    return {
        "method": scoring.method,
        "aggregate": options.aggregate,
        "features": len(scoring.features),
        "k": options.k,
        "max_points": options.max_points,
        "random_state": options.random_state,
        "weights": "not applied (whole-table scaling)"
        if scoring.method == "whole_table"
        else bool(scoring.weights),
        "batch_col": options.batch_col,
    }


def compared_trial(
    objects: pd.DataFrame, fovs: pd.DataFrame, scoring: Scoring
) -> TrialScore | Compared:
    """The trial's tables checked and its comparisons planned, or why it has no score."""
    options = scoring.options or TrialScoreOptions()
    scoring = scoring._replace(features=list(dict.fromkeys(scoring.features)), options=options)
    features, method, control, pairs = scoring[:4]
    _check(method, options, features)
    _check_weights(scoring.weights, features)
    settings = _settings(scoring)
    absent = [f for f in features if f not in objects.columns]
    if absent:
        return _unscored(NOT_COMPARABLE, f"feature columns absent: {listing(absent)}", settings)
    names = [c for p in (pairs or ()) for c in p] + ([] if control is None else [control])
    field = (options.fov_col, options.group_cols)
    objects, fovs, *_ = paired_tables(objects, fovs, names=names, field=field)
    common = {
        "fov_col": options.fov_col,
        "group_cols": options.group_cols,
        "observation_unit": options.observation_unit,
    }
    data = validate_input_tables(objects, fovs=fovs, feature_cols=features, **common)
    if CONDITION_COLUMN not in data.objects or REPEAT_COLUMN not in data.objects:
        raise ValueError("the trial score needs the condition and biological_repeat columns")
    empty = _without_rows(data)
    if empty:
        # Before the pairs are planned: a condition may have lost every field.
        reason = TEXT["empty fields"].format(fields=len(empty), named=listing(empty))
        return _unscored(NOT_COMPARABLE, reason, settings)
    return _planned(data, (objects, fovs), scoring, common, settings)


def _planned(
    data: Any,
    tables: tuple[pd.DataFrame, pd.DataFrame],
    scoring: Scoring,
    common: dict[str, Any],
    settings: dict[str, Any],
) -> TrialScore | Compared:
    """The validated trial's comparisons and the observations they read (``compared_trial``)."""
    weights = scoring.weights
    plan, design = _plan(data.objects, scoring.control, scoring.pairs)
    if scoring.method == "neighbour_all":
        plan = _alone(plan)
    settings = {**settings, "design": design, "observation_unit": data.observation_unit}
    to_score = plan[plan["shared"].map(len) > 0]
    cells = {
        (c, r)
        for a, b, shared in to_score.itertuples(index=False)
        for r in shared
        for c in (a, b)
        if c != ALL
    }
    keys = zip(data.objects[CONDITION_COLUMN], data.objects[REPEAT_COLUMN], strict=True)
    compared = np.array([key in cells for key in keys], dtype=bool)
    matrix = data.feature_matrix()
    complete = ~np.isnan(matrix).any(axis=1)
    missing = _incomplete(data, complete, compared)
    if missing:
        reason = TEXT["incomplete fields"].format(fields=len(missing), named=listing(missing))
        return _unscored(NOT_COMPARABLE, reason, settings)
    rows = np.flatnonzero(compared & complete)
    w = np.array(
        [1.0 if weights is None else float(weights.get(f, 1.0)) for f in data.feature_cols]
    )
    trial = _trial(data, matrix, rows, w, scoring.options)
    settings["left_out"] = int((compared & ~complete).sum())
    if len(to_score) and not varies(trial.values):
        return _unscored(NOT_ASSESSED, TEXT["no variation"], settings)
    return Compared(data, tables, trial, plan, to_score, design, cells, scoring, common, settings)


def _pairs_scored(
    found: Compared, trial: Trial, whole: dict[tuple[Any, Any], tuple[float, str]]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Each planned pair's score on ``trial`` (as observed, or its conditions shuffled) and the
    values per repeat; ``whole``, method C's values."""
    read = {
        "neighbour": neighbour_values,
        "neighbour_all": own_neighbour_values,
        "energy": energy_values,
        "distance": distance_values,
    }
    scored = read.get(found.scoring.method)
    values = scored(trial, found.to_score) if scored and len(found.to_score) else []
    pairs = _pair_rows(found.plan, values, found.design)
    if found.scoring.method == "whole_table":
        pairs = _whole_table_pairs(pairs, whole)
    return pairs, values


def scored_trial(found: Compared) -> TrialScore:
    """The compared trial's score (``score_parameter_trial``)."""
    data, options = found.data, found.scoring.options
    whole = {}
    if found.scoring.method == "whole_table":
        common = {**found.common, "random_state": options.random_state}
        whole = whole_table_values(found.tables, found.scoring.features, found.to_score, common)
    pairs, values = _pairs_scored(found, found.trial, whole)
    pairs["batch"] = _batch(data, fov_positions(data, data.fovs), found.plan, options.batch_col)
    score, status, reason, limitation = _verdict(pairs, options.aggregate)
    repeats = pd.DataFrame(values, columns=["condition", "reference", "repeat", "value"])
    flagged = bool(pairs["batch"].astype(str).str.startswith("split").any())
    return TrialScore(score, status, reason, limitation, flagged, pairs, repeats, found.settings)


def relabelled_score(found: Compared, conditions: np.ndarray) -> float:
    """The compared trial's score with each field given the condition ``conditions`` holds for
    it (by ``Trial.fields``); NaN when it cannot be scored so. The conditions must have been
    shuffled among the compared fields of each repeat (``trial_reference``)."""
    trial = found.trial
    meta = trial.meta.assign(**{CONDITION_COLUMN: conditions[trial.fields]})
    trial = trial._replace(meta=meta)
    whole = {}
    if found.scoring.method == "whole_table":
        whole = relabelled_whole_table_values(trial, found.to_score)
    return _verdict(_pairs_scored(found, trial, whole)[0], found.scoring.options.aggregate)[0]


def _whole_table_pairs(
    pairs: pd.DataFrame, found: dict[tuple[Any, Any], tuple[float, str]]
) -> pd.DataFrame:
    """The pairs scored by C: its mean projection, or not assessed with the test's status."""
    pairs = pairs.copy()
    for i, row in pairs.iterrows():
        if not row["shared"]:
            continue
        value, status = found.get((row["condition"], row["reference"]), (np.nan, "not run"))
        pairs.loc[i, "repeats"] = len(row["shared"])
        if np.isfinite(value):
            pairs.loc[i, ["score", "status", "reason"]] = [value, SCORED, ""]
        else:
            reason = TEXT["one shared"].format(status=status)
            pairs.loc[i, ["score", "status", "reason"]] = [np.nan, NOT_ASSESSED, reason]
    return pairs


__all__ = [
    "AGGREGATES",
    "BATCH_NONE",
    "BATCH_NOT_ASSESSED",
    "BATCH_NOT_CHECKED",
    "METHODS",
    "NOT_ASSESSED",
    "NOT_COMPARABLE",
    "NOT_PAIRED",
    "SCORED",
    "SINGLE_REPEAT",
    "TrialScore",
    "TrialScoreOptions",
    "score_parameter_trial",
]
