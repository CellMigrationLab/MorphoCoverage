"""What question 10's groups are, read against the conditions (private; ``_populations``,
``_html_next``; owner, 2026-10-06, audit 10: A7, A8, C3, C4, A13).

- **Mostly one condition** (``composition``): a group of which one condition holds
  ``MOSTLY`` or more of the cells is that condition's shift, not a subpopulation (a condition
  94% in a group and its control 0% is the condition, seen as a group).
- **Of the control** (``composition``): such a group of the control is the control's usual cells.
- **In one biological repeat** (``one_repeat``): a group seen in one repeat only, of those its
  conditions were imaged in, is probably that day's images, not a result.
- **In one image** (``group_words``): a group whose cells all lie in one field is that image,
  not a result, whichever condition it is of (owner, 26 December 2026).
- **Against the compared control** (``against_controls``): a group's defining features are
  its cells' Cohen's d against the cells of the control its cells are compared with (each
  condition's own control; a control's parent, else itself), not against every cell pooled,
  so a group of a condition's cells that reads "low area" against cells pooled over two
  experiments 2.4-fold apart reads "high area" against its control, as question 9 does.
- **Values when experiments differ** (``compared_values``): with several controls and no
  ``normalize``, the groups are found on the values normalised to each condition's own
  control (the other tables centred per repeat), as with ``normalize``, so raw values pooled
  across experiments do not make groups of experiments; said in the method line.
- **A rule on few values** (``few_valued``): a rule that thresholds a feature taking few
  distinct values (``_value_checks.has_few_values``) is said, as it rests on the cells off its
  most common value.
- **Ranking** (``by_evidence``): the most different condition is the one of the smallest q,
  then the largest effect; without any q, the largest effect (before, the order of the rows).
- **Rare** (``RARE_SHARE``): the page suggests declaring a group as the rare phenotype only
  when it holds at most this share of the cells and is not mostly one condition.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .._wording import listing, percent
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..normalize import control_mean_problem
from ..retrospective._value_checks import has_few_values
from ..sampling_unit.populations import DEFINING, defined_by
from ..statistics import cohen_d
from ._contrasts import not_divided
from ._missing_features import not_read, read_together

if TYPE_CHECKING:
    from .setup import Setup

# One condition holding this share of a group's cells: its shift, not a subpopulation.
MOSTLY = 0.9
# The page suggests a group as the rare phenotype at most at this share of the cells: an
# engineering threshold, not calibrated (kept, owner, 2026-10-06).
RARE_SHARE = 0.1
# Under the table when the groups are described against their compared controls.
AGAINST_WORDS = (
    "Defined by: each group's {units} against those of the control they are compared with, "
    "a group mostly of a control against every other {unit}."
)
# When a control mean cannot divide the values: the groups are found on them as given.
NOT_NORMALISED = "Clustered on the values as given, not normalised to each condition's own control"
EXPERIMENTS_DIFFER = (
    "on values normalised to each condition's own control, as the experiments have their own "
    "controls"
)


def composition(marked: pd.DataFrame, name: str) -> tuple[Any, float] | None:
    """``(condition, share)`` when one condition holds ``MOSTLY`` or more of the group's
    cells, else ``None``."""
    if CONDITION_COLUMN not in marked or name not in marked:
        return None
    inside = marked.loc[marked[name].eq(1), CONDITION_COLUMN]
    if not len(inside):
        return None
    shares = inside.value_counts(normalize=True)
    return (shares.index[0], float(shares.iloc[0])) if shares.iloc[0] >= MOSTLY else None


def one_repeat(marked: pd.DataFrame, name: str) -> int:
    """Of how many biological repeats a group was seen in one only: those holding the conditions
    of its cells; 0 when it was seen in more, or could not have been."""
    if not {CONDITION_COLUMN, REPEAT_COLUMN} <= set(marked) or name not in marked:
        return 0
    inside = marked[marked[name].eq(1)]
    if inside[REPEAT_COLUMN].nunique() != 1:
        return 0
    could = marked[marked[CONDITION_COLUMN].isin(inside[CONDITION_COLUMN].unique())]
    repeats = int(could[REPEAT_COLUMN].nunique())
    return repeats if repeats > 1 else 0


def no_result(context: Mapping[str, Any]) -> bool:
    """Whether a group is not one to validate: all in one image, or in one repeat only."""
    return bool(context.get("one_image") or context.get("one_repeat"))


def group_words(context: Mapping[str, Any], units: str) -> str:
    """What a group is when it is no subpopulation: ``all in one image: not a result`` (owner,
    26 December 2026), in one biological repeat only, else mostly one condition
    (``mostly_words``), else empty."""
    if context.get("one_image"):
        return "all in one image: not a result"
    if repeats := context.get("one_repeat"):
        return f"seen in 1 of {repeats} repeats only: probably that day's images, not a result"
    mostly = context.get("mostly")
    return mostly_words(mostly, units, context.get("of_control", False)) if mostly else ""


def mostly_words(mostly: tuple[Any, float], units: str, of_control: bool = False) -> str:
    """``mostly a1, 94% of its cells: its shift, not a subpopulation``; ``of_control``: the
    control has no shift, these are its usual cells."""
    condition, share = mostly
    what = f"the control's usual {units}" if of_control else "its shift"
    return f"mostly {condition}, {percent(share)} of its {units}: {what}, not a subpopulation"


def _controls_of(setup: Setup, conditions: pd.Series) -> set[Any] | None:
    """The controls the conditions of a group's cells are compared with, or ``None``."""
    own = setup.own_references
    if own is not None:
        return {own.get(c, c) for c in pd.unique(conditions)}
    single = (setup.single_control or {}).get(CONDITION_COLUMN)
    return None if single is None else {single}


def _controls(setup: Setup) -> set[Any]:
    """Every control a condition is compared with."""
    own = setup.own_references
    if own is not None:
        return set(own.values())
    single = (setup.single_control or {}).get(CONDITION_COLUMN)
    return set() if single is None else {single}


def _d(inside: np.ndarray, outside: np.ndarray) -> float:
    """Cohen's d of ``inside`` against ``outside``, missing values aside."""
    inside, outside = inside[~np.isnan(inside)], outside[~np.isnan(outside)]
    return float(cohen_d(inside, outside)) if len(inside) > 1 and len(outside) > 1 else np.nan


def against_controls(table: pd.DataFrame, marked: pd.DataFrame, setup: Setup) -> bool:
    """Each described group's defining features against the cells of its compared controls,
    in place in ``table`` (``defining``, ``defined_by``); whether any was redescribed."""
    if CONDITION_COLUMN not in marked:
        return False
    features = [c for c in setup.columns if c in marked]
    changed = False
    for index, row in table.iterrows():
        name = row["population"]
        if not row["defining"] or name not in marked:
            continue
        member = marked[name].eq(1).to_numpy()
        controls = _controls_of(setup, marked.loc[member, CONDITION_COLUMN])
        mostly = composition(marked, name)
        if controls is None or (mostly is not None and mostly[0] in controls):
            continue  # a group of a control's own cells: against every other cell
        reference = marked[CONDITION_COLUMN].isin(controls).to_numpy() & ~member
        if reference.sum() < 2 or member.sum() < 2:
            continue
        values = marked[features].to_numpy(dtype=float)
        with warnings.catch_warnings():
            # fallback: a feature without spread: NaN d, ordered last
            warnings.simplefilter("ignore", RuntimeWarning)
            d = np.array(
                [_d(values[member, j], values[reference, j]) for j in range(len(features))]
            )
        order = np.argsort(-np.abs(np.nan_to_num(d)))
        pairs = [(features[i], float(d[i])) for i in order[:DEFINING] if np.isfinite(d[i])]
        table.at[index, "defining"] = pairs
        table.at[index, "defined_by"] = defined_by(pairs)
        changed = True
    return changed


def compared_values(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, raw: pd.DataFrame | None
) -> tuple[pd.DataFrame, Setup, dict[str, Any]]:
    """The values the groups are found on, the Setup that reads them, and the result's
    ``normalised`` (whether they are normalised because the experiments differ, see the
    module) and ``not_normalised`` (why not when they cannot be: the values as given when a
    control mean is not positive, said in the report; a feature left out for its missing
    values, #783, or 0 or one negative value in every observation, is not asked). Any other
    problem raises."""
    if setup.normalize is not None or setup.comparisons is None or raw is None:
        return objects, setup, {"normalised": False, "not_normalised": None}
    from ._feature_space import analysed_tables  # the assembly imports this module

    normalised = replace(setup, normalize="control_mean")
    problem = _own_control_problem(raw, fovs, normalised)
    # A feature the groups do not read, left out (#783) or 0 (or one negative value) in every
    # observation (owner, 23 December 2026), never decides how the others are read; one that can
    # be normalised stays, to describe them.
    unread = not_read(raw, setup)
    if problem is not None and unread:
        problem = _own_control_problem(raw, fovs, read_together(normalised, unread))
        lost = not_divided(normalised, raw, fovs, unread)
        normalised = read_together(normalised, dict.fromkeys(lost, 0.0))
    if problem is not None:
        return objects, setup, {"normalised": False, "not_normalised": problem}
    values = analysed_tables(normalised.prepared(raw, fovs), fovs, normalised)
    return values, normalised, {"normalised": True, "not_normalised": None}


def _own_control_problem(raw: pd.DataFrame, fovs: pd.DataFrame, setup: Setup) -> str | None:
    """``for the control MOCK, in biological_repeat=R1, the control mean of 'x' is negative
    (-0.3)``: the first own control whose mean cannot divide the values (zero, negative or
    undefined; ``normalize.control_mean_problem``, the case ``normalize_to_own`` refuses),
    or ``None``."""
    own = setup.own_references
    if own is None or not setup.columns:
        return None
    for reference in dict.fromkeys(own.values()):
        problem = control_mean_problem(
            raw,
            fovs,
            feature_cols=setup.columns,
            control={CONDITION_COLUMN: reference},
            repeat_col=setup.pairing_col(fovs),
            leave_out_missing=True,
            **setup.common,
        )
        if problem is not None:
            return f"for the control {reference}, {problem}"
    return None


def few_valued(row: Any, marked: pd.DataFrame) -> list[str]:
    """The features of a group's rule that take few distinct values."""
    terms = row.get("rule_terms", ())
    named = list(dict.fromkeys(term[0] for term in terms or ()))
    return [f for f in named if f in marked and has_few_values(marked[f].to_numpy(dtype=float))]


def few_words(features: list[str], units: str) -> str:
    """``its rule thresholds count, a feature with few distinct values: ...``."""
    what = "features" if len(features) > 1 else "a feature"
    return (
        f"its rule thresholds {listing(features)}, {what} with few distinct values: the rule "
        f"rests on the {units} off the most common value"
    )


def context_of(
    row: Mapping[str, Any], marked: pd.DataFrame, several: bool, setup: Setup
) -> dict[str, Any]:
    """A group read against the conditions: all in one image, in one biological repeat only,
    mostly one condition (only with several: one condition is every group's own, never its
    shift; decision 82), whether that is a control, and a rule on few values."""
    name = row["population"]
    mostly = composition(marked, name) if several else None
    return {
        "one_image": row["fields"] == 1,
        "one_repeat": one_repeat(marked, name),
        "mostly": mostly,
        "of_control": mostly is not None and mostly[0] in _controls(setup),
        "few": few_valued(row, marked),
    }


def by_evidence(tests: pd.DataFrame) -> pd.DataFrame:
    """The tests ordered by evidence: the smallest q, then the largest effect (|d|)."""
    return tests.assign(_effect=-tests["d"].abs()).sort_values(
        ["q_paired", "_effect", "p_paired"], na_position="last"
    )
