"""“Did I image enough?” guard: a definition of new that calls a homogeneous population new says
nothing.

``strategies.novelty_null`` measures a definition's own false-alarm rate at a group's size and
feature count. “What limits my sampling?” and the fields to check already stop listing new states
where that rate is above 20%; “Did I image enough?” must do the same (audit of the THBS5 and
Silencing reports, A2): a "chance of a new state in one more field" and the "fields still needed"
read from such a definition are not evidence about the biology. A group in that case keeps its
counts but gets ``uninformative`` (the reason) and ``null_rate`` in the ``next_fov`` table."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._acquisition_scope import ACQUIRED_FIELDS, OBSERVED_FIELDS
from ._checks import is_number
from ._coded_refusal import CodedRefusal
from ._wording import percent
from .evaluator import iter_analysis_groups
from .schema import ValidatedInput, fov_positions
from .strategies.novelty_null import not_informative
from .strategies.support_novelty import SupportNoveltyEstimator


def mark_uninformative(
    frame: pd.DataFrame, data: ValidatedInput, novelty: SupportNoveltyEstimator
) -> pd.DataFrame:
    """``frame`` (one row per group, in ``iter_analysis_groups`` order) with the columns
    ``uninformative`` (the reason a list of new states is not informative at the group's size,
    else ``None``) and ``null_rate`` (the definition's rate on a homogeneous population)."""
    reasons: list[str | None] = []
    rates: list[float | None] = []
    for _, group_data in iter_analysis_groups(data):
        positions = fov_positions(group_data, group_data.fovs)
        sizes = np.bincount(positions[positions >= 0], minlength=len(group_data.fovs))
        reason, rate = not_informative(novelty, sizes, group_data.feature_cols)
        reasons.append(reason)
        rates.append(rate)
    if len(reasons) != len(frame):
        raise ValueError("the next-field table and the analysis groups disagree in length")
    return frame.assign(
        uninformative=pd.Series(reasons, index=frame.index, dtype=object),
        null_rate=pd.Series(rates, index=frame.index, dtype=object),
    )


def _reason(value: Any) -> bool:
    """Whether an ``uninformative`` cell holds a reason (``None`` when informative)."""
    return isinstance(value, str) and bool(value)


def is_uninformative(row: Any) -> bool:
    """Whether a ``next_fov`` row (or mapping) carries a reason."""
    return _reason(row["uninformative"])


def split_uninformative(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(informative, uninformative)`` rows of a ``next_fov`` table."""
    mask = frame["uninformative"].map(_reason)
    return frame[~mask], frame[mask]


def known_count(value: Any) -> int | None:
    """A count of a table's row as a number to say, ``None`` when absent or unknown (``<NA>``:
    the fields without observations of a FOV table rebuilt from the observations), never 0:
    a sentence says the count only when it is known."""
    return None if value is None or pd.isna(value) else int(value)


# Why the fields judged of a ``next_fov`` row cannot be said (``FieldsJudgedRefused.code``).
SCOPE_MISSING = "fields_judged_scope_missing"
EMPTY_UNKNOWN = "fields_judged_empty_count_unknown"
SCOPE_INVALID = "fields_judged_scope_invalid"
COUNT_INVALID = "fields_judged_count_invalid"
FIELDS_JUDGED_CODES = (SCOPE_MISSING, EMPTY_UNKNOWN, SCOPE_INVALID, COUNT_INVALID)


class FieldsJudgedRefused(CodedRefusal):
    """The fields a ``next_fov`` row was judged at cannot be told; ``code`` names the reason
    (one of ``FIELDS_JUDGED_CODES``) and the message says what to fix."""


def fields_judged(row: Any) -> int:
    """The fields with observations a ``next_fov`` row was judged at. Its ``acquisition_scope``
    says what ``fovs_imaged`` counts: only the fields with observations (``OBSERVED_FIELDS``,
    a FOV table rebuilt from the observations), so all of them; or every acquired field
    (``ACQUIRED_FIELDS``), so those without observations, a known count there, are taken off.
    Refused (``FieldsJudgedRefused``) when the row has no ``acquisition_scope`` or a missing
    one (``SCOPE_MISSING``), one that is neither of the two or contradicts the row's
    ``fovs_from_observations`` (``SCOPE_INVALID``), on acquired fields when the empty count is
    unknown (``EMPTY_UNKNOWN``: it is never read as 0), or when a count is not a whole number
    of at least 0, or the empty fields outnumber the fields (``COUNT_INVALID``)."""
    scope = _scope(row)
    imaged = _count(row.get("fovs_imaged"), "fovs_imaged")
    if imaged is None:
        raise FieldsJudgedRefused(
            COUNT_INVALID,
            "the next-field row has no fovs_imaged, so the fields judged are not known; "
            "build the table with the report, which records it",
        )
    if scope == OBSERVED_FIELDS:
        return imaged
    empty = _count(row.get("fovs_without_observations"), "fovs_without_observations")
    if empty is None:
        raise FieldsJudgedRefused(
            EMPTY_UNKNOWN,
            "the next-field row is on acquired fields but its fovs_without_observations is "
            "absent or unknown (<NA>), so the fields with observations are not known and 0 is "
            "not assumed; give the FOV table of every acquired field, or, without one, build "
            "the table from the observations alone (its scope is then the fields with "
            "observations)",
        )
    if empty > imaged:
        raise FieldsJudgedRefused(
            COUNT_INVALID,
            f"the next-field row counts {empty} fields without observations among "
            f"{imaged} fields imaged; build the table with the report",
        )
    return imaged - empty


def _scope(row: Any) -> str:
    """A ``next_fov`` row's ``acquisition_scope``, one of the two (see ``fields_judged``)."""
    scope = row["acquisition_scope"] if "acquisition_scope" in row.index else None
    if scope is None or (pd.api.types.is_scalar(scope) and pd.isna(scope)):
        raise FieldsJudgedRefused(
            SCOPE_MISSING,
            "the next-field row has no acquisition_scope, so what fovs_imaged counts is not "
            "known and the fields judged are not guessed; build the table with the report "
            "(sufficiency with a FOV table, or from the observations), which records it",
        )
    if not isinstance(scope, str) or scope not in (ACQUIRED_FIELDS, OBSERVED_FIELDS):
        raise FieldsJudgedRefused(
            SCOPE_INVALID,
            f"the next-field row's acquisition_scope is {scope!r}, neither "
            f"{ACQUIRED_FIELDS!r} nor {OBSERVED_FIELDS!r}, so what fovs_imaged counts is not "
            "known; build the table with the report, which records it",
        )
    flag = row.get("fovs_from_observations")
    if isinstance(flag, (bool, np.bool_)) and bool(flag) != (scope == OBSERVED_FIELDS):
        raise FieldsJudgedRefused(
            SCOPE_INVALID,
            f"the next-field row's acquisition_scope ({scope!r}) contradicts its "
            f"fovs_from_observations ({bool(flag)}); build the table with the report",
        )
    return scope


def _count(value: Any, name: str) -> int | None:
    """``value`` as a count of fields: ``None`` when absent or unknown (``<NA>``); a whole
    number of at least 0 (an integral float, as a CSV reads one, exactly), else refused
    (``COUNT_INVALID``), never truncated."""
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return None
    if not is_number(value) or not float(value).is_integer() or value < 0:
        raise FieldsJudgedRefused(
            COUNT_INVALID,
            f"the next-field row's {name} is {value!r}, not a whole number of fields of at "
            "least 0; build the table with the report",
        )
    return int(value)


def uninformative_sentence(silent: pd.DataFrame, groups: int) -> str | None:
    """One line for the groups where the chance of a new state is not given, with the fields
    it was judged at and the rates the definition showed on a homogeneous population;
    ``None`` when no group is in that case."""
    if silent.empty:
        return None
    fields = sorted(fields_judged(row) for _, row in silent.iterrows())
    rates = [float(r) for r in silent["null_rate"].dropna()]
    where = "" if groups == 1 else f" in {_among(len(silent), groups)}"
    rate = ""
    if rates:
        low, high = percent(min(rates)), percent(max(rates))
        shown = low if low == high else f"{low} to {high}"
        rate = (
            f": this definition of new calls {shown} of the fields of a homogeneous "
            "population of that size new"
        )
    size = f"{fields[0]}" if fields[0] == fields[-1] else f"{fields[0]} to {fields[-1]}"
    return (
        f"One more field: not informative{where} with {size} fields in the declared features"
        f"{rate}, so no chance of a new state and no number of fields still needed is given."
    )


def _among(k: int, n: int) -> str:
    return "the group" if n == 1 else (f"all {n} groups" if k == n else f"{k} of {n} groups")


__all__ = [
    "COUNT_INVALID",
    "EMPTY_UNKNOWN",
    "FIELDS_JUDGED_CODES",
    "SCOPE_INVALID",
    "SCOPE_MISSING",
    "FieldsJudgedRefused",
    "fields_judged",
    "is_uninformative",
    "mark_uninformative",
    "split_uninformative",
    "uninformative_sentence",
]
