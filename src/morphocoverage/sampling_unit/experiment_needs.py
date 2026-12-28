"""What the next experiment needs for each aim (private; "How should I plan the next
experiment?"; owner decision 59, 27 December 2026).

Pure rules on the answers of each result (``ResultAnswers.table``) and on how precise each mean
is now (``precision_now``): the fields with which every result stays within its limit, the fields
for a precise mean, the results that more repeats make reproducible, the fields that find a rare
observation. The words are ``workflows.answers.next_time``'s.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..statistics import fovs_to_detect
from . import result_rules as rules
from .contrast_repeats import MIN_REPEATS
from .contrast_sampling import MIN_FIELDS, PRACTICAL

# The aims, a row each (``ResultAnswers.needs``).
NOW, SMALLER, MEANS = "differences seen now", "smaller differences", "mean of each well"
REPRODUCIBLE, RARE = "reproducible differences", "rare cells"
# The numbers of repeats that the reproducible differences are said for: this many times the
# repeats of now, at most so many in all.
TIMES, MOST_PLANNED = (2, 4), 12
# Beyond this many fields for a precise mean no number is given.
MOST_FIELDS = 1000
# Why there is no number, beside the reasons of ``result_rules``.
TOO_MANY_FIELDS = f"more than {PRACTICAL} times the fields of now"
NO_PRECISION = "no precision rule for the mean"
FEW_IN_WELLS = f"fewer than {MIN_FIELDS} fields in every well"
TOO_FEW_REPEATS = f"at least {MIN_REPEATS} repeats are needed"
REPEATS_VARY = "the repeats vary too much"


class PreciseWells(NamedTuple):
    """The wells of one feature: how many could be ``judged``, how many have a precise mean
    (``met``), how many need more than ``MOST_FIELDS`` (``beyond``), and the fields in all of the
    one that needs most (``most``): NaN when none needs more, ``inf`` with a well beyond."""

    judged: int
    met: int
    beyond: int
    most: float


def precise_wells(rows: pd.DataFrame) -> PreciseWells:
    """The wells of one feature, its ``rows`` of ``precision_now``."""
    judged = rows[rows["error"].notna() & (rows["filled"] >= MIN_FIELDS)]
    needs = judged["needs"]
    beyond = int(np.isinf(needs).sum())
    return PreciseWells(len(judged), int(needs.isna().sum()), beyond, float(needs.max()))


def _need(about: str, feature: str = "", **numbers: Any) -> dict[str, Any]:
    """One row; what it is not about stays NaN (counts: 0)."""
    empty = dict.fromkeys(
        (
            "limit",
            "fields_per_well",
            "fields_per_condition",
            "repeats",
            "have_fields",
            "have_repeats",
        ),
        np.nan,
    )
    counts = {"now": 0, "results": 0, "of": 0, "reason": ""}
    return {"about": about, "feature": feature, **empty, **counts, **numbers}


def _stable(about: str, table: pd.DataFrame, limits: pd.Series) -> dict[str, Any]:
    """The fields in each well with which every result moves by its limit or less, among those
    that at most ``PRACTICAL`` times the fields of now can settle."""
    judged = table[table["imaged"] != rules.NOT_JUDGED]
    if not len(judged):
        return _need(about, of=len(table), reason=_first_reason(table))
    columns = judged[["fields_per_well", "moves_by_expected"]].assign(limit=limits[judged.index])
    fields = pd.Series([rules.fields_for(*row) for row in columns.to_numpy(float)], judged.index)
    within = fields[fields <= PRACTICAL * judged["fields_per_well"]]
    have = float(judged["fields_per_well"].mean())
    if not len(within):
        return _need(about, have_fields=have, of=len(judged), reason=TOO_MANY_FIELDS)
    # Never fewer than the report can judge: MIN_FIELDS for a condition in each repeat.
    least = np.ceil(MIN_FIELDS / max(int(judged["wells"].min()), 1))
    needed = max(float(within.max()), float(least))
    now = int((judged["moves_by_expected"] <= columns["limit"]).sum())
    counts = {"now": now, "results": len(within), "of": len(judged)}
    return _need(about, fields_per_well=needed, have_fields=have, **counts)


def _first_reason(table: pd.DataFrame) -> str:
    """Why no result of ``table`` can be judged: the reason most of them have."""
    return str(table["imaged_reason"].mode().iloc[0])


def _precise(precision: pd.DataFrame | None, readout: str) -> dict[str, Any]:
    """The fields in the well that needs most for a precise mean of the readout; ``inf`` when
    that well needs more than ``MOST_FIELDS``."""
    mine = None if precision is None else precision[precision["feature"] == readout]
    if mine is None or not len(mine):
        return _need(MEANS, reason=NO_PRECISION)
    wells, have = precise_wells(mine), float(mine["fields"].mean())
    held: dict[str, Any] = {
        "limit": float(mine["target"].iloc[0]),
        "have_fields": have,
        "of": len(mine),
    }
    if not wells.judged:
        return _need(MEANS, readout, reason=FEW_IN_WELLS, **held)
    most = float(mine["fields"].max()) if np.isnan(wells.most) else wells.most
    held |= {"now": wells.met, "results": wells.judged - wells.beyond}
    return _need(MEANS, readout, fields_per_well=most, **held)


def _more_repeats(table: pd.DataFrame) -> list[dict[str, Any]]:
    """How many differences are reproducible with more repeats: those of now and those whose
    plan asks for no more (``repeat_plan``), a row for each number planned for."""
    have = int(table["repeats"].max())
    if not have:
        return [_need(REPRODUCIBLE, of=len(table), reason=_first_reason(table))]
    now = int((table["result"] == rules.REPRODUCIBLE).sum())
    held = {"have_repeats": have, "of": len(table)}
    if have < MIN_REPEATS:
        return [_need(REPRODUCIBLE, repeats=MIN_REPEATS, reason=TOO_FEW_REPEATS, **held)]
    wanted = table[table["advice"].str.contains(rules.MORE_REPEATS, regex=False)]
    needed = wanted["repeats_needed"].dropna()
    left = table[table["result"].ne(rules.REPRODUCIBLE) & table["advice"].ne(rules.ONE_VALUE)]
    if len(left) and left["repeats_needed"].isna().all():
        whole = left["kind"].ne("feature").all()
        why = rules.NO_PLAN if whole else _first_reason(left) or REPEATS_VARY
        return [_need(REPRODUCIBLE, reason=why, now=now, results=now, **held)]
    rows = []
    for repeats in sorted({min(have * times, MOST_PLANNED) for times in TIMES}):
        if repeats > have:
            more = now + int((needed <= repeats).sum())
            rows.append(_need(REPRODUCIBLE, repeats=repeats, now=now, results=more, **held))
    return rows or [_need(REPRODUCIBLE, now=now, results=now, **held)]


def experiment_needs(
    table: pd.DataFrame,
    precision: pd.DataFrame | None,
    readout: str | None,
    imaged: float,
    in_fields: bool,
) -> pd.DataFrame:
    """A row for each aim (``ResultAnswers.needs``) from the ``table`` of the answers and the
    ``precision`` of the means now; ``imaged``: the fewest fields of a condition; ``in_fields``:
    fields were recorded, else only the repeats can have an answer."""
    rows = []
    if len(table):
        fine = pd.Series(rules.FINE_SD, table.index)
        rows.append(_stable(NOW, table, table["stable_limit"]))
        rows.append(_stable(SMALLER, table, fine))
    if readout is not None:
        rows.append(_precise(precision, readout))
    if len(table):
        rows += _more_repeats(table)
    detect = fovs_to_detect(rules.RARE_SHARE, rules.RARE_CHANCE, rules.RARE_FIELDS)
    rows.append(_need(RARE, fields_per_condition=detect, have_fields=imaged))
    if not in_fields:
        rows = [
            row
            if row["about"] == REPRODUCIBLE
            else _need(row["about"], row["feature"], reason=rules.SINGLE_VALUES)
            for row in rows
        ]
    return pd.DataFrame(rows)


__all__ = ["experiment_needs", "precise_wells"]
