"""The words of "Planning the next experiment" (``repeat_plan``), part of “Do the conditions
differ?”.

At the design the user ran: per condition, the repeats a paired test needs
with the fields per repeat as now and twice as many, then the fields a side each repeat needs to
resolve the difference on its own. When every field holds one observation, the advice says cells
(the unit), not fields. With one repeat, one sentence says the variation between repeats needs a
second repeat. None of it is a caution: it is advice. It names no limiting factor (owner,
2026-10-02): whether the repeats differ more than their sampling error is not something 3 repeats
can tell (docs/advanced/optimise/optimise.md, P10).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._caveats import assumption
from .._control import versus
from .._single_values import SINGLE_VALUES
from .._style import table, wrap
from .._wording import change, count, listing
from ..schema import observation_words, unit_plural
from ._few_observations import few_in_plan
from ._fields_text import fields_within_reach, rounded_fields, wells_a_side
from ._text_bank import section
from .contrast_sampling import LESS_OFTEN, MORE_WELLS, PRACTICAL, WELLS_DIFFER, units_said
from .repeat_plan import MAX_REPEATS

TEXT = section("tests").plan


def field_words(contrast: Any) -> tuple[str, str]:
    """``(field, fields)``, or the observation unit's words when every field holds one
    observation (a field is then one cell, and advice in fields would read as images)."""
    table = getattr(contrast, "table", pd.DataFrame())
    unit = contrast.settings.get("observation_unit") or "observation"
    single = (
        len(table) > 0
        and {"fields", "observations", "control_fields", "control_observations"} <= set(table)
        and (table["fields"] == table["observations"]).all()
        and (table["control_fields"] == table["control_observations"]).all()
    )
    return (unit, unit_plural(unit)) if single else ("field", "fields")


def _plan(contrast: Any) -> pd.DataFrame:
    return getattr(contrast, "plan", pd.DataFrame())


def _repeats_cell(value: float) -> str:
    if pd.isna(value):
        return "–"
    return f"more than {MAX_REPEATS}" if np.isinf(value) else str(int(value))


def _fields_cell(
    value: float,
    power_value: float,
    fields: str = "fields",
    wells: bool = False,
    reach: float = np.inf,
) -> str:
    """The fields a side that show the difference in 1 experiment of 2, and in 4 of 5; no
    number beyond ``reach``."""
    beyond = f"more than {PRACTICAL} times the {fields}"
    if pd.isna(value):
        return "–"
    if np.isinf(value) and wells:
        # The wells differ too much to tell (owner, 25 December 2026).
        return MORE_WELLS
    if np.isinf(value):
        return beyond
    if np.isinf(power_value):
        most = MORE_WELLS
    else:
        most = beyond if power_value > reach else str(rounded_fields(power_value))
    return f"about {rounded_fields(value)} ({most})"


def _own(contrast: Any, row: dict[str, Any]) -> pd.DataFrame:
    """The comparisons of the plan's condition, one per repeat."""
    table = getattr(contrast, "table", pd.DataFrame())
    if not {"condition", "control_condition"} <= set(table):
        return pd.DataFrame()
    mine = (table["condition"] == row["condition"]) & (
        table["control_condition"] == row["control_condition"]
    )
    return table[mine]


def _between_wells(own: pd.DataFrame) -> bool:
    """Whether some repeat of ``own`` is one more fields will not resolve, the wells differing
    more than the difference (``contrast_sampling``)."""
    if "between_wells" not in own:
        return False
    return bool(own["between_wells"].fillna(False).astype(bool).any())


def change_cell(row: Any) -> str:
    """The change the plan powers, as the paired t-test sees it (``_wording.change``): a fold
    change of the means, else the difference of the means; ``–`` for a plan on Cohen's d."""
    if row.get("planned_on") not in ("log ratio", "difference"):
        return "–"
    return change(
        row.get("change", np.nan), "normalised" if row["planned_on"] == "log ratio" else "raw"
    )


def plan_parts(contrast: Any, indent: int = 2, full: bool = False) -> tuple[list[str], list[str]]:
    """The plan in a sentence and a table, and its notes (none of them a caution); nothing with
    one value per condition and repeat, whose repeats needed are in ``ResultAnswers``."""
    plan = _plan(contrast)
    if plan.empty or contrast.settings.get(SINGLE_VALUES):
        return [], []
    _, fields = field_words(contrast)
    few = few_in_plan(contrast)
    lines = [
        _plan_head(contrast, plan, fields, indent),
        _plan_table(contrast, plan, fields, indent + 2, full),
        *_unplanned(plan, fields, indent),
        *([wrap(few, indent, hang=indent + 2)] if few else []),
    ]
    return lines, _plan_notes(contrast, fields, full)


def _plan_head(contrast: Any, plan: pd.DataFrame, fields: str, indent: int) -> str:
    """The sentence above the plan's table: what is planned, at which power."""
    feature = contrast.settings.get("feature", "the readout")
    held = sorted({int(n) for n in plan["repeats"]})
    # Each condition's own repeats: "each of 3 repeats", "the one repeat", or "each repeat".
    each = f"each of {count(held[0], 'repeat')}" if len(held) == 1 else "each repeat"
    each = "the one repeat" if held == [1] else each
    text = TEXT["head"].format(feature=feature, fields=fields, each=each)
    return wrap(text, indent, hang=indent + 2)


def _plan_table(contrast: Any, plan: pd.DataFrame, fields: str, indent: int, full: bool) -> str:
    """The plan's table, one row per condition; the full form adds the mean d of each repeat."""
    words = observation_words(contrast.settings)[1]
    rows = []
    for row in plan.to_dict("records"):
        own = _own(contrast, row)
        rows.append(
            [
                versus(row["condition"], row["control_condition"]),
                change_cell(row),
                *(["–" if pd.isna(row["d_mean"]) else f"{row['d_mean']:+.2f}"] if full else []),
                _repeats_cell(row["repeats_needed"]),
                _repeats_cell(row["repeats_needed_twice_fields"]),
                _fields_cell(
                    row["fields_per_repeat"],
                    row["power_fields_per_repeat"],
                    fields,
                    _between_wells(own),
                    fields_within_reach(own).max() if len(own) else np.inf,
                ),
            ]
        )
    # Two or more wells a side show too little of the variation between wells.
    several = wells_a_side(getattr(contrast, "table", pd.DataFrame())) > 1
    less = units_said(f", {LESS_OFTEN}", contrast) if several else ""
    columns = [
        "condition",
        "change across repeats",
        *([f"mean of the d of each repeat ({words})"] if full else []),
        "repeats needed",
        f"with twice the {fields}",
        f"{fields} a side per repeat, for 1 experiment of 2 (4 of 5{less})",
    ]
    return table(rows, columns, indent=indent)


def _unplanned(plan: pd.DataFrame, fields: str, indent: int) -> list[str]:
    """The conditions whose variation between repeats is not estimated, and those imaged in
    one biological repeat (empty without)."""
    single = plan["status"].str.startswith("one biological repeat")
    # Imaged in several repeats, but fewer than two with an interval of d (``repeat_plan``).
    unestimated = (plan["status"] != "ok") & ~single
    lines = []
    for key, rows in (("not estimated", plan[unestimated]), ("one repeat", plan[single])):
        if len(rows):
            was, named = "was" if len(rows) == 1 else "were", listing(rows["condition"], 3)
            text = TEXT[key].format(conditions=named, fields=fields, was=was)
            lines.append(wrap(text, indent, hang=indent + 2))
    return lines


def _planned_change(plan: pd.DataFrame) -> str:
    """What the plan powers, in words, as its rows say (``planned_on``): the fold changes, the
    differences of the means, or Cohen's d where a condition has neither (#565)."""
    on = plan["planned_on"].fillna("d")
    words = [TEXT["change"][kind] for kind in ("log ratio", "difference") if on.eq(kind).any()]
    on_d = plan.loc[on.eq("d") & plan["status"].eq("ok"), "condition"]
    if len(on_d):
        words.append(TEXT["change"]["d"].format(conditions=listing(on_d, 3)))
    return "; ".join(words) or "each repeat's change"


def _plan_notes(contrast: Any, fields: str, full: bool) -> list[str]:
    """The plan's assumptions; the full form adds how the fields are projected and the most
    repeats searched."""
    notes = ["repeats needed"]
    if full:  # without wells recorded, nothing is said of them (audit 8B)
        wells = contrast.settings.get("unit")
        notes += ["fields needed, wells", "most repeats"] if wells else ["fields needed"]
    said = {"change": _planned_change(contrast.plan), "fields": fields}
    said |= {"differ": WELLS_DIFFER, "more": MORE_WELLS}
    return [assumption(TEXT[note].format(**said)) for note in notes]


__all__ = ["change_cell", "field_words", "plan_parts"]
