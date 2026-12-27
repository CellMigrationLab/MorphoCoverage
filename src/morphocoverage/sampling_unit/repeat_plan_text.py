"""The words of "Planning the next experiment" (``repeat_plan``), part of question 9.

At the design the user ran: per condition, the repeats a paired test needs at the
report's correction, with the fields per repeat as now and twice as many, then the fields a
side each repeat needs to resolve the difference on its own. When every field holds one
observation, the advice says cells (the unit), not fields. With one repeat, one sentence
says the variation between repeats needs a second repeat. None of it is a caution: it is
advice. It names no limiting factor (owner, 2026-10-02): whether the repeats differ more
than their sampling error is not something 3 repeats can tell (docs/advanced/optimise/optimise.md,
P10).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._caveats import assumption
from .._control import versus
from .._single_values import SINGLE_VALUES
from .._style import table, wrap
from .._wording import change, count, folder_unit, listing, percent
from ..schema import observation_words, unit_plural
from ._few_observations import few_in_plan
from ._fields_text import rounded_fields, wells_a_side
from .contrast_sampling import (
    LESS_OFTEN,
    MIN_FIELDS,
    MORE_WELLS,
    PRACTICAL,
    WELLS_DIFFER,
    units_said,
)
from .repeat_plan import ALPHA, MAX_REPEATS, POWER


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
    several: bool = False,
) -> str:
    """The fields a side that show the difference in 1 experiment of 2, and in 4 of 5; never
    fewer than this report can judge (``MIN_FIELDS``), over the wells when there are ``several``."""
    if pd.isna(value):
        return "–"
    if np.isinf(value) and wells:
        # The wells differ too much to tell (owner, 25 December 2026).
        return MORE_WELLS
    if np.isinf(value):
        return f"more than {PRACTICAL} times the {fields}"
    if max(value, power_value) <= MIN_FIELDS:
        spread = ", spread over the wells" if several else ""
        return f"{MIN_FIELDS} (the fewest this report can judge){spread}"
    most = MORE_WELLS if np.isinf(power_value) else rounded_fields(power_value)
    if value < MIN_FIELDS:
        return f"{MIN_FIELDS}, the fewest this report can judge ({most})"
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


def _plan_cell(contrast: Any, row: dict[str, Any], fields: str) -> str:
    """``_fields_cell`` of a condition, only where its repeats go one way: more fields measure
    each repeat better, and would show both directions."""
    own = _own(contrast, row)
    value = row["fields_per_repeat"]
    signs = set(np.sign(own["d_objects"].dropna())) if "d_objects" in own else set()
    if pd.notna(value) and {-1.0, 1.0} <= signs:
        return f"direction differs between repeats: more {fields} will not help"
    several = (
        len(own) > 0 and wells_a_side(own) > 1 and not folder_unit(contrast.settings.get("unit"))
    )
    return _fields_cell(value, row["power_fields_per_repeat"], fields, _between_wells(own), several)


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
    one value per condition and repeat, from which no plan is made."""
    plan = _plan(contrast)
    if plan.empty or contrast.settings.get(SINGLE_VALUES):
        return [], []
    _, fields = field_words(contrast)
    few = few_in_plan(contrast)
    lines = [
        _plan_head(contrast, plan, fields, indent),
        _plan_table(contrast, plan, fields, indent + 2),
        *_unplanned(plan, fields, indent),
        *([wrap(few, indent, hang=indent + 2)] if few else []),
    ]
    return lines, _plan_notes(contrast, fields, full)


def _family(contrast: Any) -> str:
    """The conditions the plan corrects over, in words: those the test corrects over."""
    return (
        "declared experiment" if contrast.settings.get("declared_experiments") else "sub-experiment"
    )


def _plan_head(contrast: Any, plan: pd.DataFrame, fields: str, indent: int) -> str:
    """The sentence above the plan's table: what is planned, at which power and correction."""
    feature = contrast.settings.get("feature", "the readout")
    held = sorted({int(n) for n in plan["repeats"]})
    # Each condition's own repeats: "each of 3 repeats", "the one repeat", or "each repeat".
    each = (
        "the one repeat"
        if held == [1]
        else f"each of {count(held[0], 'repeat')}"
        if len(held) == 1
        else "each repeat"
    )
    return wrap(
        f"Planning the next experiment on {feature} (for a new experiment, if the "
        "difference and the variation seen here recur; not what the current result "
        "needs): the biological repeats a paired t-test on the repeat means needs for "
        f"{percent(POWER)} power, corrected over the conditions of its {_family(contrast)} "
        f"{_tested(plan, feature, contrast)}, with the "
        f"{fields} per repeat as now and with twice as many; then the {fields} a side "
        f"{each} needs to show the difference on its own:",
        indent,
        hang=indent + 2,
    )


def _together(plan: pd.DataFrame) -> bool:
    """Whether the plan also gives the repeats for every feature tested together."""
    return bool(plan["repeats_needed_all"].notna().any())


def _tested(plan: pd.DataFrame, feature: str, contrast: Any) -> str:
    """For what the repeats are enough: a follow-up on this feature alone, and beside it all
    the features of this report tested together, as its verdicts are."""
    if not _together(plan):
        return f"(a follow-up on {feature} alone)"
    features = int(contrast.settings["family_features"])
    return (
        f"when {feature} alone is tested, and when the {features} features are tested together "
        "as in this report"
    )


def _plan_table(contrast: Any, plan: pd.DataFrame, fields: str, indent: int) -> str:
    """The plan's table, one row per condition."""
    words = observation_words(contrast.settings)[1]
    together = _together(plan)
    rows = []
    for row in plan.to_dict("records"):
        rows.append(
            [
                versus(row["condition"], row["control_condition"]),
                change_cell(row),
                "–" if pd.isna(row["d_mean"]) else f"{row['d_mean']:+.2f}",
                _repeats_cell(row["repeats_needed"]),
                *([_repeats_cell(row["repeats_needed_all"])] if together else []),
                _repeats_cell(row["repeats_needed_twice_fields"]),
                _plan_cell(contrast, row, fields),
            ]
        )
    # Two or more wells a side show too little of the variation between wells.
    several = wells_a_side(getattr(contrast, "table", pd.DataFrame())) > 1
    less = units_said(f", {LESS_OFTEN}", contrast) if several else ""
    columns = [
        "condition",
        "change across repeats",
        f"mean d per repeat ({words})",
        "repeats needed, this feature alone" if together else "repeats needed",
        *([f"all {int(contrast.settings['family_features'])} features"] if together else []),
        f"with twice the {fields}",
        f"{fields} a side per repeat, for 1 experiment of 2 (4 of 5{less})",
    ]
    return table(rows, columns, indent=indent)


def _unplanned(plan: pd.DataFrame, fields: str, indent: int) -> list[str]:
    """The conditions whose variation between repeats is not estimated, and those imaged in
    one biological repeat (empty without)."""
    lines = []
    single = plan[plan["status"].str.startswith("one biological repeat")]
    # Imaged in several repeats, but fewer than two with an interval of d (``repeat_plan``).
    unestimated = plan[(plan["status"] != "ok") & ~plan.index.isin(single.index)]
    if len(unestimated):
        lines.append(
            wrap(
                f"{listing(list(unestimated['condition']), 3)}: fewer than two of the repeats "
                f"have two {fields} a side or more, so the variation between repeats is not "
                "estimated.",
                indent,
                hang=indent + 2,
            )
        )
    if len(single):
        lines.append(
            wrap(
                f"{listing(list(single['condition']), 3)} "
                f"{'was' if len(single) == 1 else 'were'} imaged in one biological repeat: a "
                "second repeat shows how much the difference varies between repeats.",
                indent,
                hang=indent + 2,
            )
        )
    return lines


def _planned_change(plan: pd.DataFrame) -> str:
    """What the plan powers, in words, as its rows say (``planned_on``): the fold changes, the
    differences of the means, or Cohen's d where a condition has neither (#565)."""
    on = plan["planned_on"].fillna("d")
    words = [
        text
        for kind, text in (
            (
                "log ratio",
                "each repeat's change (its mean over its control's, a fold change; "
                + "the table gives their geometric mean, as the verdict does)",
            ),
            (
                "difference",
                "each repeat's difference of its mean from its control's "
                + "(the table gives the mean of these differences, as the verdict does)",
            ),
        )
        if on.eq(kind).any()
    ]
    on_d = [str(c) for c in plan.loc[on.eq("d") & plan["status"].eq("ok"), "condition"]]
    if on_d:
        why = "the change or its sampling error being undefined"
        words.append(f"each repeat's Cohen's d for {listing(on_d, 3)}, {why}")
    return "; ".join(words) or "each repeat's change"


def _plan_notes(contrast: Any, fields: str, full: bool) -> list[str]:
    """The plan's assumptions; the full form adds how the fields are projected and the most
    repeats searched."""
    notes = [
        assumption(
            f"Repeats needed: for a paired t-test at p ≤ {ALPHA:g}/m, m the conditions of the "
            f"{_family(contrast)} (what Benjamini-Hochberg asks at most), on the values that test "
            f"compares: {_planned_change(contrast.plan)}, its spread "
            "between the repeats and its sampling error within one. All projected from the "
            "repeats here, so the plan is a guide."
        )
    ]
    if full and not contrast.settings.get("unit"):  # no wells recorded (audit 8B)
        notes.append(
            assumption(
                f"The {fields} a side per repeat are the most any repeat needs, projected from "
                "its interval of d (narrowing as 1/sqrt of the number)."
            )
        )
    elif full:
        notes.append(
            assumption(
                f"The {fields} a side per repeat are the most any repeat needs, projected from "
                "the part of its interval of d within wells (narrowing as 1/sqrt of the number); "
                f"the part between wells stays, and when it alone is as wide as the difference, "
                f"{WELLS_DIFFER}: {MORE_WELLS} would help."
            )
        )
        notes.append(
            assumption(
                f"Most repeats searched: {MAX_REPEATS}; per condition, its own experiment's m."
            )
        )
    return notes


__all__ = ["change_cell", "field_words", "plan_parts"]
