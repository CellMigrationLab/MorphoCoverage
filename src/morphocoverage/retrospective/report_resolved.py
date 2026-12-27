"""“Did I image enough?” with a control: do the fields acquired resolve the difference from the
control?

When a control is declared and other conditions are compared with it, "Did I
sample enough?" first asks what the experiment was built for: whether, in each
repeat, the fields acquired pin down the difference from the control
(``sampling_unit.contrast_sampling``, computed with the condition contrast).
The precision of each group's own mean (the stopping rules) follows as a
secondary line.

- ``resolved_headline``: the "In short" words and status: ✅ when every comparison has its
  answer from the interval: the difference is shown, or any difference is small (``small``;
  owner, 26 December 2026); ⚠️ when any is not settled (owner, 2026-10-01): more fields would
  resolve it (the advice says how many a side) or more than a practical number would
  (``beyond``), the wells differ too much to tell (more wells of the repeat would; owner, 25
  December 2026), or there are too few fields for an interval.
- ``resolved_parts``: the short section: one sentence, the contrasts not
  resolved in a table (all contrasts when there are few), and the notes.
- ``resolved_full``: every contrast with its interval.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._caveats import assumption, caveat_lines
from .._control import versus
from .._rule_tallies import answering_first, several_per_field
from .._style import SINGLE_LEVEL, Status, low_to_high, table, wrap
from .._wording import count, percent, technical_words, well_words
from ..metadata import REPEAT_COLUMN
from ..sampling_unit._fields_text import RANGE_NOTE, fields_needed, fields_sentence, fields_short
from ..sampling_unit.contrast_sampling import (
    LEVEL,
    MIN_FIELDS,
    MORE_WELLS,
    MORE_WELLS_HERE,
    PRACTICAL,
    REPEATS_ANSWER,
    SMALL_D,
    WELLS_DIFFER,
    units_said,
)
from ..sampling_unit.repeat_plan_text import field_words
from ..schema import observation_words
from ..sufficiency_short import met_where

# Contrasts listed in full in the short form; beyond, only those not resolved.
SHORT_ROWS = 8


def _table(contrast: Any) -> pd.DataFrame:
    """Every comparison with the control of its repeat (fields on both sides), those without
    an interval (too few fields) included, so they stay in the count (#252)."""
    table_ = getattr(contrast, "table", pd.DataFrame())
    if table_.empty or "d_low" not in table_:
        return pd.DataFrame()
    if {"fields", "control_fields"} <= set(table_):
        return table_[(table_["fields"] > 0) & (table_["control_fields"] > 0)]
    return table_


def has_resolution(contrast: Any) -> bool:
    """Whether “Did I image enough?” can answer from the contrast (some interval was computed)."""
    rows = _table(contrast) if contrast is not None else pd.DataFrame()
    return not rows.empty and bool(rows["d_low"].notna().any())


def between_wells(rows: pd.DataFrame) -> pd.Series:
    """Whether each comparison is one more fields will not resolve: the part of its interval
    between wells alone is as wide as the difference (``contrast_sampling``; False in a table
    from before the column)."""
    if "between_wells" not in rows:
        return pd.Series(False, index=rows.index)
    return rows["between_wells"].fillna(False).astype(bool)


# What an interval inside ``-SMALL_D`` to ``SMALL_D`` says: an answer, as "shown" is one (owner,
# 26 December 2026).
SMALL = f"any difference is small (below {SMALL_D:g} SD)"


def small_and_beyond(rows: pd.DataFrame) -> tuple[int, int]:
    """How many comparisons leave room for a small difference only, and how many are not
    settled and need more than ``PRACTICAL`` times the fields."""
    if not len(rows):
        return 0, 0
    return int(rows["small"].sum()), int(rows["beyond"].sum())


def not_settled(fields: str) -> str:
    """What the comparisons ``beyond`` would need."""
    return f"more than {PRACTICAL} times the {fields} would be needed"


def assessable(rows: pd.DataFrame) -> pd.Series:
    """Whether each comparison's "shown" is assessable: an interval and ``MIN_FIELDS`` fields
    a side (audit 10, owner, 2026-10-06; a table from before the column: an interval)."""
    has = rows["d_low"].notna()
    if "assessable" not in rows:
        return has
    return has & rows["assessable"].fillna(False).astype(bool)


def _needing(rows: pd.DataFrame) -> pd.DataFrame:
    """The comparisons with an interval that more fields would resolve."""
    open_ = ~rows["resolved"] & ~rows["small"] & ~rows["beyond"] & ~between_wells(rows)
    return rows[open_ & assessable(rows)]


def _unassessed(rows: pd.DataFrame) -> int:
    """How many comparisons are not assessable (fewer than ``MIN_FIELDS`` fields a side)."""
    return int((~assessable(rows)).sum())


def unassessed_reason(rows: pd.DataFrame, fields: str) -> str:
    """Why comparisons of ``rows`` are not assessable: too few fields a side or, when enough
    were acquired in each of them, too few holding a value of the feature, or no variation."""
    sides = ["fields", "control_fields"]
    if not len(rows) or not set(sides) <= set(rows):
        return _reason([], fields)
    return _reason(rows.loc[~assessable(rows), sides].min(axis=1).tolist(), fields)


def _reason(acquired: list[float], fields: str) -> str:
    """``unassessed_reason`` from the fields ``acquired`` on the smaller side of each
    comparison that is not assessable."""
    if acquired and all(n >= MIN_FIELDS for n in acquired):
        return f"too few {fields} with a value, or no variation"
    return f"fewer than {MIN_FIELDS} {fields} a side"


def resolved_headline(contrast: Any) -> tuple[Status, str]:
    """The headline and status of “Did I image enough?” from the contrast (see the module)."""
    rows = _table(contrast)
    resolved = int(rows["resolved"].sum())
    needing = _needing(rows)
    small, beyond = small_and_beyond(rows)
    wells = int(between_wells(rows).sum())
    _, fields_word = field_words(contrast)
    # Compared over the whole table (no repeat column, or repeats that could not be paired).
    whole = contrast.settings.get("repeat_col") is None
    within = "over the whole table" if whole else "within single repeats"
    text = f"to compare with the control, {within}: shown in {resolved} of " + count(
        len(rows), "comparison"
    )
    if small:
        text += f"; in {small}, {SMALL}"
    if len(needing):
        text += f"; {len(needing)} not settled: {fields_sentence(needing, fields_word)}"
    if beyond:
        text += f"; {beyond} not settled: {not_settled(fields_word)}"
    if wells:
        text += f"; in {wells} {WELLS_DIFFER}: {MORE_WELLS} would help"
    if _unassessed(rows):
        text += f"; {_unassessed(rows)} not assessable ({unassessed_reason(rows, fields_word)})"
    # The marker says what was found: every comparison answered is enough, any other partly or
    # not yet (owner, 2026-10-01).
    status = Status.OK if resolved + small == len(rows) else Status.CAUTION
    return status, units_said(text, contrast)


def _name(row: dict[str, Any]) -> str:
    name = versus(row["condition"], row["control_condition"])
    repeat = row.get(REPEAT_COLUMN)
    # CellPatcher's "single" names a folder level the data did not have: no repeat to name.
    if repeat is None or pd.isna(repeat) or str(repeat) == SINGLE_LEVEL:
        return name
    return f"{name}, repeat {repeat}"


# In place of the fields a difference would need, for a feature no test makes a candidate (audit
# 10, owner, 2026-10-06, C25): the summary, the table and each feature's tab say the same.
NOT_PROJECTED = "not projected (no candidate difference)"


def _answer(
    row: dict[str, Any], fields: str = "fields", imaged: str = "fields", project: bool = True
) -> str:
    """The answer of one comparison; ``imaged``: the units it holds for (``held_in``);
    ``project=False``: the fields it would need are ``NOT_PROJECTED``."""
    if pd.isna(row["d_low"]) or not row.get("assessable", True):
        return f"not assessable: {_reason([min(row['fields'], row['control_fields'])], fields)}"
    if row["resolved"]:
        return f"yes, in these {imaged}"
    if row["small"]:
        return f"yes: in these {imaged} {SMALL}"
    if row["beyond"]:
        return f"not settled: {not_settled(fields)}"
    flag = row.get("between_wells", False)
    if pd.notna(flag) and bool(flag):
        return f"not settled, {WELLS_DIFFER}: {MORE_WELLS_HERE} would help"
    if not project:
        return f"not settled: {NOT_PROJECTED}"
    return f"not settled: {fields_short(fields_needed(pd.DataFrame([row])), fields)}"


def _interval(row: dict[str, Any]) -> str:
    # Not assessable: d alone, its interval kept for the plan only (audit 10).
    if pd.isna(row["d_low"]) or not row.get("assessable", True):
        return "no interval" if pd.isna(row["d_objects"]) else f"{row['d_objects']:+.2f}"
    interval = low_to_high(format(row["d_low"], "+.2f"), format(row["d_high"], "+.2f"))
    return f"{row['d_objects']:+.2f} ({interval})"


def held_in(contrast: Any) -> str:
    """What "shown" holds for, in lab words: the wells imaged (the repeat folders of an unpaired
    table), or the fields when no well is recorded."""
    unit = contrast.settings.get("unit")
    return well_words(unit)[1] if unit else field_words(contrast)[1]


def other_wells(contrast: Any) -> str:
    """What "shown" does not say, once under the table (owner, 25 December 2026)."""
    units = held_in(contrast)
    if not contrast.settings.get("unit"):
        return (
            "Other wells of the same conditions may differ; no well is recorded, so this cannot be "
            "judged."
        )
    return (
        f"Other {units} of the same conditions may differ; with 1 or 2 {units} a side this "
        "cannot be judged."
    )


def _rows(rows: pd.DataFrame, fields: str, imaged: str, project: bool = True) -> list[list[str]]:
    return [
        [
            _name(row),
            f"{int(row['fields'])} vs {int(row['control_fields'])}",
            _interval(row),
            _answer(row, fields, imaged, project),
        ]
        for row in rows.to_dict("records")
    ]


def _columns(contrast: Any) -> list[str]:
    words = observation_words(contrast.settings)[1]
    _, fields = field_words(contrast)
    return [
        "comparison",
        f"{fields} (condition vs control)",
        # d is computed on the observations, whatever the first column counts (fields).
        f"d on {words} ({percent(LEVEL)} interval)",
        "enough?" if contrast.settings.get("repeat_col") is None else "enough in this repeat?",
    ]


def _intervals(contrast: Any) -> set[str]:
    """The kinds of interval of the comparisons: ``bootstrap`` and ``noncentral t`` (one
    observation per field and one well a side; ``contrast_sampling``)."""
    rows = getattr(contrast, "table", pd.DataFrame())
    if "interval" not in rows:
        return {"bootstrap"}
    return {str(k) for k in rows["interval"].dropna() if k} or {"bootstrap"}


def _notes(contrast: Any) -> list[str]:
    _, fields = field_words(contrast)
    # Below MIN_FIELDS a side, "shown" is not assessable (audit 10, owner, 2026-10-06).
    few = f"With fewer than {MIN_FIELDS} {fields} a side, not assessable."
    beyond = (
        f"When the interval lies between −{SMALL_D:g} and +{SMALL_D:g}, any difference is small: "
        "that is an answer too. Any other interval that holds 0 is not settled: every "
        f"difference inside it is possible. Beyond {PRACTICAL} times the {fields} acquired no "
        "number is given."
    )
    kinds = _intervals(contrast)
    exact = (
        "exact from the noncentral t distribution, each field holding one observation and "
        "each side one well; it takes the fields as sampled independently of each other"
    )
    if kinds == {"noncentral t"}:
        return [
            assumption(
                f"Shown: the {percent(LEVEL)} interval of d, {exact}, excludes 0. {few} The "
                f"{fields} a side it would take are projected from it, narrowing as "
                f"1/sqrt({fields}). {beyond}"
            )
        ]
    also = (
        " Where each field holds one observation and each side one well, the interval is "
        "exact, from the noncentral t distribution."
        if "noncentral t" in kinds
        else ""
    )
    if not contrast.settings.get("unit"):  # no technical repeat: the fields alone (audit 8B)
        return [
            assumption(
                f"Shown: the {percent(LEVEL)} interval of d, from resampling the {fields} as "
                f"acquired, empty fields included, widened for few fields, excludes 0.{also} "
                f"{few} The {fields} a side it would take are projected from it, "
                f"narrowing as 1/sqrt({fields}). {RANGE_NOTE} {beyond}"
            )
        ]
    unit = contrast.settings.get("unit")
    wells = well_words(unit)[1]
    said = assumption(
        f"Shown: the {percent(LEVEL)} interval of d, from resampling the "
        f"{technical_words(unit)[1]} "
        f"and their fields as acquired, empty fields included, widened for few fields, "
        f"excludes 0.{also} {few} The {fields} a side it would take are projected from the part "
        f"of the interval within {wells}, narrowing as 1/sqrt({fields}); the part between "
        f"{wells} does not shrink with more {fields}, and when it alone is as wide as the "
        f"difference, {WELLS_DIFFER}: "
        f"{MORE_WELLS} would help. {REPEATS_ANSWER} {RANGE_NOTE} {beyond}"
    )
    return [units_said(said, contrast)]


def _asked(contrast: Any) -> str:
    """What the table asks, and against which control: within each repeat, or over the
    whole table (no repeat column, or repeats that could not be paired)."""
    feature = contrast.settings["feature"]
    if contrast.settings.get("repeat_col") is None:
        return (
            "Over the whole table, does the difference from the control show? "
            f"{feature}, each condition against the control"
        )
    return (
        "Within each repeat, does the difference from the control show? "
        f"{feature}, each condition against the control of the same repeat"
    )


def resolved_parts(
    contrast: Any,
    indent: int = 2,
    *,
    every: bool = False,
    where: bool = True,
    project: bool = True,
) -> tuple[list[str], list[str]]:
    """The short form: a sentence, a table, and the notes (see the module); ``every`` lists
    every comparison, and ``where=False`` leaves out that the full report has them all (the
    HTML page says so once, in its help); ``project`` as for ``_answer``."""
    rows = _table(contrast)
    lines = [wrap(f"{_asked(contrast)}:", indent, hang=indent + 2)]
    shown = rows if every or len(rows) <= SHORT_ROWS else rows[~rows["resolved"]]
    if len(shown):
        body = table(
            _rows(shown, field_words(contrast)[1], held_in(contrast), project),
            _columns(contrast),
            indent=indent + 2,
        )
        lines.append(units_said(body, contrast))
    if len(shown) < len(rows):
        hidden = len(rows) - len(shown)
        full = " (every one in the full report)" if where else ""
        lines.append(
            wrap(
                f"The other {count(hidden, 'comparison')} show it{full}.",
                indent,
                hang=indent + 2,
            )
        )
    return lines, _notes(contrast)


def resolved_full(contrast: Any, notes: bool = True, project: bool = True) -> str:
    """Every contrast with its interval and answer (``project`` as for ``_answer``), then the
    notes (``notes``)."""
    rows = _table(contrast)
    head = (
        f"{_asked(contrast)}, {percent(LEVEL)} interval of d from the fields resampled as acquired:"
    )
    said_of = _rows(rows, field_words(contrast)[1], held_in(contrast), project)
    body = table(said_of, _columns(contrast), indent=2)
    body = units_said(body, contrast)
    # ``notes=False``: a report of several features says them once (audit 10, A22).
    said = [f"  {n}" for n in _notes(contrast)] if notes else []
    return "\n".join([wrap(head, 0, hang=2), body, *said])


def resolved_notes(contrast: Any) -> list[str]:
    """The notes ``resolved_full`` ends with, wrapped as an "Assumptions:" block."""
    return caveat_lines(_notes(contrast), indent=2, detail="full")


def precision_words(sufficiency: Any, tallies: list[dict[str, Any]], word: str) -> str | None:
    """The precision of each mean, as a secondary line: the tally of the rule that answers
    (``answering_first``), the rule named (the workflows add "default" when it is theirs,
    ``_enough_features``)."""
    if not (rules := answering_first(tallies, several_per_field(sufficiency))):
        return None
    first = rules[0]
    met = met_where(first, word).removeprefix("was ")
    return (
        f"each {word}'s own mean by the {first['label']}: {met}, a "
        "different goal from the comparison"
    )


__all__ = [
    "NOT_PROJECTED",
    "SHORT_ROWS",
    "SMALL",
    "between_wells",
    "has_resolution",
    "not_settled",
    "other_wells",
    "precision_words",
    "resolved_full",
    "resolved_headline",
    "resolved_notes",
    "resolved_parts",
    "small_and_beyond",
    "unassessed_reason",
]
