"""A table without a condition or biological-repeat column: one level, ``single`` (decision 82).

MorphoCoverage treats a missing level as morphobricks-preprocessing treats a missing folder
level (its ``docs/contract.md``, "Folders named ``single``"): a level with one member takes the
value ``single`` (``_style.SINGLE_LEVEL``, the same literal as
``morphobricks_normalization.records.SINGLE``; MorphoCoverage does not depend on that package).

- ``missing_levels``: the levels neither table has a column for.
- ``with_single_levels``: the tables with each missing level written as ``single`` (and, for the
  biological repeat, its ``repeat_group`` as ``single`` when neither table has one), so the
  report reads one condition, or one repeat, as it reads a table that holds one. The report
  (``workflows.retrospective.report``, through ``single_levels``, which also gives what its
  settings record) and its page (``html_report``) read the tables through it; nothing else
  writes the value. A column that holds ``single`` as a label is a label like
  any other.
- ``ask_line`` and ``assumed_line``: what the data check asks (name the column, or accept one
  condition and one repeat) and what the report says it assumed.

Nothing is compared on the value: one condition leaves nothing to compare, and one repeat
leaves the t test across repeats without its replicates; both are skipped with their reason
by the analyses, as for a table that holds one condition or one repeat.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from ._style import SINGLE_LEVEL
from .metadata import CONDITION_COLUMN, CONDITION_ID_COLUMN, REPEAT_COLUMN, REPEAT_GROUP_COLUMN

# The levels written as ``single`` when absent, each with its words and the setting that names
# its column in the entry's settings (``[table.columns]``).
LEVELS = {
    CONDITION_COLUMN: ("condition", "conditions"),
    REPEAT_COLUMN: ("biological repeat", "biological repeats"),
}
# A level whose canonical ID column is there is not missing: its folder labels are, and the
# pairing refuses that (``condition_id_without_condition``, ``repeat_group_without_...``).
IDS = {CONDITION_COLUMN: CONDITION_ID_COLUMN, REPEAT_COLUMN: REPEAT_GROUP_COLUMN}


def missing_levels(objects: pd.DataFrame, fovs: pd.DataFrame | None) -> tuple[str, ...]:
    """The levels (``condition``, ``biological_repeat``) neither table has a column for, nor
    a column for the level's canonical ID (``condition_id``, ``repeat_group``: ``IDS``)."""
    tables = [t for t in (objects, fovs) if isinstance(t, pd.DataFrame)]
    held = {c for t in tables for c in t.columns}
    return tuple(level for level in LEVELS if level not in held and IDS[level] not in held)


def with_single_levels(
    objects: pd.DataFrame, fovs: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The tables with every missing level written as ``single`` in both (see the module);
    the tables as given when none is missing."""
    missing = missing_levels(objects, fovs)
    if not missing:
        return objects, fovs
    written = dict.fromkeys(missing, SINGLE_LEVEL)
    if REPEAT_COLUMN in missing:  # no repeat_group either (missing_levels)
        written[REPEAT_GROUP_COLUMN] = SINGLE_LEVEL  # its repeat group: the one repeat
    return _first(objects, written), None if fovs is None else _first(fovs, written)


def _first(table: pd.DataFrame, written: dict[str, str]) -> pd.DataFrame:
    """``table`` with the ``written`` columns first, in the layout's order (condition, then
    repeat), as the field key and the overview name them."""
    front = pd.DataFrame(written, index=table.index)
    return pd.concat([front, table], axis=1)


def single_levels(
    objects: pd.DataFrame, fovs: pd.DataFrame, declared: tuple[Any, Any] = (None, None)
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """The report's reading (``with_single_levels``) and what its settings record of it:
    ``{"single_levels": <the assumed lines>}``, or nothing without a missing level.

    ``declared`` is the Setup's ``(control, positive)``: one that names a missing level's
    column is refused before the level is written, as without this reading (``ValueError``,
    "control names columns absent from the FOV table"), never matched against ``single``."""
    missing = missing_levels(objects, fovs)
    for name, given in zip(("control", "positive"), declared, strict=True):
        selector = getattr(given, "selector", given)  # a PositiveControl's selector
        absent = [c for c in selector if c in missing] if isinstance(selector, Mapping) else []
        if absent:
            raise ValueError(f"{name} names columns absent from the FOV table: {absent}")
    said = assumed_text(missing)
    objects, fovs = with_single_levels(objects, fovs)
    return objects, fovs, {} if said is None else {"single_levels": said}


def assumed_line(level: str) -> str:
    """``No condition column: every row is one condition, 'single'.``"""
    word = LEVELS[level][0]
    return f"No {word} column: every row is one {word}, {SINGLE_LEVEL!r}."


def assumed_text(levels: tuple[str, ...]) -> str | None:
    """The lines of ``assumed_line`` in one text, ``None`` without a missing level."""
    return " ".join(assumed_line(level) for level in levels) or None


def ask_line(level: str) -> tuple[str, str, str]:
    """The data check's warning for a missing level: its title, where and the fix, which
    offers both answers (name the column, or accept one level, ``single``)."""
    word, words = LEVELS[level]
    then = (
        "nothing is compared"
        if level == CONDITION_COLUMN
        else "the t test across biological repeats is skipped"
    )
    return (
        f"No {word} column was found.",
        f"neither table has a {level!r} column.",
        (
            f"Name the column that holds the {words}: in the settings, [table.columns] "
            f'{level} = "<column>" (in Python, rename it {level!r}). Or accept one {word}: '
            f"every row is then one {word}, {SINGLE_LEVEL!r}, and {then}."
        ),
    )


__all__ = [
    "LEVELS",
    "ask_line",
    "assumed_line",
    "assumed_text",
    "missing_levels",
    "single_levels",
    "with_single_levels",
]
