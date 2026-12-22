"""The words of a table whose rows are independent units, with no field of view (private).

``workflows.measurements`` declares such a table by naming ``MEASUREMENT_COLUMN`` as its field
column: each row (a mouse, a well, a sample) is its own sampling unit. The figures then say
"the mice" where a microscopy figure says "whole fields", and "measured" where it says
"imaged". A table with any other field column keeps the microscopy words, unchanged.
"""

from __future__ import annotations

from typing import Any

from ._observation_units import observation_words

MEASUREMENT_COLUMN = "measurement_id"

# In order: the longer phrases first.
_PLAIN = (
    ("biological repeats with all their fields", "repeats with all their {units}"),
    ("whole fields", "the {units}"),
    ("the repeats that imaged both", "the repeats that hold both"),
    ("in every repeat that imaged both", "in every repeat that holds both"),
    ("in every repeat imaged both", "in every repeat that holds both"),
    ("repeats imaged both", "repeats hold both"),
    ("were imaged in", "were measured in"),
    ("biological repeat", "repeat"),
)

# The matrix of a table whose rows are the replicates: one panel, since no repeat pairs them.
REPLICATE_TITLE = "d · randomization test: each {unit} an independent replicate"
REPLICATE_NOTE = (
    "Every pair of conditions, each {unit} counted as one independent replicate, as declared; "
    "the row and the column of the control answer the question, the other squares describe. "
    "Lower left: Cohen's d, the row's condition minus the column's (blue lower, red higher, "
    "full colour at |d| ≥ 2). Upper right: the randomization test on d (the condition labels "
    "shuffled over the {units}), adjusted over the pairs of this figure (Benjamini-Hochberg; "
    "green at ≤ 0.05, darker the smaller); the tests table adjusts over every feature and "
    "condition, so its values differ. –: not tested (fewer than 2 {units} of a condition, or "
    "one value everywhere). ?: numerically unresolved, no p; counted in the adjustment as a "
    "test that rejects nothing."
)


def row_units(data: Any) -> tuple[str, str] | None:
    """The unit in words, singular and plural, when each row of the validated ``data`` is its
    own sampling unit; ``None`` for a table with fields of view."""
    return observation_words(data) if data.fov_col == MEASUREMENT_COLUMN else None


def plain(text: str, units: str | None) -> str:
    """``text`` in the words of a table without fields of view, whose rows are ``units``;
    unchanged when ``units`` is ``None``."""
    if units is None:
        return text
    for microscopy, general in _PLAIN:
        text = text.replace(microscopy, general.format(units=units))
    return text


__all__ = [
    "MEASUREMENT_COLUMN",
    "REPLICATE_NOTE",
    "REPLICATE_TITLE",
    "plain",
    "row_units",
]
