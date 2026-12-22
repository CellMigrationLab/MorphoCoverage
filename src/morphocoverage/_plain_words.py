"""The words of a table whose rows are independent units, with no field of view (private).

``workflows.measurements`` declares such a table by naming ``MEASUREMENT_COLUMN`` as its field
column: each row (a mouse, a well, a sample) is its own sampling unit. The figures then say
"the mice" where a microscopy figure says "whole fields", and "measured" where it says
"imaged". A table with any other field column keeps the microscopy words, unchanged.
"""

from __future__ import annotations

from typing import Any

from ._observation_units import OBJECT_LIKE_UNITS, observation_words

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

# The same matrix when the rows are cells, nuclei or objects: never replicates of an experiment.
OBJECT_TITLE = "d · randomization test on the {units}: exploratory, no biological repeats declared"
OBJECT_NOTE = "Exploratory: every {unit} is treated as a replicate, which it is not. " + (
    REPLICATE_NOTE.replace(
        ", each {unit} counted as one independent replicate, as declared; the row and the column "
        "of the control answer the question, the other squares describe.",
        ".",
    ).replace("the tests table adjusts", "the row tests table adjusts")
    + " Whether a difference is reproducible can only be shown with biological repeats."
)


def replicate_words(rows: tuple[str, str]) -> tuple[str, str]:
    """The title and the note of the matrix of rows declared as replicates, ``rows`` naming
    them in the singular and the plural; cells, nuclei and objects are said not to be ones."""
    title, note = (
        (OBJECT_TITLE, OBJECT_NOTE)
        if rows[0] in OBJECT_LIKE_UNITS
        else (REPLICATE_TITLE, REPLICATE_NOTE)
    )
    named = {"unit": rows[0], "units": rows[1]}
    return title.format(**named), note.format(**named)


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
    "OBJECT_NOTE",
    "OBJECT_TITLE",
    "REPLICATE_NOTE",
    "REPLICATE_TITLE",
    "plain",
    "replicate_words",
    "row_units",
]
