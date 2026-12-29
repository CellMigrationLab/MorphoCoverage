"""The words of a table whose rows are independent units, with no field of view (private).

``workflows.measurements`` declares such a table by naming ``MEASUREMENT_COLUMN`` as its field
column: each row (a mouse, a well, a sample) is its own sampling unit. The figures then say
"the mice" where a microscopy figure says "whole fields", and "measured" where it says
"imaged". A table with any other field column keeps the microscopy words, unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ._observation_units import observation_words

MEASUREMENT_COLUMN = "measurement_id"

# In order: the longer phrases first.
_HELD = (
    ("the repeats that imaged both", "the repeats that hold both"),
    ("in every repeat that imaged both", "in every repeat that holds both"),
    ("in every repeat imaged both", "in every repeat that holds both"),
    ("repeats imaged both", "repeats hold both"),
)
_PLAIN = (
    ("the observations imaged", "the {units} measured"),
    ("biological repeats with all their fields", "repeats with all their {units}"),
    ("whole fields", "the {units}"),
    *_HELD,
    ("were imaged in", "were measured in"),
    ("biological repeat", "repeat"),
)

# Said in the legend of rows the user declared independent (owner, 23 December 2026).
DECLARED_INDEPENDENT = "each {unit} is an independent sample, as the user declared"


def row_units(data: Any) -> tuple[str, str] | None:
    """The unit in words, singular and plural, when each row of the validated ``data`` is its
    own sampling unit; ``None`` for a table with fields of view."""
    return observation_words(data) if data.fov_col == MEASUREMENT_COLUMN else None


def held(text: str) -> str:
    """``text`` with "imaged both" said "hold both": the values of a table without images."""
    for microscopy, general in _HELD:
        text = text.replace(microscopy, general)
    return text


def named(text: str, one: str, many: str) -> str:
    """What the checks of the tables found, with the observations called ``one`` and ``many``."""
    text = text.replace("FOV table", "field table")
    unit = {"observation": one, "observations": many}
    return re.sub(r"\bobservations?\b(?! table)", lambda found: unit[found[0]], text)


def alone(texts: Mapping[str, str], key: str, unit: str) -> str:
    """The text ``key`` of the bank when each field holds one ``unit``; when that is the field
    itself, the text that does not compare it with its field (``<key>, a field``)."""
    return texts[f"{key}, a field" if unit in ("field", "fields") else key]


def plain(text: str, units: str | None) -> str:
    """``text`` in the words of a table without fields of view, whose rows are ``units``;
    unchanged when ``units`` is ``None``."""
    if units is None:
        return text
    for microscopy, general in _PLAIN:
        text = text.replace(microscopy, general.format(units=units))
    return text
