"""“What did I image?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from ..._wording import count, listing
from .words import Words

TITLE = "What did I {image}?"
GENERAL = (
    "This card counts what is in your tables. Details give the numbers for each condition and "
    "repeat."
)
ASSUMES = "The names of conditions, repeats and wells in your files are right."
ANSWERS = {
    "images": "{n}.",
    "rows": "{n}.",
    "fields": "{n} in {fields}.",
    "empty": "{n} in {fields}, {empty} empty.",
    "design": "{design}.",
    "control": "Control: {controls}.",
    "controls": "Controls: {controls}.",
    "none": "No control named.",
}


def answer(
    words: Words, counts: Any, controls: Sequence[Any], field: str = "field", known: bool = True
) -> str:
    """What was measured, the design and the control. ``counts``: the overview's; ``known``:
    whether the empty fields are."""
    held = int(counts["objects"])
    n = f"{held:,} {words('{one}') if held == 1 else words('{many}')}"
    empty = counts.get("empty_fields")
    counted = known and not pd.isna(empty)
    kind = "rows" if not words.fields else "images" if words.one == "image" else "fields"
    if kind == "fields" and counted:
        kind = "empty"
    said = [
        words(
            ANSWERS[kind],
            n=n,
            fields=count(int(counts.get("fields") or 0), field),
            empty=f"{int(empty):,}" if counted and empty else "none",
        )
    ]
    parts = (("conditions", "condition"), ("repeats", "repeat"), ("technical_repeats", "well"))
    design = [count(int(counts[key]), word) for key, word in parts if counts.get(key)]
    if design:
        said.append(words(ANSWERS["design"], design=", ".join(design)))
    kind = "none" if not controls else "control" if len(controls) == 1 else "controls"
    said.append(words(ANSWERS[kind], controls=listing([str(c) for c in controls], 6)))
    return " ".join(said)
