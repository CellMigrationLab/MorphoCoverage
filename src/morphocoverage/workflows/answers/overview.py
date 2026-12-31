"""“What did I image?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from ..._wording import count, listing
from ...sampling_unit._text_bank import section
from .words import Words

TEXT = section("overview")


def _own_repeats(own: Sequence[int], repeats: int) -> str:
    """``3 repeats for each condition (6 in all)``: no condition has all the ``repeats``."""
    held = count(max(own), "repeat")
    held = held if min(own) == max(own) else f"{min(own)} to {held}"
    return TEXT.answers["own repeats"].format(own=held, repeats=repeats)


def answer(
    words: Words,
    counts: Any,
    controls: Sequence[Any],
    field: str = "field",
    known: bool = True,
    own: Sequence[int] = (),
) -> str:
    """What was measured, the design and the control. ``counts``: the overview's; ``known``:
    whether the empty fields are; ``own``: how many repeats each condition has."""
    held = int(counts["objects"])
    n = f"{held:,} {words('{one}') if held == 1 else words('{many}')}"
    empty = counts.get("empty_fields")
    counted = known and not pd.isna(empty)
    kind = "rows" if not words.fields else "images" if words.one in ("image", "field") else "fields"
    if kind == "fields" and counted:
        kind = "empty"
    said = [
        words(
            TEXT.answers[kind],
            n=n,
            fields=count(int(counts.get("fields") or 0), field),
            empty=f"{int(empty):,}" if counted and empty else "none",
        )
    ]
    parts = (("conditions", "condition"), ("repeats", "repeat"), ("technical_repeats", "well"))
    design = {key: count(int(counts[key]), word) for key, word in parts if counts.get(key)}
    if own and max(own) < counts["repeats"]:
        design["repeats"] = _own_repeats(own, counts["repeats"])
    if design:
        said.append(words(TEXT.answers["design"], design=", ".join(design.values())))
    kind = "none" if not controls else "control" if len(controls) == 1 else "controls"
    said.append(words(TEXT.answers[kind], controls=listing([str(c) for c in controls], 6)))
    return " ".join(said)
