"""Whether independent reagents for one target agree (“Do the features differ between conditions?”,
with a ``target`` column).

One table: per target with two or more reagents, the reagents and in how many
of the repeats holding them all every one is on the same side of the control;
one note: agreement between independent reagents speaks against an off-target
effect of one, and it is described, not tested. ``reagents_headline`` gives the
"In short" words.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._caveats import assumption
from .._style import table, wrap
from .._wording import count
from ._text_bank import section

TEXT = section("tests").reagents


def _targets(contrast: Any) -> pd.DataFrame:
    return getattr(contrast, "targets", pd.DataFrame())


def _agree(row: dict[str, Any]) -> str:
    n, agree, direction = int(row["repeats"]), int(row["agree"]), row["direction"]
    if not n:
        return "not compared: no repeat holds them all"
    if direction in ("lower", "higher"):
        return f"all {direction} in {agree} of {n}"
    if direction == "mixed":
        return f"on one side in {agree} of {n}, lower in some and higher in others"
    return f"on one side in none of {n}"


def reagents_parts(contrast: Any, indent: int = 2) -> tuple[list[str], list[str]]:
    """The agreement table under ``indent``, and its note (empty without targets)."""
    targets = _targets(contrast)
    if targets.empty:
        return [], []
    column = contrast.settings.get("target_col") or "target"
    feature = contrast.settings.get("feature")
    head = TEXT["head"].format(column=column, on=f", on {feature}" if feature else "")
    rows = [
        [str(row["target"]), ", ".join(map(str, row["reagents"])), _agree(row)]
        for row in targets.to_dict("records")
    ]
    lines = [
        wrap(head, indent, hang=indent + 2),
        table(rows, ["target", "reagents", "repeats"], indent=indent + 2),
    ]
    return lines, [assumption(TEXT["note"])]


def reagents_headline(contrast: Any) -> str | None:
    """``the reagents of a target go the same way in every repeat for 5 of 6 targets
    (described, not tested)``, or ``None`` without targets."""
    targets = _targets(contrast)
    # A target whose reagents share no repeat is not compared, so not counted against them.
    left = int((targets["repeats"] == 0).sum()) if len(targets) else 0
    targets = targets[targets["repeats"] > 0] if len(targets) else targets
    if targets.empty:
        return None
    same = targets["direction"].isin(["lower", "higher"])
    every = int(((targets["agree"] == targets["repeats"]) & same).sum())
    text = TEXT["headline, some left" if left else "headline"]
    return text.format(every=every, targets=count(len(targets), "target"), left=left)


__all__ = ["reagents_headline", "reagents_parts"]
