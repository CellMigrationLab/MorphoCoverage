"""“Would I see a known effect?” (private; ``answers``)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..._style import Status
from ...sampling_unit import result_rules as rules
from .compared import why_not
from .words import Words, about, of

TITLE = "Would I see a known effect?"
GENERAL = (
    "A positive control is a condition known to change the phenotype. If your features do not "
    "show it, they can miss other effects too."
)
ASSUMES = "Your positive control works, and other effects are like it."
ANSWERS = {
    "unnamed": (
        "Not known: no positive control was named. If one of your conditions is known to work, you "
        "can name it and run the report again: no new data are needed."
    ),
    "yes": "Yes: {n} of {of} {are} reproducible for {condition}.",
    "seen": (
        f"Seen for {{condition}}: {{n}} of {{of}}. Reproducible: not known, at least "
        f"{rules.PLANNED_REPEATS} repeats are needed."
    ),
    "not reproducible": (
        "Seen for {condition} in at least one repeat, not reproducible: {n} of {of}."
    ),
    "not judged": "Not known: {reason}.",
    "no": "No: 0 of {of} for {condition}.",
    "not compared": "Not known: the positive control was not compared with the control.",
}


def answer(words: Words, table: pd.DataFrame | None, condition: Any) -> tuple[Status, str]:
    """Whether the results of the positive control (``condition``; None: none was named) show
    it, features and image embeddings counted together."""
    if condition is None:
        return Status.NOT_ASSESSED, ANSWERS["unnamed"]
    rows = pd.DataFrame() if table is None or not len(table) else _of(table, condition)
    if not len(rows):
        return Status.NOT_ASSESSED, ANSWERS["not compared"]
    if (reason := why_not(words, rows)) and rows["repeats"].max() == 0:
        return Status.NOT_ASSESSED, reason
    good, seen = rows["result"].eq(rules.REPRODUCIBLE), rows["seen"].gt(0)
    if good.any():
        return Status.OK, words(
            ANSWERS["yes"], condition=condition, **of(int(good.sum()), len(rows), "result")
        )
    few = rows["compared"].eq(rules.FEW_REPEATS).all()
    if seen.any():
        kind = "seen" if few else "not reproducible"
        return Status.CAUTION, words(
            ANSWERS[kind], condition=condition, **of(int(seen.sum()), len(rows), "result")
        )
    judged = rows["repeats_judged"].gt(0).any()
    if (few and not judged) or rows["result"].eq(rules.NOT_KNOWN).all():
        reason = about(rows["imaged_reason"].mode().iloc[0], condition)
        said = words(ANSWERS["not judged"], reason=reason) if reason else why_not(words, rows)
        return Status.NOT_ASSESSED, said
    return Status.CAUTION, words(ANSWERS["no"], condition=condition, **of(0, len(rows), "result"))


def _of(table: pd.DataFrame, condition: Any) -> pd.DataFrame:
    """The results of ``condition``, whatever its comparison is called (``X vs its control``)."""
    named = table["condition"].astype(str)
    return table[named.eq(str(condition)) | named.str.startswith(f"{condition} vs ")]
