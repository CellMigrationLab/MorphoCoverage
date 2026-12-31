"""“Would I see a known effect?” (private; ``answers``)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..._style import Status
from ...sampling_unit import result_rules as rules
from ...sampling_unit._text_bank import section
from .compared import why_not
from .words import Words, about, of

TEXT = section("known")


def answer(words: Words, table: pd.DataFrame | None, condition: Any) -> tuple[Status, str]:
    """Whether the results of the positive control (``condition``; None: none was named) show
    it, features and image embeddings counted together."""
    if condition is None:
        return Status.NOT_ASSESSED, TEXT.answers["unnamed"]
    rows = pd.DataFrame() if table is None or not len(table) else _of(table, condition)
    if not len(rows):
        return Status.NOT_ASSESSED, TEXT.answers["not compared"]
    if (reason := why_not(words, rows)) and rows["repeats"].max() == 0:
        return Status.NOT_ASSESSED, reason
    good, seen = rows["result"].eq(rules.REPRODUCIBLE), rows["seen"].gt(0)
    if good.any():
        return Status.OK, words(
            TEXT.answers["yes"], condition=condition, **of(int(good.sum()), len(rows), "result")
        )
    few = rows["compared"].eq(rules.FEW_REPEATS).all()
    if seen.any():
        kind = "seen" if few else "not reproducible"
        return Status.NOT_ASSESSED if few else Status.CAUTION, words(
            TEXT.answers[kind], condition=condition, **of(int(seen.sum()), len(rows), "result")
        )
    judged = rows["repeats_judged"].gt(0).any()
    if (few and not judged) or rows["result"].eq(rules.NOT_KNOWN).all():
        reason = about(rows["imaged_reason"].mode().iloc[0], condition)
        said = words(TEXT.answers["not judged"], reason=reason) if reason else why_not(words, rows)
        return Status.NOT_ASSESSED, said
    return Status.CAUTION, words(
        TEXT.answers["no"], condition=condition, **of(0, len(rows), "result")
    )


def _of(table: pd.DataFrame, condition: Any) -> pd.DataFrame:
    """The results of ``condition``, whatever its comparison is called (``X vs its control``)."""
    named = table["condition"].astype(str)
    return table[named.eq(str(condition)) | named.str.startswith(f"{condition} vs ")]
