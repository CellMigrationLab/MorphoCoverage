"""“Did I image enough?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..._style import Status
from ..._wording import count
from ...sampling_unit import result_rules as rules
from ...sampling_unit._text_bank import section
from ...sampling_unit.experiment_needs import MEANS
from .next_time import most, these, unit, where
from .words import Words, about, capital, held, of

TEXT = section("enough")

YES = (rules.ENOUGH, rules.WELLS_UNKNOWN)


def _unknown(words: Words, reason: str, condition: Any) -> str:
    if reason == rules.DIFFERENT_DONORS:
        return TEXT.answers["donors"]
    return words(TEXT.answers["not known"], reason=about(reason, condition))


def answer(words: Words, row: Any) -> str:
    """The answer for one result (a row of ``ResultAnswers.table``)."""
    if row.imaged == rules.NOT_JUDGED:
        return _unknown(words, row.imaged_reason, row.condition)
    numbers = {"moves": f"{row.moves_by_expected:.2f}", "limit": f"{row.stable_limit:.2f}"}
    extra = [words(TEXT.answers["moves"], **numbers)]
    extra += [TEXT.answers["close"]] if row.close_to_limit else []
    if row.imaged in YES:
        planned = row.repeats_judged < rules.PLANNED_REPEATS
        kind = "yes, planned" if planned else "yes"
        said = words(TEXT.answers[kind], these=these(row.repeats, row.repeats_judged))
    else:
        known = np.isfinite(row.fields_needed)
        more = words(TEXT.more["fields" if known else "many"], n=f"{row.fields_needed:.0f}")
        kind = "uncertain" if row.imaged == rules.SIZE_UNCERTAIN else "no"
        said = words(TEXT.answers[kind], more=more)
    return " ".join([said, *extra])


def _one_well(words: Words, named: Iterable[str]) -> str:
    """Where only one well was recorded, of all the results together."""
    said = set(filter(None, named))
    where = said.pop() if len(said) == 1 else "some conditions"
    return words(TEXT.answers["one well"], where=where)


def line(words: Words, rows: pd.DataFrame, word: str = "feature") -> str:
    """The answer for the results ``rows`` together; those without an answer are not counted."""
    judged = rows[rows["imaged"].ne(rules.NOT_JUDGED)]
    if judged.empty:
        return _unknown(words, rows["imaged_reason"].mode().iloc[0], rows["condition"].iloc[0])
    yes, held = judged["imaged"].isin(YES), int(judged["repeats_judged"].max())
    kind = "all" if yes.all() else "some" if yes.any() else "none"
    if len(judged) == 1:
        kind = "one yes" if yes.all() else "one no"
    if held < rules.PLANNED_REPEATS:
        kind += ", planned"
    unsure = int(judged["imaged"].eq(rules.SIZE_UNCERTAIN).sum())
    if unsure and len(judged) == 1:
        kind, unsure = "one uncertain", 0
    like = these(int(judged["repeats"].max()), held)
    said = [words(TEXT.lines[kind], **of(int(yes.sum()), len(judged), word), these=like)]
    if unsure:
        counted = words(
            TEXT.lines["uncertain" if yes.any() else "only uncertain"],
            **of(unsure, len(judged), word),
        )
        said = [*said, counted] if yes.any() else [counted]
        if others := len(judged) - int(yes.sum()) - unsure:
            said.append(words(TEXT.lines["others"], n=others))
    if judged["one_well"].ne("").any():
        said.append(_one_well(words, judged["one_well"]))
    return " ".join(said)


def precise(words: Words, needs: pd.DataFrame) -> str:
    """Without a comparison: how many wells have a precise mean, and what the others need."""
    row: Any = next(needs[needs["about"].eq(MEANS)].itertuples(), None)
    if row is None or not row.of:
        return TEXT.answers["no control"]
    if row.reason:
        return words(TEXT.precise["not known"], feature=row.feature, reason=row.reason)
    total = count(int(row.of), unit(words))
    have = "has" if 1 in (row.now, row.of) else "have"
    kind = "now" if row.of > 1 else "one yes" if row.now else "one no"
    said = [words(TEXT.precise[kind], n=row.now, of=total, have_=have, feature=row.feature)]
    if row.fields_per_well > row.have_fields:
        have = held(row.have_fields, row.fields_per_well)
        numbers = {"Fields": capital(most(row.fields_per_well)), "have": have}
        said.append(words(TEXT.precise["needs"], where=where(words, row), **numbers))
    return " ".join(said)


def precise_status(needs: pd.DataFrame) -> Status:
    """Without a comparison: whether every well has a precise mean, not all, or none is judged."""
    row: Any = next(needs[needs["about"].eq(MEANS)].itertuples(), None)
    if row is None or not row.of or row.reason:
        return Status.NOT_ASSESSED
    return Status.OK if row.now == row.of else Status.CAUTION


def status(table: pd.DataFrame) -> Status:
    """Whether every result has enough fields, not all of them, or none can be judged. Nor is it
    enough for all when nothing is known of a condition."""
    judged = table[table["imaged"].ne(rules.NOT_JUDGED)]
    if judged.empty:
        return Status.NOT_ASSESSED
    every = judged["condition"].nunique() == table["condition"].nunique()
    return Status.OK if every and judged["imaged"].isin(YES).all() else Status.CAUTION


def badge(answers: Any) -> str:
    """The word of the badge when the ``answers`` are no everywhere; else empty: the status has
    its own."""
    if answers is None:
        return ""
    if len(table := answers.table):
        none = status(table) is Status.CAUTION and not table["imaged"].isin(YES).any()
    else:
        means = answers.needs[answers.needs["about"].eq(MEANS)]
        none = precise_status(answers.needs) is Status.CAUTION and means["now"].iloc[0] == 0
    return TEXT.badge_no if none else ""
