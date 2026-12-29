"""“Did I image enough?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..._style import Status
from ..._wording import count
from ...sampling_unit import result_rules as rules
from ...sampling_unit.experiment_needs import MEANS
from .next_time import most, unit, where
from .words import Words, about, capital, held, of

TITLE = "Did I {image} enough?"
GENERAL = (
    "If you had {imaged} other fields of the same samples, would the result stay almost the same?"
)
# Above the curves and above the table of the results.
CURVES = "Each curve shows how much a result would move with fewer or more fields."
TABLE = (
    f"Stable: the result moves by {rules.STABLE_SD:g} SD or less, or by {rules.SHARE_WORDS} of the "
    "difference or less (the limit). ± is how far it can be from what endless fields of these "
    f"wells would give; with 1 or 2 repeats, how far with {rules.PLANNED_REPEATS} repeats like "
    "yours. “Close to the limit”: another calculation could change the answer. The difference "
    "itself can change with more repeats, and then this answer too. Repeats with fewer than "
    f"{rules.MIN_FIELDS} "
    "fields are left out. SD: the spread of the {many} of both conditions."
)
ALONE = "Here one field holds one {one}: more fields means more {many}."
ASSUMES = "Your wells are typical. More fields cannot show whether other wells would differ."
SAMPLES_ASSUME = (
    "Your samples are typical. More fields cannot show whether other samples would differ."
)
LIKE = f"{rules.PLANNED_REPEATS} repeats like {{these}}."
ANSWERS = {
    "not known": "Not known: {reason}.",
    "donors": "Not known for different donors.",
    "no control": "Not known: no control was named.",
    "yes": "Yes.",
    "yes, planned": "Yes, if you {image} " + LIKE,
    "uncertain": "Reproducible, but its size is uncertain. For its size: {more}.",
    "no": "No. {More}.",
    "one well": "Only one well for {where}.",
    "close": "Close to the limit.",
    "moves": "± {moves} SD (limit {limit}).",
}
MORE = {
    "fields": "about {n} fields {place}",
    "many": f"more than {rules.PRACTICAL} times the fields",
}
# The line of one condition: how many of its results are stable.
LINES = {
    "one yes": "Yes.",
    "one no": "No.",
    "all": "Yes, for all {of}.",
    "some": "Yes, for {n} of {of}.",
    "none": "No (0 of {of}).",
    "all, planned": "Yes, for all {of}, if you {image} " + LIKE,
    "some, planned": "Yes, for {n} of {of}, if you {image} " + LIKE,
    "none, planned": "No (0 of {of}), also with " + LIKE,
    "one yes, planned": "Yes, if you {image} " + LIKE,
    "one no, planned": "No, also with " + LIKE,
    "uncertain": "{n} reproducible, size uncertain.",
    "others": "No for {n}.",
}
MORE_ROWS = "{n} more in {file}."
PRECISE = {
    "now": "{n} of {of} {have_} a precise mean of {feature}.",
    "one yes": "The mean of {feature} is precise.",
    "one no": "The mean of {feature} is not precise yet.",
    "needs": "{Fields} fields{where} (you have {have}).",
    "not known": "Not known: {reason}.",
}
WORDS = {Status.OK: "Enough", Status.CAUTION: "Not for all", Status.NOT_ASSESSED: "Not known"}
YES = (rules.ENOUGH, rules.WELLS_UNKNOWN)


def _these(judged: int) -> str:
    return "this one" if judged == 1 else "these"


def _unknown(words: Words, reason: str, condition: Any) -> str:
    if reason == rules.DIFFERENT_DONORS:
        return ANSWERS["donors"]
    return words(ANSWERS["not known"], reason=about(reason, condition))


def answer(words: Words, row: Any) -> str:
    """The answer for one result (a row of ``ResultAnswers.table``)."""
    if row.imaged == rules.NOT_JUDGED:
        return _unknown(words, row.imaged_reason, row.condition)
    numbers = {"moves": f"{row.moves_by_expected:.2f}", "limit": f"{row.stable_limit:.2f}"}
    extra = [words(ANSWERS["moves"], **numbers)]
    extra += [ANSWERS["close"]] if row.close_to_limit else []
    if row.imaged in YES:
        planned = row.repeats_judged < rules.PLANNED_REPEATS
        kind = "yes, planned" if planned else "yes"
        said = words(ANSWERS[kind], these=_these(row.repeats_judged))
        extra += [_one_well(words, [row.one_well])] if row.one_well else []
    else:
        known = np.isfinite(row.fields_needed)
        more = words(MORE["fields" if known else "many"], n=f"{row.fields_needed:.0f}")
        kind = "uncertain" if row.imaged == rules.SIZE_UNCERTAIN else "no"
        said = words(ANSWERS[kind], more=more, More=capital(more))
    return " ".join([said, *extra])


def _one_well(words: Words, named: Iterable[str]) -> str:
    """Where only one well was recorded, of all the results together."""
    said = set(filter(None, named))
    where = said.pop() if len(said) == 1 else "some conditions"
    return words(ANSWERS["one well"], where=where)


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
    said = [words(LINES[kind], **of(int(yes.sum()), len(judged), word), these=_these(held))]
    if unsure := int(judged["imaged"].eq(rules.SIZE_UNCERTAIN).sum()):
        said.append(words(LINES["uncertain"], n=unsure))
        if others := len(judged) - int(yes.sum()) - unsure:
            said.append(words(LINES["others"], n=others))
    if judged["one_well"].ne("").any():
        said.append(_one_well(words, judged["one_well"]))
    return " ".join(said)


def precise(words: Words, needs: pd.DataFrame) -> str:
    """Without a comparison: how many wells have a precise mean, and what the others need."""
    row: Any = next(needs[needs["about"].eq(MEANS)].itertuples(), None)
    if row is None or not row.of:
        return ANSWERS["no control"]
    total = count(int(row.of), unit(words))
    have = "has" if 1 in (row.now, row.of) else "have"
    kind = "now" if row.of > 1 else "one yes" if row.now else "one no"
    said = [words(PRECISE[kind], n=row.now, of=total, have_=have, feature=row.feature)]
    if row.reason:
        said.append(words(PRECISE["not known"], reason=row.reason))
    elif row.fields_per_well > row.have_fields:
        have = held(row.have_fields, row.fields_per_well)
        numbers = {"Fields": capital(most(row.fields_per_well)), "have": have}
        said.append(words(PRECISE["needs"], where=where(words, row), **numbers))
    return " ".join(said)


def status(table: pd.DataFrame) -> Status:
    """Whether every result has enough fields, not all of them, or none can be judged."""
    imaged = table["imaged"][table["imaged"].ne(rules.NOT_JUDGED)]
    if imaged.empty:
        return Status.NOT_ASSESSED
    return Status.OK if imaged.isin(YES).all() else Status.CAUTION
