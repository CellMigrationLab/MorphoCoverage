"""The answers for each condition in plain words (private): imaged enough, reproducible, what to
add. The page (``_html_answers``) and the text report (``with_answers``) say the same.

Every word and number is read from ``ResultAnswers``; nothing is calculated here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from .._style import Status, worst, wrap
from .._wording import count, listing
from ..retrospective._report_assembly import adequacy_gate
from ..retrospective.report_status import group_word
from ..sampling_unit import result_rules as rules
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ._enough_targets import targets_status, with_parts

# The kind of a row that holds a whole feature table.
WHOLE_TABLE = "whole table"
# The answers of ``imaged`` that say yes.
YES = (rules.ENOUGH, rules.WELLS_UNKNOWN)
STABLE = (
    f"with other fields, the result would move by {rules.STABLE_SD:g} SD or less, or by a fifth of "
    "the difference or less"
)
# Conditions named in the text report; the CSV file has every one.
_NAMED = 12


def capital(text: str) -> str:
    """``text`` with its first letter in upper case."""
    return text[:1].upper() + text[1:]


def in_words(reason: Any) -> str:
    """A reason in short: what comes before its explanation."""
    return str(reason).split(": ")[0]


def counted(rows: pd.DataFrame, yes: pd.Series) -> str:
    """How many of ``rows`` are ``yes``, features and whole tables apart: ``2 of 3 features, 1 of
    1 whole table``."""
    whole = rows["kind"].eq(WHOLE_TABLE)
    return ", ".join(
        f"{int((yes & kind).sum())} of {count(int(kind.sum()), word)}"
        for kind, word in ((~whole, "feature"), (whole, "whole table"))
        if kind.any()
    )


def _span(values: pd.Series) -> str:
    """The numbers of repeats to add: ``about 3 more``, ``about 3 to 8 more``."""
    known = sorted({int(v) for v in values if np.isfinite(v)})
    if not known:
        return ""
    if len(known) == 1:
        return f" (about {known[0]} more)"
    joined = "or" if known[-1] - known[0] == 1 else "to"
    return f" (about {known[0]} {joined} {known[-1]} more)"


# "Nothing", with its reason, and what is not known, in the words of the page.
NOTHING_FOR = {
    rules.RULED_OUT: "nothing, if you look only for large differences "
    f"({rules.LARGE_SD:g} SD or more)",
    rules.REPEATS_VARY: f"{rules.REPEATS_VARY}. More repeats may help; first check why they vary",
}
TWO_WELLS = "Use at least 2 wells for each condition."


def _these(rows: pd.DataFrame, own: pd.Series) -> str:
    """Which of ``rows`` an advice is for: ``1 feature``, ``2 features, 1 whole table``."""
    whole = rows["kind"].eq(WHOLE_TABLE)
    return ", ".join(
        count(int((own & kind).sum()), word)
        for kind, word in ((~whole, "feature"), (whole, "whole table"))
        if (own & kind).any()
    )


def _few_repeats(rows: pd.DataFrame, given: Callable[[str], pd.Series]) -> list[str]:
    """What to add with 1 or 2 repeats, a sentence each."""
    fields = f", each with {rules.FIVE_FIELDS.split(' in each')[0]}"
    fields = fields if given(rules.FIVE_FIELDS).any() else ""
    said = [f"Repeats: at least {MIN_REPEATS} in all{fields}."]
    if given(rules.MORE_FIELDS).any():
        said.append(f"More fields for {_these(rows, given(rules.MORE_FIELDS))}.")
    if len(follow := rows[rows["follow_first"]]):
        said.append(f"Follow first: {listing([str(f) for f in follow['feature']], 3)}.")
    return said


def _enough_repeats(rows: pd.DataFrame, given: Callable[[str], pd.Series]) -> list[str]:
    """What to add from 3 repeats on, a sentence each; else why nothing."""
    said = []
    for what, words in (
        (rules.MORE_FIELDS, "More fields for {n}."),
        (rules.MORE_REPEATS, "More repeats for {n}{span}."),
        (rules.MORE_WELLS, "More wells for {n}."),
        (rules.CHECK_REPEATS, "Check why the repeats disagree for {n}."),
    ):
        own = rows[given(what)]
        if len(own):
            span = _span(own["more_repeats"]) if what == rules.MORE_REPEATS else ""
            said.append(words.format(n=_these(rows, given(what)), span=span))
    if given(rules.FIVE_FIELDS).any():
        said.append(f"{capital(rules.FIVE_FIELDS)}.")
    vary = given(rules.REPEATS_VARY)
    if vary.any():
        some = "Not known" if vary.all() else f"Not known for {_these(rows, vary)}"
        said.append(NOTHING_FOR[rules.REPEATS_VARY].replace("not known", some, 1) + ".")
    if said:
        return said
    # A result that is not reproducible and gets no advice: say why.
    for why in (rules.TOO_MANY, rules.RULED_OUT):
        own = given(why)
        if own.any():
            some = "Nothing" if own.all() else f"Nothing for {_these(rows, own)}"
            said.append(NOTHING_FOR.get(why, why).replace("nothing", some, 1) + ".")
    if not said and rows["imaged_reason"].eq(rules.FEW_FIELDS).any():
        return [f"Nothing to add for these differences. For their exact size: {rules.FIVE_FIELDS}."]
    return said


def advice_line(rows: pd.DataFrame) -> str:
    """What to add for the results ``rows`` of one condition, in a line."""
    advice = rows["advice"].str.split("; ")

    def given(what: str) -> pd.Series:
        return advice.map(lambda own: what in own).astype(bool)

    control = f"{capital(rules.CONTROL_TOO)}."
    if rows["result"].eq(rules.CANNOT_TEST).all():
        return control
    few = int(rows["repeats"].max()) < MIN_REPEATS
    said = (_few_repeats if few else _enough_repeats)(rows, given)
    said += [control] if given(rules.CONTROL_TOO).any() else []
    if rows["imaged"].eq(rules.WELLS_UNKNOWN).any():
        said = [*(said or ["Nothing to add for these differences."]), TWO_WELLS]
    return " ".join(said) or "Nothing to add."


def planned_like(rows: pd.DataFrame) -> str:
    """``3 repeats like this one``: what "Did I image enough?" is judged for, when fewer repeats
    than that are judged; else empty."""
    held = int(rows["repeats_judged"].max())
    if held >= rules.PLANNED_REPEATS:
        return ""
    return f"{rules.PLANNED_REPEATS} repeats like {'this one' if held == 1 else 'these'}"


def _every(rows: pd.DataFrame, held: str) -> str:
    """``all 14 features`` for rows of one kind that all say yes; else ``held``."""
    if rows["kind"].eq(WHOLE_TABLE).nunique() > 1 or len(rows) == 1:
        return held.removeprefix("1 of ")
    return f"all {held.split(' of ', 1)[1]}"


def enough_words(rows: pd.DataFrame, noun: str = "") -> str:
    """How many results of ``rows`` were imaged enough: ``Yes for 12 of 14``, ``No (0 of 13)``;
    with 1 or 2 repeats, for how many repeats that holds and what holds now. ``noun``: what the
    rows are called when all are features or all are whole tables."""
    yes = rows["imaged"].isin(YES)
    mixed = rows["kind"].eq(WHOLE_TABLE).nunique() > 1
    of = f"{int(yes.sum())} of {len(rows)}{noun}" if noun and not mixed else counted(rows, yes)
    planned = planned_like(rows)
    if len(rows) == 1 and not planned and not noun:
        return "Yes." if yes.all() else "No."
    if not yes.any():
        return f"No ({of}){f', even with {planned}' if planned else ''}."
    if not planned:
        return f"Yes, for {_every(rows, of) if yes.all() else of}."
    now = rows["stable_now"] & rows["imaged"].ne(rules.NOT_JUDGED)
    held = f"{int(now.sum())} of {len(rows)}" if noun and not mixed else counted(rows, now)
    return f"Yes{'' if yes.all() else f', for {of}'}, with {planned}. Now: {held}."


def imaged_line(rows: pd.DataFrame) -> str:
    """How many results of ``rows`` were imaged enough, or why it is not judged."""
    judged = rows[rows["imaged"] != rules.NOT_JUDGED]
    if judged.empty:
        why = listing(list(dict.fromkeys(in_words(r) for r in rows["imaged_reason"] if r)), 2)
        return f"Not judged{f': {why}' if why else ''}."
    said = enough_words(rows)
    if judged["imaged"].eq(rules.WELLS_UNKNOWN).any():
        said += " Only one well: other wells are not known."
    return said


def result_line(rows: pd.DataFrame) -> str:
    """The results of one condition that are reproducible."""
    repeats = int(rows["repeats"].max())
    if rows["result"].eq(rules.CANNOT_TEST).all():
        return "Cannot be tested: the control is in other repeats."
    if repeats < MIN_REPEATS:
        return f"Not known with {count(repeats, 'repeat')}."
    return counted(rows, rows["result"].eq(rules.REPRODUCIBLE))


def result_answer(rows: pd.DataFrame) -> str:
    """``result_line`` as the answer to "Reproducible difference?", for "In short"."""
    yes, said = rows["result"].eq(rules.REPRODUCIBLE), result_line(rows)
    if said.endswith("."):  # not known, or cannot be tested
        return said
    whole = rows["kind"].eq(WHOLE_TABLE)
    if len(rows) == 1:
        return "Yes." if yes.all() else "No."
    if whole.sum() == 1:  # features and one whole table: each its own answer
        table = "yes" if yes[whole].all() else "no"
        return f"{counted(rows[~whole], yes[~whole])}. Whole table: {table}."
    said = _every(rows, said) if yes.all() else said
    return f"Yes, for {said}." if yes.any() else f"No ({said})."


# The chip of "Did I image enough?" by its status.
ENOUGH_WORDS = {
    Status.OK: "Enough",
    Status.CAUTION: "Not for all",
    Status.NOT_ASSESSED: "Not judged",
}


def enough_status(answers: Any) -> Status:
    """Whether every result was imaged enough, not all of them, or none can be judged."""
    imaged = answers.table["imaged"]
    if imaged.eq(rules.NOT_JUDGED).all():
        return Status.NOT_ASSESSED
    return Status.OK if imaged.isin(YES).all() else Status.CAUTION


def enough_line(answers: Any) -> str:
    """How many results were imaged enough, of all the conditions; empty when none is judged."""
    imaged = answers.table["imaged"]
    if enough_status(answers) is Status.NOT_ASSESSED:
        return ""
    said = enough_words(answers.table, f" {'result' if len(imaged) == 1 else 'results'}")
    return f"{said[:1].lower()}{said[1:]}".rstrip(".").replace(". Now", "; now")


def with_answers(document: Any, results: Mapping[str, Any], setup: Any) -> Any:
    """The text report with these answers first in "Did I image enough?", its one-line answer and
    its marker; unchanged when no result can be judged. The check of the
    positive control (``adequacy_gate``) still turns ✅ into ⚠️, and the declared targets (a rare
    phenotype, a fingerprint) keep their part of the line."""
    answers = results["answers"]
    if not len(answers.table) or not (line := enough_line(answers)):
        return document
    said = [f"{capital(line)}. Stable: {STABLE}."]
    groups = list(answers.table.groupby("condition", sort=False))
    said += [
        f"{name}: imaged enough: {imaged_line(rows)} Reproducible difference: "
        f"{result_line(rows).rstrip('.')}. To add: {advice_line(rows)}"
        for name, rows in groups[:_NAMED]
    ]
    if len(groups) > _NAMED:
        said.append(f"The other {len(groups) - _NAMED} conditions are in results_and_advice.csv.")
    text = "\n".join(wrap(part, 2, hang=4) for part in said)
    held = {}
    for name in ("sections", "short"):
        texts = dict(getattr(document, name))
        if "enough" in texts:
            texts["enough"] = f"{text}\n\n{texts['enough']}"
        held[name] = texts
    rare = results.get("rare_clustering") if setup.rare is not None else None
    statuses, parts = targets_status(rare, results.get("fingerprint_precision"), setup)
    line = with_parts(line, parts, group_word(results.get("sufficiency")))
    found = (worst([enough_status(answers), *statuses]), line)
    gate = adequacy_gate(results.get("controls"), setup.minimum_detection)
    status, line = found if gate is None else gate.answer(found)
    return replace(
        document,
        **held,
        statuses={**document.statuses, "enough": status},
        headlines={**document.headlines, "enough": line},
    )
