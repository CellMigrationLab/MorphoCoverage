"""The answers for each condition in plain words (private): imaged enough, reproducible, what to
add. The page (``_html_answers``) and the text report (``with_answers``) say the same.

Every word and number is read from ``ResultAnswers``; nothing is calculated here.
"""

from __future__ import annotations

from collections.abc import Mapping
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


def things(rows: pd.DataFrame) -> str:
    """What the rows are, counted: ``14 features``, ``2 feature tables``."""
    whole = rows["kind"].eq(WHOLE_TABLE)
    words = [
        count(int(n), word)
        for n, word in ((int((~whole).sum()), "feature"), (int(whole.sum()), "whole table"))
        if n
    ]
    return " and ".join(words)


def _span(values: pd.Series) -> str:
    """The numbers of repeats to add: ``+3``, ``+3 or +4``, ``+3 to +8``."""
    known = sorted({int(v) for v in values if np.isfinite(v)})
    if not known:
        return ""
    if len(known) == 1:
        return f" (+{known[0]})"
    joined = "or" if known[-1] - known[0] == 1 else "to"
    return f" (+{known[0]} {joined} +{known[-1]})"


# "Nothing", with its reason, in the words of the page.
NOTHING_FOR = {rules.RULED_OUT: f"nothing: {rules.LARGE_SD:g} SD or more is ruled out"}


def advice_line(rows: pd.DataFrame) -> str:
    """What to add for the results ``rows`` of one condition, in a line."""
    advice = rows["advice"].str.split("; ")
    if int(rows["repeats"].max()) < MIN_REPEATS:
        follow = rows[rows["follow_first"]]
        first = listing([str(f) for f in follow["feature"]], 3) if len(follow) else ""
        said = [f"Repeats: at least {MIN_REPEATS} in all."]
        more = rows[advice.map(lambda a: rules.MORE_FIELDS in a)]
        said += [f"More fields for {len(more)}."] if len(more) else []
        return " ".join([*said, *([f"Follow first: {first}."] if first else [])])
    said = []
    for what, words in (
        (rules.MORE_FIELDS, "More fields for {n}."),
        (rules.MORE_REPEATS, "More repeats for {n}{span}."),
        (rules.MORE_WELLS, "More wells for {n}."),
        (rules.CHECK_REPEATS, "Check why the repeats differ for {n}."),
    ):
        own = rows[advice.map(lambda a, what=what: what in a)]
        if len(own):
            span = _span(own["more_repeats"]) if what == rules.MORE_REPEATS else ""
            said.append(words.format(n=len(own), span=span))
    for what in (rules.FIVE_FIELDS, rules.CONTROL_TOO):
        if advice.map(lambda a, what=what: what in a).any():
            said.append(f"{capital(what)}.")
    if said:
        return " ".join(said)
    # A result that is not reproducible and gets no advice: say why.
    for why in (rules.NO_DIRECTION, rules.TOO_MANY, rules.RULED_OUT):
        if own := int(advice.map(lambda a, why=why: why in a).sum()):
            some = f"Nothing for {own}" if own < len(rows) else "Nothing"
            said.append(NOTHING_FOR.get(why, why).replace("nothing", some, 1) + ".")
    return " ".join(said) or "Nothing to add."


def imaged_line(rows: pd.DataFrame) -> str:
    """How many results of ``rows`` were imaged enough, or why it is not judged."""
    judged = rows[rows["imaged"] != rules.NOT_JUDGED]
    if judged.empty:
        why = listing(list(dict.fromkeys(in_words(r) for r in rows["imaged_reason"] if r)), 2)
        return f"Not judged{f': {why}' if why else ''}."
    yes = judged["imaged"].isin(YES)
    said = f"Yes for {int(yes.sum())} of {len(rows)}."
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
    yes = int(rows["result"].eq(rules.REPRODUCIBLE).sum())
    return f"{yes} of {things(rows)}"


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
    return f"yes for {int(imaged.isin(YES).sum())} of {count(len(imaged), 'result')}"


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
