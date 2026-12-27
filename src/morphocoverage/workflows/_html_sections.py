"""The HTML report's reading order and its plain-language pieces (private; ``html_report``).

- ``ORDER`` and ``TITLES``: the page's sections, in the order a user acts on them, each under
  one question (owner, 27 December 2026); where no field of view is recorded (a blot, a table
  of single values) the same sections speak of measuring, not of imaging (``titles_for``).
- ``INTROS``: what a section is for, shown by the "?" beside its title.
- ``ASSUMES``: what each section's answer takes for granted, its line "This assumes".
- ``hidden``: a section whose answer is "not applicable" for this design is left out of the
  page (its reason stays in "What can this report not tell?").
- ``what_checked``: what the run checked, in short lines, instead of the declaration's
  sentences; ``not_declared``: what it could not check.
- ``enough_reading``: "Did I image enough?" answered in plain sentences, with what to do.
- ``unnumbered``: the text report's question numbers replaced by these titles.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from .._rule_tallies import answering_first, rule_tallies, several_per_field
from .._style import Status, rule_label
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import count, listing, rate
from ..retrospective.report import QUESTIONS, questions_for, short_questions_for
from ..retrospective.report_resolved import (
    NOT_PROJECTED,
    SMALL,
    _needing,
    _table,
    _unassessed,
    between_wells,
    has_resolution,
    not_settled,
    small_and_beyond,
    unassessed_reason,
)
from ..retrospective.report_status import group_word
from ..sampling_unit._fields_text import fields_sentence
from ..sampling_unit.contrast_sampling import MORE_WELLS, REPEATS_ANSWER, WELLS_DIFFER, units_said
from ..sampling_unit.repeat_plan_text import field_words
from ..schema import resolve_observation_unit
from ..strategies.base import SamplingStrategy
from ..sufficiency_short import met_where
from ._contrasts import controls_sentence
from ._fingerprint_space import plain
from ._html_render import in_units
from ._precision_now import now_line

ORDER = (
    "overview",
    "inspect",
    "dataset",
    "populations",
    "conditions",
    "enough",
    "plan",
    "next",
    "controls",
)
TITLES = {
    "overview": "What did I image?",
    "glance": "In short",
    "before-compare": "Check first: are the images and outlines good?",
    "inspect": "Which fields have unusual measurements?",
    "dataset": "Do the conditions look different overall?",
    "populations": "Are there distinct groups of cells?",
    "conditions": "Do the conditions differ?",
    "enough": "Did I image enough?",
    "plan": "Is the difference from the control seen, and what should I add?",
    "next": "How should I plan the next experiment?",
    "controls": "Would I see a known effect?",
    "limits": "What can this report not tell?",
    "files": "Where are my results?",
}
# The questions of the text report that the page answers inside another section.
_INSIDE = {
    "unit": "enough",
    "profile": "enough",
    "next_time": "next",
    "bought": "next",
    "effort": "next",
    "order": "next",
}
INTROS = {
    "overview": "What the tables hold: observations, fields, conditions, repeats and wells.",
    "inspect": (
        "A field far from the other fields of its condition and repeat, or with few cells, can "
        "be an artefact (out of focus, debris, a field exported twice) or real biology."
    ),
    "dataset": (
        "All the features at once, as a PCA and a UMAP. They describe the data. They do not test."
    ),
    "populations": (
        "Groups of cells that are alike on all the features, from any condition, and whether a "
        "condition holds more or fewer of its cells in one of them than the control."
    ),
    "conditions": (
        "Each condition against the control: first the reproducible features, then every feature, "
        "then the tests."
    ),
    "enough": "Whether other fields from the same wells would give the same result.",
    "plan": "What each repeat shows, what the repeats show together, and what to add.",
    "controls": (
        "A positive control is a condition known to change the phenotype. It shows whether the "
        "features can see a change at all."
    ),
}
_FEW = (
    " With only {n} repeats, a small or variable difference can be missed, so 0 does not mean "
    "“no difference”."
)
ASSUMES = {
    "overview": "The names of conditions, repeats and wells in your files are right.",
    "before-compare": (
        "All other outlines are right. Only these signs of wrong outlines were checked."
    ),
    "inspect": (
        "The fields that are not listed have good measurements. This card does not check focus or "
        "outlines. An unusual field can also be real biology."
    ),
    "dataset": "The measured features describe the cells well. A map is not a test.",
    "populations": "The measured features can tell such groups apart.",
    "conditions": "The repeats are independent experiments.",
    "enough": "The wells are typical. More fields cannot show whether other wells would differ.",
    "plan": (
        "The repeats are independent experiments. “Not seen” does not prove that there is no "
        "effect."
    ),
    "next": "The next experiment varies like this one.",
    "controls": "These features can show the effect that you look for.",
}


def assumes_for(
    units: str, one: str, repeats: int = 0, in_fields: bool = True, compared: bool = True
) -> dict[str, str]:
    """``ASSUMES`` in the words of the report's observations; with ``repeats`` (the most that a
    condition shares with its control), what so few can miss; without ``in_fields``, nothing is
    said of images; without ``compared``, no feature is counted."""
    said = {key: in_units(text, units, one) for key, text in ASSUMES.items()}
    if not in_fields:
        said["inspect"] = "The other values are good measurements."
    if compared and 3 <= repeats <= 5:
        said["conditions"] += _FEW.format(n=repeats)
    return said


def intros_for(units: str, one: str) -> dict[str, str]:
    """``INTROS`` in the words of the report's observations (tracks, patches)."""
    return {key: in_units(text, units, one) for key, text in INTROS.items()}


# Where no field of view is recorded nothing was imaged as far as the report knows.
_MEASURED = (
    ("Check first: are the images and outlines good?", "Check first: are the data good?"),
    ("Which fields have unusual measurements?", "Which measurements are unusual?"),
    ("Did I image", "Did I measure"),
    ("did I image", "did I measure"),
)


def titles_for(units: str, one: str, in_fields: bool = True) -> dict[str, str]:
    """``TITLES`` in the words of the report's observations; without ``in_fields`` (no field of
    view recorded) they speak of measuring."""
    titles = {key: in_units(title, units, one) for key, title in TITLES.items()}
    if not in_fields:
        for imaged, measured in _MEASURED:
            titles = {key: title.replace(imaged, measured) for key, title in titles.items()}
    return titles


def hidden(status: Status | None, headline: str) -> bool:
    """A section that only says this design cannot answer it."""
    return status is Status.NOT_ASSESSED and headline.lower().startswith("not applicable")


_NEW_KINDS = """<h3>Check for new kinds of cells</h3><pre><code>\
from dataclasses import replace
from morphocoverage.workflows import default_novelty, html_report, report

setup = replace(result.setup, novelty=default_novelty(result.setup.features))
result = report(objects, fovs, setup, integrity=True)
html_report(result, objects, fovs, "report_with_new_kinds")</code></pre>
<p>“New” means: at least 3 similar cells that no other field shows. Small groups that vary normally
are often missed. The program warns about this.</p>"""


def limits_lines(setup: Any, in_fields: bool) -> tuple[list[str], str]:
    """What the report cannot tell, a line each, from what the ``setup`` did not give; and the
    code that asks for what was not checked but can be."""
    new_kinds = in_fields and setup.novelty is None and bool(setup.features)
    asked = "Whether there are new kinds of cells: not checked. You can ask for it: see Details."
    slowly = (
        "Whether something changed slowly during imaging: the order of the images was not given."
    )
    alike = "Whether neighbouring fields are alike: the stage positions were not given."
    prepared = "staining or the microscope" if in_fields else "preparation or the measurement"
    lines = [
        (new_kinds, asked),
        (True, "Whether something changed that you did not measure."),
        (True, f"Whether the {prepared} changed slowly between repeats, batches or plates."),
        (in_fields and setup.acquisition_order_col is None, slowly),
        (in_fields and setup.stage_cols is None, alike),
    ]
    return [line for told, line in lines if told], _NEW_KINDS if new_kinds else ""


def _rules(setup: Any, undefined: Sequence[str] = ()) -> str:
    """The stopping rules in words; a rule that is not a ``SamplingStrategy`` (it has no
    policies to describe) by its name, and any error of a strategy's label raises."""
    unit = resolve_observation_unit(setup.observation_unit)[0]
    rules = [
        (rule_label(rule, unit) or rule.name)
        if isinstance(rule, SamplingStrategy)
        else str(getattr(rule, "name", type(rule).__name__))
        for rule in setup.stopping_rules()
    ]
    return listing([r for r in rules if r not in undefined], 4)


def what_checked(
    setup: Any, undefined: Sequence[str] = (), unpaired: str | None = None, in_fields: bool = True
) -> list[str]:
    """What the run checked, one short line each (the declaration in words); a stopping rule
    in ``undefined`` (its labels) did not apply to these observations and is said apart;
    ``unpaired``: the code of the pairing refused, when the conditions were screened over the
    whole table (owner decision 68); without ``in_fields`` no stopping rule was assessed."""
    unit = setup.unit_words
    lines = [
        f"Readout: {setup.readout}; its mean over all {unit} is the summary compared."
        if setup.readout is not None
        else "Readout: none; the other feature tables are compared whole (no explainable "
        "features, so the mean-precision rules are not applicable)."
    ]
    features = tuple(setup.columns)
    if len(features) > 1:
        lines.append(f"Features: {count(len(features), 'feature')} ({listing(list(features), 6)}).")
    several = controls_sentence(setup)
    lines += _control_lines(setup, several, unpaired)
    tolerances = " and ".join(rate(t) for t in setup.tolerances)
    if setup.mean_target and in_fields:
        lines.append(
            f"Precision asked: the mean of {setup.readout} within {tolerances} of its value "
            "(judged on held-back fields by optimise; the stopping rules stop when its standard "
            "error is a set share of the mean)."
        )
    if setup.fingerprint:
        named = "; ".join(plain(c) for c in setup.fingerprint)
        lines.append(f"Fingerprint: {named}.")
    lines += _values_line(setup, several)
    if in_fields and (rules := _rules(setup, undefined)):
        lines.append(f"Stopping rules checked: {rules}.")
    if undefined:
        lines.append(
            f"Not applicable to {unit}: {listing(list(undefined), 3)} (it counts objects such "
            "as cells), so it was not used."
        )
    missing = not_declared(setup)
    if missing:
        lines.append(f"Not declared, so not checked: {listing(missing, 6)}.")
    return lines


def _control_lines(setup: Any, several: str, unpaired: str | None = None) -> list[str]:
    """The controls checked: several, each with its conditions (``several``), or the negative
    one, and the positive one; with ``unpaired`` (see ``what_checked``), over the whole table."""
    lines = []
    control = (setup.single_control or {}).get("condition")
    if several:  # several controls, each with its conditions (owner, 2026-10-05)
        lines.append(f"{several}.")
    elif control is not None and unpaired is not None:
        why = f"the biological repeats could not be paired with it ({unpaired})"
        why = not_paired(unpaired) if declared_unpaired(unpaired) else why
        lines.append(
            f"Negative control: {control}; every condition is compared with it over the whole "
            f"table: {why}."
        )
    elif control is not None:
        lines.append(
            f"Negative control: {control}; every condition is compared with it, within each "
            "biological repeat."
        )
    if setup.positive is not None:
        lines.append(
            f"Positive control: {dict(setup.positive.selector).get('condition', '')}; it checks "
            "that the features see a change."
        )
    return lines


def _values_line(setup: Any, several: str) -> list[str]:
    """The values the figures and tests read, as a line; none without a readout."""
    if several and setup.normalize:
        return [
            (
                "Values: each condition divided by its own control's mean in its repeat for the "
                "figures; levels across experiments are read on the raw values."
            )
        ]
    if setup.readout is not None:
        return [
            "Values: divided by each repeat's control mean."
            if setup.normalize
            else "Values: as measured (the tests between conditions also use them normalised)."
        ]
    return []


def not_declared(setup: Any) -> list[str]:
    """What the setup does not declare, so the report does not check."""
    missing = []
    if setup.positive is None:
        missing.append("a positive control")
    if not setup.fingerprint:
        missing.append("a phenotypic fingerprint")
    if setup.rare is None:
        missing.append("a rare population")
    if setup.acquisition_order_col is None and setup.stage_cols is None:
        missing.append("the acquisition order and stage positions")
    return missing


def _resolution(contrast: Any, single_repeat: bool = False, project: bool = True) -> list[str]:
    """Whether the fields acquired show each comparison, and what more would (``project``: else
    ``NOT_PROJECTED``); what a comparison is, per repeat, is said once, in the card's "?"."""
    rows = _table(contrast)
    if rows.empty:
        return []
    _, fields = field_words(contrast)
    resolved = int(rows["resolved"].sum())
    small, beyond = small_and_beyond(rows)
    needing = _needing(rows)
    answered = resolved + small
    verdict = "Yes" if answered == len(rows) else ("Partly" if answered else "Not yet")
    whole = contrast.settings.get("repeat_col") is None
    where = "within the biological repeat" if single_repeat else "within each biological repeat"
    where = "over the whole table" if whole else where
    lines = [
        (
            f"Enough {fields} to compare with the control? {verdict}: {where}, the "
            f"{fields} imaged show the difference from the control in {resolved} of "
            f"{count(len(rows), 'comparison')}."
        )
    ]
    if small:
        lines.append(
            f"In {count(small, 'comparison')} {SMALL}: the interval leaves no room for more, "
            "which is an answer too."
        )
    if len(needing):
        here = "" if whole else " in that repeat"
        said = fields_sentence(needing, fields, here) if project else NOT_PROJECTED
        lines.append(
            units_said(
                f"{count(len(needing), 'comparison')} not settled, the interval still includes 0: "
                f"{said}.",
                contrast,
            )
        )
    if beyond:
        lines.append(f"{count(beyond, 'comparison')} not settled: {not_settled(fields)}.")
    wells = int(between_wells(rows).sum())
    if wells:
        lines.append(
            units_said(
                f"In {count(wells, 'comparison')} {WELLS_DIFFER}: {MORE_WELLS} would help. "
                f"{REPEATS_ANSWER}",
                contrast,
            )
        )
    if _unassessed(rows):
        lines.append(
            f"In {count(_unassessed(rows), 'comparison')} there are "
            f"{unassessed_reason(rows, fields)}: not assessable."
        )
    return lines


def _precision(sufficiency: Any, readout: str, fields: str, now: Any = None) -> list[str]:
    tallies = rule_tallies(sufficiency) if sufficiency else []
    data = [t for t in tallies if t["data_rule"]]
    if not data:
        return []
    word = group_word(sufficiency)
    defined = answering_first(tallies, several_per_field(sufficiency))
    lines = []
    novel = [t for t in tallies if t["label"].startswith("nothing new")]
    if defined:
        first = defined[0]
        met, groups = first["met"], first["groups"]
        line = (
            f"Enough to pin down each {word}'s own mean of {readout}? The {first['label']}, "
            f"{met_where(first, word)}."
        )
        if met < groups:
            line += (
                " A different goal from the comparison: it matters when the value of a mean is "
                f"reported, not for comparing conditions; more {fields} per {word} is the lever."
            )
        lines.append(f"{line} {now_line(now, readout, word, fields)}".rstrip())
    if novel:
        t = novel[0]
        lines.append(
            f"Enough to have seen every phenotype? '{t['label']}' "
            f"{met_where(t, word)} (the numbers below)."
        )
    return lines


def enough_reading(result: Any) -> list[str]:
    """ "Did I sample enough?" in plain sentences, one question each: enough to compare with
    the control, to pin down each well's mean, to have seen every phenotype; each with its
    lever."""
    results = getattr(result, "results", {}) or {}
    contrast = results.get("contrast")
    lines = _resolution(contrast) if has_resolution(contrast) else []
    fields = field_words(contrast)[1] if contrast is not None else "fields"
    return lines + _precision(
        results.get("sufficiency"), result.setup.readout, fields, results.get("precision_now")
    )


@lru_cache(maxsize=8)
def _numbered(units: str, one: str, in_fields: bool) -> dict[str, str]:
    """Each numbered title of the text report, to its title here (unnumbered), in the words
    of the report's observations."""
    names = {}
    titles = titles_for(units, one, in_fields)
    for key, title in [*questions_for(units), *short_questions_for(units).items()]:
        plain = re.sub(r"^(\d\.|Foundation[.:])\s*", "", title)
        names[title] = titles.get(_INSIDE.get(key, key), plain[:1].upper() + plain[1:])
    return names


@lru_cache(maxsize=8)
def _title_pattern(units: str, one: str, in_fields: bool) -> re.Pattern:
    names = _numbered(units, one, in_fields)
    return re.compile("|".join(re.escape(t) for t in sorted(names, key=len, reverse=True)))


_NUMBER_KEYS = {title.split(".")[0]: key for key, title in QUESTIONS if title[:1].isdigit()}
_QUESTION = re.compile(r"\b[Qq]uestion (\d)\b")
_FOUNDATION = re.compile(r"\b(?:the )?Foundation\b")


def unnumbered(markup: str, units: str = "cells", one: str = "cell", in_fields: bool = True) -> str:
    """``markup`` with the text report's numbered titles and "question N" given the titles of
    this page (``titles_for``), which has no numbers."""
    named = (units, one, in_fields)
    names, titles = _numbered(*named), titles_for(*named)
    markup = _title_pattern(*named).sub(lambda m: html.escape(names[m.group(0)]), markup)

    def title(match: re.Match) -> str:
        key = _NUMBER_KEYS.get(match.group(1))
        name = titles.get(_INSIDE.get(key, key))
        return f"\u201c{html.escape(name)}\u201d" if name else match.group(0)

    enough = html.escape(titles["enough"])
    return _QUESTION.sub(title, _FOUNDATION.sub(f"\u201c{enough}\u201d", markup))
