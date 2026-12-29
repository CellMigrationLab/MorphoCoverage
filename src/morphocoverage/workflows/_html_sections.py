"""The page's plain-language pieces on the run (private; ``html_report``): what was checked in
short lines instead of the declaration's sentences (``what_checked``), what it cannot tell
(``limits_lines``), and the text report's titles replaced by the page's (``page_titles``)."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import pandas as pd

from .._style import rule_label
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import count, listing, rate
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN
from ..retrospective.report import questions_for
from ..schema import resolve_observation_unit
from ..strategies.base import SamplingStrategy
from ._contrasts import controls_sentence
from ._fingerprint_space import plain
from .answers import limits
from .answers.sections import SECTIONS
from .answers.words import Words

SAID = limits.TEXT.checked
# The questions of the text report that the page answers inside another section.
_INSIDE = {
    "unit": "enough",
    "profile": "enough",
    "next_time": "next",
    "bought": "next",
    "effort": "next",
    "order": "next",
}
_NEW_KINDS = """<h3>Check for new kinds of {many}</h3><pre><code>\
from dataclasses import replace
from morphocoverage.workflows import default_novelty, html_report, report

setup = replace(result.setup, novelty=default_novelty(result.setup.features))
result = report(objects, fovs, setup, integrity=True)
html_report(result, objects, fovs, "report_with_new_kinds")</code></pre>
<p>With a settings file: write <code>new_kinds = true</code> under <code>[entry]</code>.</p>
<p>“New” means: at least 3 similar {many} that no other field shows. Small groups that vary normally
are often missed. The program warns about this.</p>"""


def same_wells(fovs: pd.DataFrame) -> bool:
    """Whether each condition is in the same wells in every repeat (of two or more)."""
    keys = [CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN]
    if any(key not in fovs for key in keys) or fovs[REPEAT_COLUMN].nunique() < 2:
        return False
    held = fovs.groupby(keys[:2], sort=False)[keys[2]].agg(frozenset)
    return bool(held.groupby(level=0).nunique().eq(1).all())


def limits_lines(
    setup: Any, words: Words, fovs: pd.DataFrame, mapped: bool
) -> tuple[list[str], str]:
    """What the report cannot tell (``answers.limits``), and the code that asks for new kinds
    when they were not looked for; ``mapped``: the page has the maps."""
    asked, named = setup.novelty is not None, bool(setup.features)
    lines = limits.lines(
        words,
        same_wells=words.wells and same_wells(fovs),
        order=setup.acquisition_order_col is not None,
        positions=setup.stage_cols is not None,
        new_kinds=asked,
        features=named,
        mapped=mapped,
    )
    code = _NEW_KINDS.replace("{many}", html.escape(words.many))
    return lines, code if words.fields and not words.alone and named and not asked else ""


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
    setup: Any,
    undefined: Sequence[str] = (),
    unpaired: str | None = None,
    in_fields: bool = True,
    imaged: bool = True,
) -> list[str]:
    """What the run checked, one short line each (the declaration in words); a stopping rule
    in ``undefined`` (its labels) did not apply to these observations and is said apart;
    ``unpaired``: the code of the pairing refused, when the conditions were screened over the
    whole table (owner decision 68); without ``in_fields`` no stopping rule was assessed;
    ``imaged``: whether a microscope saw the observations."""
    unit = setup.unit_words
    lines = [
        SAID["no readout" if setup.readout is None else "readout"].format(
            readout=setup.readout, many=unit
        )
    ]
    features = tuple(setup.columns)
    if len(features) > 1:
        n, names = count(len(features), "feature"), listing(list(features), 6)
        lines.append(SAID["features"].format(n=n, names=names))
    several = controls_sentence(setup)
    lines += _control_lines(setup, several, unpaired)
    tolerances = " and ".join(rate(t) for t in setup.tolerances)
    if setup.mean_target and in_fields:
        lines.append(SAID["precision"].format(readout=setup.readout, tolerances=tolerances))
    if setup.fingerprint:
        named = "; ".join(plain(c) for c in setup.fingerprint)
        lines.append(f"Fingerprint: {named}.")
    lines += _values_line(setup, several)
    if in_fields and (rules := _rules(setup, undefined)):
        lines.append(SAID["rules"].format(rules=rules))
    if undefined:
        lines.append(SAID["not applicable"].format(many=unit, rules=listing(list(undefined), 3)))
    missing = not_declared(setup, imaged)
    if missing:
        lines.append(SAID["not declared"].format(what=listing(missing, 6)))
    return lines


def _control_lines(setup: Any, several: str, unpaired: str | None = None) -> list[str]:
    """The controls checked: several, each with its conditions (``several``), or the negative
    one, and the positive one; with ``unpaired`` (see ``what_checked``), over the whole table."""
    lines = []
    control = (setup.single_control or {}).get("condition")
    if several:  # several controls, each with its conditions (owner, 2026-10-05)
        lines.append(f"{several}.")
    elif control is not None and unpaired is not None:
        why = SAID["not paired"].format(code=unpaired)
        why = not_paired(unpaired) if declared_unpaired(unpaired) else why
        lines.append(SAID["negative, unpaired"].format(control=control, why=why))
    elif control is not None:
        lines.append(SAID["negative"].format(control=control))
    if setup.positive is not None:
        positive = dict(setup.positive.selector).get("condition", "")
        lines.append(SAID["positive"].format(control=positive))
    return lines


def _values_line(setup: Any, several: str) -> list[str]:
    """The values the figures and tests read, as a line; none without a readout."""
    if several and setup.normalize:
        return [SAID["own controls"]]
    if setup.readout is not None:
        return [SAID["normalised" if setup.normalize else "raw"]]
    return []


def not_declared(setup: Any, imaged: bool = True) -> list[str]:
    """What the setup does not declare, so the report does not check."""
    missing, said = [], limits.TEXT.undeclared
    if setup.positive is None:
        missing.append(said["positive"])
    if not setup.fingerprint:
        missing.append(said["fingerprint"])
    if setup.rare is None:
        missing.append(said["rare"])
    if imaged and setup.acquisition_order_col is None and setup.stage_cols is None:
        missing.append(said["order"])
    return missing


@lru_cache(maxsize=8)
def _own_titles(words: Words) -> dict[str, str]:
    """Each title of the text report that this page names otherwise, to its title here."""
    titles = {key: words(section.title) for key, section in SECTIONS.items()}
    asked = questions_for(words.many)
    held = {title: titles.get(_INSIDE.get(key, key), title) for key, title in asked}
    held["“The data”"] = f"“{titles['inspect']}”"
    return {title: here for title, here in held.items() if here != title}


def page_titles(markup: str, words: Words) -> str:
    """``markup`` with the text report's titles given as this page's."""
    names = _own_titles(words)
    pattern = "|".join(re.escape(t) for t in sorted(names, key=len, reverse=True))
    return re.sub(pattern, lambda m: html.escape(names[m.group(0)]), markup)
