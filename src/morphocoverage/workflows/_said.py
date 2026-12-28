"""What a report answers, section by section (private; the page and the text report).

``words_of`` names what was measured from what was registered; the other functions read the
results and give each section's answer, in the words of ``answers`` and no other. Nothing is
calculated here: the numbers are the results'.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._identity import identity_key
from .._style import Status, wrap
from .._style import table as text_table
from .._wording import listing
from ..metadata import CONDITION_COLUMN
from ..retrospective.inspection_text import _fields, _keys, field_group
from ._acquisition_gap import NAME as GAP
from ._before_compare import finding_rows, unchecked_images
from ._cells_per_field import lost_cells
from ._html_fields import flagged_fields
from ._result_answers import ANSWERS_CSV
from ._sampling_unit import UNIT_KEY, no_field
from .answers import (
    conditions,
    enough,
    fields,
    groups,
    images,
    known,
    next_time,
    overview,
    plan,
    short,
)
from .answers.compared import nothing_compared
from .answers.words import Words

# The conditions named in a line; the CSV file and the page have every one.
NAMED = 12
# The rows of the text report's table; the CSV file has every one.
LISTED = 20


class Said(NamedTuple):
    """One section's answer, and its status (None: the section has no badge)."""

    text: str
    status: Status | None = None


def words_of(results: Mapping[str, Any], setup: Any, settings: Mapping[str, Any]) -> Words:
    """The words of the report for its observations, from what was registered."""
    seen = results.get("overview")
    counts = {} if seen is None else seen.counts
    held, filled = counts.get("objects", 0), counts.get("fields", 0)
    in_fields = not no_field(settings.get(UNIT_KEY))
    return Words(
        setup.unit_word,
        setup.unit_words,
        fields=in_fields,
        wells=bool(counts.get("technical_repeats")),
        alone=in_fields and held > 0 and held == filled and setup.unit_word != "image",
    )


def table_of(results: Mapping[str, Any]) -> pd.DataFrame | None:
    """The answers of each feature and condition; None without a comparison."""
    answers = results.get("answers")
    return None if answers is None or not len(answers.table) else answers.table


def conditions_of(results: Mapping[str, Any]) -> int:
    """How many conditions the data hold."""
    seen = results.get("overview")
    return 0 if seen is None else int(seen.counts.get("conditions") or 0)


def controls_of(results: Mapping[str, Any], setup: Any) -> list[Any]:
    """The controls compared with, else the one declared."""
    contrast = results.get("contrast")
    held = [] if contrast is None else contrast.table.get("control_condition", ())
    return list(dict.fromkeys(held)) or list((setup.single_control or {}).values())


def imaged(words: Words, results: Mapping[str, Any], setup: Any) -> Said:
    """“What did I image?”."""
    seen = results.get("overview")
    if seen is None:
        return Said("")
    known_empty = not seen.settings.get("fovs_from_observations")
    controls = controls_of(results, setup)
    return Said(overview.answer(words, seen.counts, controls, known=known_empty))


def in_images(words: Words, results: Mapping[str, Any]) -> Said:
    """“Any issues with your images?”."""
    found = results.get("findings")
    if found is None or found.unknown is not None:
        return Said(*reversed(images.answer(words, None)))
    unchecked = bool(unchecked_images(found))
    return Said(*reversed(images.answer(words, len(finding_rows(found, words)), unchecked)))


def in_tables(words: Words, results: Mapping[str, Any]) -> list[tuple[str, str]]:
    """What the checks of the tables found and what to do about it. Copied fields are in the
    list of the fields."""
    seen = results.get("overview")
    if seen is None:
        return []
    found = [(p.title, fields.TABLES[fields.CODES.get(p.code, "other")]) for p in seen.warnings]
    for check in seen.value_checks:
        name, _, said = check.partition(": ")
        todo = fields.TABLES[fields.CHECKS.get(name, "other")]
        found.append((f"{name}: {said.split('; ')[0]}", todo))
    contrast = results.get("contrast")
    for gap in contrast.settings.get("acquisition_gaps", []) if contrast is not None else []:
        pair = listing([str(c) for c in gap["controls"]])
        said = f"{GAP}: {pair}, {gap['fold']:.3g} times in {gap['feature']}"
        found.append((said, fields.TABLES["controls"]))
    return [(said, words(todo)) for said, todo in found]


def _judged(results: Mapping[str, Any]) -> str:
    """Whether the fields could be compared in ``all``, ``some`` or ``none`` of the repeats."""
    anomalies = results.get("acquisition")
    held = pd.Series(dtype=float) if anomalies is None else anomalies.groups["judged"]
    enough_fields = held.gt(0)
    return "all" if len(held) and enough_fields.all() else "some" if enough_fields.any() else "none"


def in_measurements(words: Words, result: Any) -> Said:
    """“Any issues with your measurements?”."""
    results, seen = result.results, result.results.get("overview")
    status, said = fields.answer(
        words,
        len({flag.field for flag in flagged_fields(result)[0]}),
        0 if seen is None else int(seen.counts.get("fields") or 0),
        features=bool(result.setup.columns),
        checked=_judged(results),
        tables=len(in_tables(words, results)),
    )
    return Said(said, status)


def in_groups(words: Words, results: Mapping[str, Any]) -> Said:
    """“Are there distinct groups?”."""
    found = results.get("populations")
    if found is None:
        return Said(groups.answer(words, "few features"), Status.NOT_ASSESSED)
    held, settings = found.populations, found.populations.settings
    if not settings.get("observations") and not settings.get("spaces"):
        return Said(groups.answer(words, "missing"), Status.NOT_ASSESSED)
    if not settings.get("clustered", True):
        return Said(groups.answer(words, "few"), Status.NOT_ASSESSED)
    several = held.of_kind("group")
    status = Status.CAUTION if several else Status.NOT_ASSESSED  # exploratory: never ✅
    return Said(groups.answer(words, "found" if several else "none", len(several)), status)


def new_kinds(results: Mapping[str, Any]) -> list[tuple[str, str]] | None:
    """The fields that hold a new kind, ``(field, why)``, those that hold most first; None when
    the check was not asked for."""
    inspection = results.get("inspection")
    if inspection is None or inspection.settings.get("novelty") is None:
        return None
    rows = []
    if not inspection.fovs.empty:
        names, _, _ = _keys(inspection)
        for group, name, own in _fields(inspection):
            own = own[own["reason"] == "new state"]
            if len(own):
                where = field_group(inspection, group) if names else ""
                label = " · ".join(p for p in (where, name) if p)
                rows.append((label, "; ".join(own["detail"]), float(own["value"].sum())))
    return [row[:2] for row in sorted(rows, key=lambda row: -row[2])]


def in_new_kinds(words: Words, results: Mapping[str, Any], listed: int) -> Said:
    """“Do some fields hold a new kind?”."""
    settings = results["inspection"].settings
    informative = not settings.get("uninformative_novelty")
    chance = settings.get("new_state_by_chance")
    return Said(groups.new_kind(words, listed, chance, informative))


def grouped(results: Mapping[str, Any], order: list[str] | None = None) -> list[conditions.Group]:
    """The conditions compared, in the order of the page."""
    table = table_of(results)
    return [] if table is None else conditions.groups(table, order or [])


def _named(tests: pd.DataFrame, condition: Any) -> pd.Series:
    key = identity_key(condition)  # condition 1 is not condition "1"
    return tests["condition"].map(lambda name: identity_key(name) == key).astype(bool)


def _candidates(results: Mapping[str, Any], condition: Any) -> tuple[int, int] | None:
    """How many features are candidates in ``condition``, of how many the test was run for."""
    tests = getattr(results.get("discovery"), "tests", None)
    if tests is None or not len(tests):
        return None
    mine = tests[_named(tests, condition)]
    run = mine[mine["q_cells"].notna()]
    return (int(run["passes"].fillna(False).astype(bool).sum()), len(run)) if len(run) else None


def _whole_p(results: Mapping[str, Any], group: conditions.Group) -> float:
    whole = results.get("whole_table")
    if not group.whole or whole is None:
        return np.nan
    row: Any = next(group.rows.itertuples())
    mine = whole.tests[_named(whole.tests, row.condition) & whole.tests["table"].eq(row.feature)]
    return float(mine["p_repeats"].iloc[0]) if len(mine) else np.nan


def _share(words: Words, results: Mapping[str, Any], setup: Any, group: Any) -> str:
    """The share of the declared rare observations of one condition; empty without."""
    discovery = results.get("discovery")
    shares = {} if discovery is None else discovery.settings.get("shares") or {}
    if not shares:
        return ""
    tests = discovery.tests
    mine = tests[tests["feature"].eq(discovery.settings["share"]) & _named(tests, group.condition)]
    if mine.empty or mine["p_paired"].isna().all():
        return ""
    row: Any = next(mine.itertuples())
    named = row.condition, row.control_condition
    held = tuple(shares.get(name, np.nan) for name in named)
    return conditions.share(words, setup.rare_label, named, held, bool(row.confirmed))


def by_condition(
    words: Words, results: Mapping[str, Any], setup: Any, order: list[str] | None = None
) -> list[tuple[str, list[str]]]:
    """“Do the conditions differ?”: each condition with its answers."""
    lost, seen, said = lost_cells(results), set(), []
    for group in grouped(results, order):
        named = results if group.condition not in seen else {}
        lines = [
            conditions.answer(
                words,
                group,
                None if group.whole else _candidates(results, group.condition),
                _whole_p(results, group),
            )
        ]
        if named:
            lines.append(_share(words, results, setup, group))
            if group.condition in lost:
                lines.append(conditions.per_field(words, *lost[group.condition]))
        seen.add(group.condition)
        said.append((group.name, [line for line in lines if line]))
    return said


def differ(words: Words, results: Mapping[str, Any], setup: Any) -> Said:
    """“Do the conditions differ?” in a line."""
    table = table_of(results)
    if table is None:
        return Said(nothing_compared(words, conditions_of(results)), Status.NOT_ASSESSED)
    parts = [f"{name}: {' '.join(said)}" for name, said in by_condition(words, results, setup)]
    more = [f"And {len(parts) - NAMED} more."] if len(parts) > NAMED else []
    return Said(" ".join([*parts[:NAMED], *more]), conditions.status(table))


def imaged_enough(words: Words, results: Mapping[str, Any]) -> Said:
    """“Did I image enough?” in a line."""
    answers, table = results.get("answers"), table_of(results)
    if table is not None:
        return Said(enough.line(words, table, "result"), enough.status(table))
    if answers is None:
        return Said(enough.ANSWERS["no control"], Status.NOT_ASSESSED)
    return Said(enough.precise(words, answers.needs), None)


def enough_rows(words: Words, results: Mapping[str, Any]) -> str:
    """“Did I image enough?” of each feature and condition, as a text table: the first ``LISTED``,
    then how many more the CSV file has."""
    held = table_of(results)
    if held is None:
        return ""
    rows = [(r.feature, r.condition, enough.answer(words, r)) for r in held.itertuples()]
    said = text_table(rows[:LISTED], ("feature", "condition", words(short.HEADS[1])))
    left = len(rows) - LISTED
    more = words(enough.MORE_ROWS, n=left, file=ANSWERS_CSV) if left > 0 else ""
    return "\n".join(filter(None, (said, more and f"  {more}")))


def next_experiment(words: Words, results: Mapping[str, Any]) -> Said:
    """“How should I plan the next experiment?”."""
    answers = results.get("answers")
    return Said("" if answers is None else next_time.answer(words, answers.needs, answers.table))


def positive_of(setup: Any) -> Any:
    """The condition named as the positive control; None without one."""
    selector = dict(setup.positive.selector) if setup.positive is not None else {}
    condition = selector.get(CONDITION_COLUMN)
    single = len(selector) == 1 and not isinstance(condition, list | tuple | set)
    return condition if single else None


def known_effect(words: Words, results: Mapping[str, Any], setup: Any) -> Said:
    """“Would I see a known effect?”."""
    if setup.positive is not None and positive_of(setup) is None:
        return Said(known.ANSWERS["not compared"], Status.NOT_ASSESSED)
    return Said(*reversed(known.answer(words, table_of(results), positive_of(setup))))


def to_add(words: Words, results: Mapping[str, Any]) -> list[tuple[str, str]]:
    """What to add, condition by condition."""
    return [
        (g.name, plan.line(words, g.rows, "embedding" if g.whole else "feature"))
        for g in grouped(results)
    ]


def said(result: Any) -> dict[str, Said]:
    """The answer of every section of ``result`` (``Report``) that the text report has too."""
    results, setup = result.results, result.setup
    words = words_of(results, setup, result.settings or {})
    return {
        "inspect": in_measurements(words, result),
        "populations": in_groups(words, results),
        "conditions": differ(words, results, setup),
        "enough": imaged_enough(words, results),
        "controls": known_effect(words, results, setup),
    }


def _block(lines: list[str]) -> str:
    return "\n".join(wrap(line, 2, hang=4) for line in lines)


def without_answer(text: str, answer: str) -> str:
    """The text of a section without the ``answer`` that ``with_said`` put first."""
    return text.removeprefix(_block([answer])).lstrip("\n")


def with_said(result: Any) -> Any:
    """``result`` whose text report gives the answers of the page: at a glance and first in
    each section, with what to add."""
    document, held = result.document, said(result)
    statuses, headlines = dict(document.statuses), dict(document.headlines)
    texts = {"sections": dict(document.sections), "short": dict(document.short)}
    words = words_of(result.results, result.setup, result.settings or {})
    for key, (answer, status) in held.items():
        if key not in document.sections:
            continue
        headlines[key] = answer.removesuffix(".")
        statuses[key] = status or statuses.get(key) or Status.NOT_ASSESSED
        lines = [answer]
        if key == "enough" and (more := to_add(words, result.results)):
            lines += [f"To add: {name}: {line}" for name, line in more[:NAMED]]
        first = _block(lines)
        if key == "enough" and (rows := enough_rows(words, result.results)):
            first += f"\n\n{rows}"
        for text in texts.values():
            if key in text:
                text[key] = f"{first}\n\n{text[key]}"
    return replace(
        result, document=replace(document, statuses=statuses, headlines=headlines, **texts)
    )
