"""What a report answers, section by section (private; the page and the text report).

``said`` makes every answer once, as ``Answered`` (``Report.said``), in the words of ``answers``
and no other; the page and the text report both read it. Nothing is calculated here: the numbers
are the results'. ``words_of`` names what was measured from what was registered.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._gels import partly_apart
from .._identity import identity_key
from .._plain_words import named
from .._style import Status, wrap
from .._style import table as text_table
from .._wording import listing
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit.repeats_verdict import CONFIRMED, repeats_verdict
from ._acquisition_gap import NAME as GAP
from ._before_compare import finding_rows, unchecked_images
from ._cells_per_field import lost_cells
from ._flagged_fields import Flag, flagged_fields, new_kinds
from ._populations import none_apart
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
    overall,
    overview,
    plan,
    short,
)
from .answers.compared import nothing_compared
from .answers.sections import SECTIONS
from .answers.words import Words, about

# The conditions named in a line; the CSV file and the page have every one.
NAMED = 12
# The rows of the text report's table; the CSV file has every one.
LISTED = 20

Lines = Sequence[tuple[str, list[str]]]


class Said(NamedTuple):
    """One section's answer, its status (None: the section has no badge) and, where each
    condition has its own, the condition's name with its sentences."""

    text: str
    status: Status | None = None
    lines: Lines = ()


@dataclass(frozen=True)
class Answered:
    """What a report says, made once: the ``sections`` by key (``answers.sections``), in
    ``words``; the conditions compared (``groups``, in the order of the page), the ``fields``
    to look at with the columns of their identities, what to check in the ``tables`` with what to
    do, and the fields with ``new_kinds`` (None: not asked for)."""

    words: Words
    sections: dict[str, Said]
    groups: list[conditions.Group]
    fields: tuple[list[Flag], list[str]]
    tables: list[tuple[str, str]]
    new_kinds: list[tuple[str, str]] | None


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
        alone=in_fields and held > 0 and held == filled,
        plotted=bool(setup.columns),
    )


def table_of(results: Mapping[str, Any]) -> pd.DataFrame | None:
    """The answers of each feature and condition; None without a comparison."""
    answers = results.get("answers")
    return None if answers is None or not len(answers.table) else answers.table


def conditions_of(results: Mapping[str, Any]) -> int:
    """How many conditions the data hold."""
    seen = results.get("overview")
    return 0 if seen is None else int(seen.counts.get("conditions") or 0)


def _controls(results: Mapping[str, Any], setup: Any) -> list[Any]:
    """The controls compared with, else the one declared."""
    contrast = results.get("contrast")
    held = [] if contrast is None else contrast.table.get("control_condition", ())
    if contrast is None and (table := table_of(results)) is not None:  # embeddings alone
        held = table["control"]
    return list(dict.fromkeys(held)) or list((setup.single_control or {}).values())


def _imaged(words: Words, results: Mapping[str, Any], setup: Any) -> Said:
    """“What did I image?”."""
    seen = results.get("overview")
    if seen is None:
        return Said("")
    known_empty = not seen.settings.get("fovs_from_observations")
    names = [CONDITION_COLUMN, REPEAT_COLUMN]
    own = seen.layout.groupby(names[0])[names[1]].nunique() if {*names} <= {*seen.layout} else ()
    controls = _controls(results, setup)
    said = overview.answer(words, seen.counts, controls, known=known_empty, own=list(own))
    return Said(said)


def in_tables(words: Words, results: Mapping[str, Any]) -> list[tuple[str, str]]:
    """What the checks of the tables found and what to do about it. Copied fields are in the
    list of the fields."""
    seen = results.get("overview")
    if seen is None:
        return []
    found = [
        (
            named(p.title, words.one, words.many),
            fields.TEXT.tables[fields.CODES.get(p.code, "other")],
        )
        for p in seen.warnings
    ]
    for name, said in seen.value_checks:
        todo = fields.TEXT.tables[fields.CHECKS.get(name, "other")]
        found.append((f"{name}: {said.split('; ')[0]}", todo))
    contrast = results.get("contrast")
    for gap in contrast.settings.get("acquisition_gaps", []) if contrast is not None else []:
        pair = listing([str(c) for c in gap["controls"]])
        said = f"{GAP}: {pair}, {gap['fold']:.3g} times in {gap['feature']}"
        found.append((said, fields.TEXT.tables["controls"]))
    return [(said, words(todo)) for said, todo in found]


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
    state = "none" if not several else "none apart" if none_apart(found) else "found"
    status = Status.CAUTION if several else Status.NOT_ASSESSED  # exploratory: never ✅
    return Said(groups.answer(words, state, len(several)), status)


def _in_new_kinds(words: Words, results: Mapping[str, Any], listed: int) -> Said:
    """“Do some fields hold a new kind?”."""
    marked, settings = results["inspection"].fovs, results["inspection"].settings
    # Groups too small to look in are not groups without a new kind.
    informative = not settings.get("uninformative_novelty") and settings.get("n_fovs_judged") != 0
    held = int(marked.loc[marked["reason"] == "new state", "value"].sum()) if listed else 0
    every = not settings.get("skipped_novelty")
    status = None if informative or listed else Status.NOT_ASSESSED
    return Said(groups.new_kind(words, listed, held, informative, every), status)


def _share(words: Words, results: Mapping[str, Any], setup: Any, condition: Any) -> str:
    """The share of the declared rare observations of one condition; empty without."""
    discovery = results.get("discovery")
    shares = {} if discovery is None else discovery.settings.get("shares") or {}
    if not shares:
        return ""
    tests, key = discovery.tests, identity_key(condition)  # condition 1 is not condition "1"
    named = tests["condition"].map(lambda name: identity_key(name) == key).astype(bool)
    mine = tests[tests["feature"].eq(discovery.settings["share"]) & named]
    if mine.empty or mine["p_paired"].isna().all():
        return ""
    row: Any = next(mine.itertuples())
    pair = row.condition, row.control_condition
    held = tuple(shares.get(name, np.nan) for name in pair)
    counted = row.lower, row.higher, row.repeats
    verdict = repeats_verdict(row.p_paired, *counted, row.confirmed)  # as every feature
    return conditions.share(words, setup.rare_label, pair, held, verdict == CONFIRMED)


def _by_condition(
    words: Words, results: Mapping[str, Any], setup: Any, held: Iterable[conditions.Group]
) -> Lines:
    """“Do the features differ between conditions?”: each condition with its answers; what is said
    of a condition is said once, beside its features."""
    lost, seen, said = lost_cells(results), set(), []
    gels = partly_apart(getattr(results.get("discovery"), "settings", None))
    for group in held:
        lines = [conditions.answer(words, group)]
        if group.condition not in seen:
            lines.append(_share(words, results, setup, group.condition))
            if group.condition in lost:
                lines.append(conditions.per_field(words, lost[group.condition]))
            if group.condition in gels:
                lines.append(conditions.gels(words, group.condition, gels[group.condition]))
        seen.add(group.condition)
        said.append((group.name, [line for line in lines if line]))
    return [*said, *((name, [conditions.TEXT.undeclared]) for name in _undeclared(results))]


def _undeclared(results: Mapping[str, Any]) -> list[str]:
    """The conditions that are under none of the controls that were named."""
    settings = getattr(results.get("contrast"), "settings", {})
    return [str(name) for name in settings.get("undeclared") or []]


def _differ(
    words: Words, results: Mapping[str, Any], setup: Any, held: list[conditions.Group]
) -> Said:
    """“Do the features differ between conditions?”: a line for all, and each condition."""
    table = table_of(results)
    if table is None:
        return Said(nothing_compared(words, conditions_of(results)), Status.NOT_ASSESSED)
    lines, parts = _by_condition(words, results, setup, held), conditions.together(words, held)
    more = [words(conditions.TEXT.more, n=len(parts) - NAMED)] if len(parts) > NAMED else []
    shares = [_share(words, results, setup, name) for name in {g.condition: 0 for g in held}]
    lost, left = lost_cells(results), _undeclared(results)
    each = [conditions.per_field(words, *lost.values())] if lost else []
    each += [f"{listing(left, conditions.MANY)}: {conditions.TEXT.undeclared}"] if left else []
    gels = partly_apart(getattr(results.get("discovery"), "settings", None))
    each += [conditions.gels(words, name, repeats) for name, repeats in gels.items()]
    text = " ".join([*parts[:NAMED], *more, *filter(None, shares), *each])
    return Said(text, conditions.status(table), lines)


def _imaged_enough(
    words: Words, results: Mapping[str, Any], held: Iterable[conditions.Group]
) -> Said:
    """“Did I image enough?”: a line for all, and each condition."""
    answers, table = results.get("answers"), table_of(results)
    if table is not None:
        lines = [(g.name, [enough.line(words, g.rows, g.word)]) for g in held]
        return Said(enough.line(words, table, "result"), enough.status(table), lines)
    if answers is None:
        return Said(enough.TEXT.answers["no control"], Status.NOT_ASSESSED)
    return Said(enough.precise(words, answers.needs), enough.precise_status(answers.needs))


def _to_add(words: Words, answers: Any, held: Sequence[conditions.Group]) -> Said:
    """What to add for every condition, then for each, with the repeats that the next experiment is
    said for."""
    planned = np.nan if answers is None else next_time.planned(answers.needs, answers.table)
    # The condition is named after the lines are compared.
    same = [g.rows.assign(condition="the condition") for g in held]
    said = [plan.lines(words, rows, g.word, planned) for rows, g in zip(same, held, strict=True)]
    every, own = plan.by_condition(said)
    named = [
        " ".join(about(line, g.rows["condition"].iloc[0]) for line in lines)
        for lines, g in zip(own, held, strict=True)
    ]
    left = [(g.name, [line or plan.TEXT.nothing_more]) for g, line in zip(held, named, strict=True)]
    return Said(every, lines=left if any(named) else ())


def _positive(setup: Any) -> Any:
    """The condition named as the positive control; None without one."""
    selector = dict(setup.positive.selector) if setup.positive is not None else {}
    condition = selector.get(CONDITION_COLUMN)
    single = len(selector) == 1 and not isinstance(condition, list | tuple | set)
    return condition if single else None


def _known_effect(words: Words, results: Mapping[str, Any], setup: Any) -> Said:
    """“Would I see a known effect?”."""
    positive = _positive(setup)
    if setup.positive is not None and positive is None:
        return Said(known.TEXT.answers["not compared"], Status.NOT_ASSESSED)
    return Said(*reversed(known.answer(words, table_of(results), positive)))


def _kinds(words: Words, results: Mapping[str, Any]) -> list[tuple[str, str]] | None:
    """The fields with new kinds; None too when each field holds one observation and none is
    found: a field cannot hold several alike."""
    kinds = new_kinds(results)
    return None if words.alone and not kinds else kinds


def said(result: Any) -> Answered:
    """Every answer of ``result`` (``Report``)."""
    results, setup = result.results, result.setup
    words = words_of(results, setup, result.settings or {})
    answers, table, seen = results.get("answers"), table_of(results), results.get("overview")
    held = [] if table is None else conditions.groups(table)
    flags, tables = flagged_fields(results), in_tables(words, results)
    kinds = _kinds(words, results)
    copies = sum(bool(flag.same_as) for flag in flags[0])
    odd = len({flag.field for flag in flags[0] if not flag.same_as})
    alike, lost = results.get("similarity"), lost_cells(results)
    found, anomalies = results.get("findings"), results.get("acquisition")
    checked = found is not None and found.unknown is None
    listed = len(finding_rows(found, words)) if checked else None
    unchecked = checked and bool(unchecked_images(found))
    following = (
        ""
        if answers is None
        else next_time.answer(words, answers.needs, answers.table, conditions_of(results))
    )
    in_fields = fields.answer(
        words,
        odd,
        0 if seen is None else int(seen.counts.get("fields") or 0),
        features=bool(setup.columns),
        checked="none" if anomalies is None else anomalies.checked,
        tables=len(tables),
        copies=copies,
        most=0 if anomalies is None else anomalies.in_features(fields.MANY_FEATURES),
    )
    if lost:
        in_fields = fields.with_per_field(words, in_fields, len(lost))
    first = {"images": listed or 0, "copies": copies, "fields": odd, "tables": len(tables)}
    sections = {
        "overview": _imaged(words, results, setup),
        "glance": Said(
            short.first_line(words, first, len(lost)),
            lines=[(str(c), [conditions.per_field(words, n)]) for c, n in lost.items()],
        ),
        "chance": Said(short.by_chance(words, table)),
        "before-compare": Said(*reversed(images.answer(words, listed, unchecked))),
        "inspect": Said(*reversed(in_fields)),
        "populations": in_groups(words, results),
        "conditions": _differ(words, results, setup, held),
        "enough": _imaged_enough(words, results, held),
        "plan": _to_add(words, answers, held),
        "next": Said(following),
        "controls": _known_effect(words, results, setup),
        "similar": Said("" if alike is None else overall.similar(words, alike)),
    }
    if kinds is not None:
        sections["new-states"] = _in_new_kinds(words, results, len(kinds))
    return Answered(words, sections, held, flags, tables, kinds)


def _block(lines: list[str]) -> str:
    return "\n".join(wrap(line, 2, hang=4) for line in lines)


def _first(result: Any, key: str) -> str:
    """What ``with_said`` puts first in section ``key`` of the text report."""
    said = _block([result.said.sections[key].text])
    more, similar = "", result.said.sections["similar"].text
    if key == "enough":
        more = _enough_text(result.said, table_of(result.results))
    elif key == "inspect":
        more = _fields_text(result.said)
    elif key == "conditions":
        chance = result.said.sections["chance"].text
        alike = f"{overall.TEXT.similar_title} {similar}" if similar else ""
        more = _block([line for line in (chance, alike) if line])
    return "\n".join(filter(None, (said, more)))


def without_answer(result: Any, key: str, text: str) -> str:
    """The ``text`` of section ``key`` without what ``with_said`` put first."""
    return text.removeprefix(_first(result, key)).lstrip("\n")


def enough_rows(words: Words, table: pd.DataFrame | None) -> str:
    """“Did I image enough?” of each feature and condition, as a text table: the first ``LISTED``,
    then how many more the CSV file has."""
    if table is None:
        return ""
    rows = [(r.feature, r.condition, enough.answer(words, r)) for r in table.itertuples()]
    said = text_table(rows[:LISTED], ("feature", "condition", words(short.TEXT.heads[1])))
    left = len(rows) - LISTED
    more = words(enough.TEXT.more_rows, n=left, file=ANSWERS_CSV) if left > 0 else ""
    return "\n".join(filter(None, (said, more and f"  {more}")))


def _fields_text(made: Answered) -> str:
    """The lists of “Any issues with your measurements?”, as on the page: the copies, the other
    fields to look at, and those with a new kind."""
    flags, kinds = made.fields[0], made.sections.get("new-states")
    parts = []
    for text, rows, heads in (
        (
            made.words(fields.TEXT.copies_table),
            [(f.field, f.same_as) for f in flags if f.same_as],
            fields.COPIES_HEADS,
        ),
        ("", [(f.field, f.why) for f in flags if not f.same_as], fields.FIELDS_HEADS),
        (kinds.text if kinds else "", made.new_kinds or [], fields.FIELDS_HEADS),
    ):
        if rows:
            left = len(rows) - LISTED
            more = [fields.TEXT.more_rows.format(n=left)] if left > 0 else []
            listed = [text_table(rows[:LISTED], heads), _block(more)]
            parts.append("\n".join(filter(None, (_block([text]) if text else "", *listed))))
    return "\n\n".join(parts)


def _enough_text(made: Answered, table: pd.DataFrame | None) -> str:
    """What the text report says after the answer of “Did I image enough?”: what to add, the next
    experiment and the answer of each result."""
    add = made.sections["plan"]
    lines = [add.text] if add.text else []
    lines += [f"To add: {name}: {line}" for name, (line,) in add.lines[:NAMED]]
    if following := made.sections["next"].text:
        lines.append(short.TEXT.answers["next"].format(next=following))
    return "\n\n".join(filter(None, (_block(lines), enough_rows(made.words, table))))


def with_said(result: Any) -> Any:
    """``result`` whose text report gives the answers of the page: at a glance and first in
    each section, with what to add."""
    document, made = result.document, result.said
    statuses, headlines = dict(document.statuses), dict(document.headlines)
    texts = {"sections": dict(document.sections), "short": dict(document.short)}
    for key, (answer, status, _) in made.sections.items():
        if key not in document.sections:
            continue
        headlines[key] = answer.removesuffix(".")
        statuses[key] = status or statuses.get(key) or Status.NOT_ASSESSED
        first = _first(result, key)
        for text in texts.values():
            if key in text:
                text[key] = f"{first}\n\n{text[key]}"
    titles = {k: made.words(SECTIONS[k].title) for k in SECTIONS if k in document.sections}
    document = replace(document, statuses=statuses, headlines=headlines, titles=titles, **texts)
    said_too = replace(result, document=document)
    vars(said_too)["said"] = made  # of the same results: the page reads this one
    return said_too
