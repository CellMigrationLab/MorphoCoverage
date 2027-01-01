"""The cards on the images and on the measurements of the HTML report (private;
``html_report``): "Any issues with your images?" (what ``_before_compare`` read), and "Any issues
with your measurements?": the measured values of single fields, as quality control, then what the
checks of the tables found; and apart from it the fields holding a new kind of observation.

The fields and why are ``_flagged_fields``'s, the answers ``_said``'s, in the words of
``answers.fields``.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from typing import Any

from .._style import CAUTION
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..retrospective.inspection_text import _elsewhere, _skipped
from ..sampling_unit.acquisition import ANOMALY_Z
from ._before_compare import Findings, finding_rows, other_notes, unchecked_images
from ._flagged_fields import Flag
from ._html_card import general
from ._html_next import fields_next
from ._html_tabs import folded_rows
from .answers import fields, images
from .answers.words import Words, capital

# The fields shown first; the others behind a button.
FIRST_FIELDS = 10


def _run_it() -> str:
    """How to run preprocessing, for the Details of a card without its results."""
    said = images.TEXT.run_it
    guide = "https://github.com/CellMigrationLab/morphobricks-preprocessing"
    return (
        f"<h3>How to check the images</h3><p>{html.escape(said['why'])}</p>"
        "<pre>morphobricks-preprocessing run EXPERIMENT --output OUTPUT</pre>"
        f"<p>{html.escape(said['then'])}</p>"
        f'<p><a href="{guide}">Guide of morphobricks-preprocessing</a></p>'
    )


def images_body(findings: Findings | None, words: Words) -> tuple[str, str]:
    """The card's table and its Details."""
    if findings is None or findings.unknown is not None:
        if findings is None:
            return "", _run_it()
        lost = "".join(f'<p class="note">{CAUTION} {html.escape(s)}</p>' for s in findings.lost)
        return lost, f"<p>Why: {html.escape(findings.unknown)}.</p>{_run_it()}"
    rows = [
        (html.escape(what), "<br>".join(html.escape(s) for s in where) or "–", html.escape(todo))
        for what, where, todo in finding_rows(findings, words)
    ]
    view = ""
    if rows:
        view = general(images.TEXT.table)
        view += todo_table(rows, "What may be wrong", "Where", "What to do")
    if rows and findings.page is not None:
        view += f"<p>{html.escape(images.TEXT.outlines.format(page=findings.page))}</p>"
    details = not_checked(unchecked_images(findings))
    return view, details + _headed(images.TEXT.said["notes"], other_notes(findings, words))


def not_checked(unchecked: Sequence[str]) -> str:
    """What was not checked, and why, for the Details of a card."""
    return _headed("What was not checked", unchecked)


def _headed(title: str, lines: Sequence[str]) -> str:
    """Lines of text under a heading; empty without any."""
    said = "".join(f"<p>{html.escape(line)}</p>" for line in lines)
    return f"<h3>{html.escape(title)}</h3>{said}" if said else ""


def todo_table(rows: Sequence[Sequence[str]], *heads: str) -> str:
    """A table of what to check (markup)."""
    head = "".join(f"<th>{text}</th>" for text in heads)
    body = "".join(f"<tr>{''.join(f'<td>{cell}</td>' for cell in row)}</tr>" for row in rows)
    return (
        f'<div class="table-wrap"><table class="findings"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def fields_table(
    rows: Sequence[tuple[str, str]],
    annotate: Callable[[str], str],
    heads: tuple[str, str] = fields.FIELDS_HEADS,
) -> str:
    """One row per field with why (or the field it is a copy of), sortable."""
    body = "".join(
        f"<tr><td>{html.escape(field)}</td><td>{annotate(html.escape(why))}</td></tr>"
        for field, why in rows
    )
    head = "".join(f"<th>{text}</th>" for text in heads)
    inside = f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody>"
    return folded_rows(inside, len(rows), "rows", "fields", FIRST_FIELDS)


def given_identities(
    result: Any, identities: list[tuple[Any, ...]], key: list[str]
) -> list[tuple[Any, ...]]:
    """The flagged fields' identities in the tables as given: the report reads conditions and
    repeats by their IDs (``_pairing``), and the code under "Details" runs on the
    user's tables, which hold the folder labels (``settings["folder_labels"]``)."""
    labels = (getattr(result, "settings", None) or {}).get("folder_labels")
    if not labels or CONDITION_COLUMN not in key:
        return identities
    folders = {(c, r): (cf, rf) for c, r, cf, rf in labels}
    at = key.index(CONDITION_COLUMN)
    repeat_at = key.index(REPEAT_COLUMN) if REPEAT_COLUMN in key else None
    given = []
    for identity in identities:
        repeat = None if repeat_at is None else identity[repeat_at]
        found = folders.get((identity[at], repeat))
        if found is None:
            given.append(identity)
            continue
        values = list(identity)
        values[at] = found[0]
        if repeat_at is not None:
            values[repeat_at] = found[1]
        given.append(tuple(values))
    return given


def _unusual_words(anomalies: Any) -> str:
    """What "unusual values" means and how many chance gives, in Details."""
    if anomalies is None or not anomalies.found:
        return ""
    chance = capital(anomalies.chance())
    said = fields.TEXT.unusual.format(usual=f"{ANOMALY_Z:g}", Chance=chance)
    return f'<p class="note">{html.escape(said)}</p>'


def _not_judged(inspection: Any) -> str:
    """What the inspection could not judge, and the fields it lists elsewhere."""
    if inspection is None:
        return ""
    said = [*_skipped(inspection, full=False), *_elsewhere(inspection, 0)]
    return "".join(f"<p>{html.escape(line)}</p>" for line in said)


def fields_body(
    result: Any,
    flagged: tuple[Sequence[Flag], list[str]],
    tables: Sequence[tuple[str, str]],
    annotate: Callable[[str], str],
    unnamed: bool | None = None,
) -> str:
    """The card's Details: the copies, the other fields (``flagged``: ``flagged_fields``'s) and
    what is to check in the ``tables``, then what was not judged and the code that leaves fields
    out (``unnamed``: ``fields_next``'s)."""
    flags, key = flagged
    results = result.results or {}
    identities = given_identities(result, [f.identity for f in flags if f.identity], key)
    view = ""
    if copies := [(f.field, f.same_as) for f in flags if f.same_as]:
        view = general(fields.TEXT.copies_table)
        view += fields_table(copies, str, fields.COPIES_HEADS)
    if others := [(f.field, f.why) for f in flags if not f.same_as]:
        view += general(fields.TEXT.fields_table) + fields_table(others, annotate)
    if tables:
        rows = [(html.escape(what), html.escape(todo)) for what, todo in tables]
        view += general(fields.TEXT.tables_table) + todo_table(rows, "In the tables", "What to do")
    details = _unusual_words(results.get("acquisition")) + _not_judged(results.get("inspection"))
    return view + details + fields_next(identities, key, unnamed)
