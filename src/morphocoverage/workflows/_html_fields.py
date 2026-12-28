"""The card "Any issues with your measurements?" of the HTML report (private;
``html_report``): the measured values of single fields, as quality control, then what the checks
of the tables found; and apart from it the fields holding a new kind of observation.

The fields and why are ``_flagged_fields``'s, the answers ``_said``'s, in the words of
``answers.fields``.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from typing import Any

from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..retrospective.inspection_text import _elsewhere, _skipped
from ..sampling_unit.acquisition import ANOMALY_Z
from ._before_compare import todo_table
from ._flagged_fields import Flag
from ._html_next import fields_next
from ._html_tabs import folded_rows

# The fields shown first; the others behind a button.
FIRST_FIELDS = 10


def fields_table(rows: Sequence[tuple[str, str]], annotate: Callable[[str], str]) -> str:
    """One row per field with why, sortable."""
    body = "".join(
        f"<tr><td>{html.escape(field)}</td><td>{annotate(html.escape(why))}</td></tr>"
        for field, why in rows
    )
    inside = f"<thead><tr><th>field</th><th>why</th></tr></thead><tbody>{body}</tbody>"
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
    chance = anomalies.chance()
    return (
        f'<p class="note">Unusual values: {ANOMALY_Z:g} SDs or more from the other fields of the '
        "same condition and repeat. SD is the usual spread between fields. "
        f"{html.escape(chance[:1].upper() + chance[1:])}.</p>"
    )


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
) -> tuple[str, str]:
    """The card's tables, the fields (``flagged``: ``flagged_fields``'s) then what is to check in
    the ``tables``, and its Details, with the code that leaves fields out (``unnamed``:
    ``fields_next``'s)."""
    flags, key = flagged
    results = result.results or {}
    identities = given_identities(result, [f.identity for f in flags if f.identity], key)
    view = fields_table([(f.field, f.why) for f in flags], annotate) if flags else ""
    if tables:
        rows = [(html.escape(what), html.escape(todo)) for what, todo in tables]
        view += todo_table(rows, "In the tables", "What to do")
    details = _unusual_words(results.get("acquisition")) + _not_judged(results.get("inspection"))
    return view, details + fields_next(identities, key, unnamed)
