"""The card "Any issues with your measurements?" of the HTML report (private;
``html_report``): the measured values of single fields, as quality control, then what the checks
of the tables found; and apart from it the fields holding a new kind of observation.

``flagged_fields``: the fields and why, the integrity's (a copy), the acquisition anomalies'
(unusual values) and the inspection's but its new states, which have a card of their own (owner,
2026-10-06, audit 10): exploratory, to look at, never to remove. The answers are ``_said``'s, in
the words of ``answers.fields``.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from .._wording import percent
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..retrospective.inspection_text import _elsewhere, _fields, _keys, _skipped, field_group
from ..sampling_unit.acquisition import ANOMALY_Z, difference_words
from ._before_compare import todo_table
from ._html_next import fields_next
from ._html_tabs import folded_rows
from .answers.fields import REASONS, unusual

# The fields shown first; the others behind a button.
FIRST_FIELDS = 10


class Flag(NamedTuple):
    """One field listed: its name, why and its identity, its values of the field key (None when it
    must not be offered for removal)."""

    field: str
    why: str
    identity: tuple[Any, ...] | None


def flagged_fields(result: Any) -> tuple[list[Flag], list[str]]:
    """The fields to look at, quality control (see the module), one ``Flag`` per field and
    reason, and the columns of their identities."""
    results = getattr(result, "results", {}) or {}
    integrity, key = results.get("integrity"), []
    copies = _copies(integrity)
    flags: list[Flag] = []
    anomalies, inspection = results.get("acquisition"), results.get("inspection")
    if anomalies is not None and anomalies.found:
        key = list(anomalies.settings["fov_key"])
        flags += [_anomaly(row, key) for row in anomalies.fields.to_dict("records")]
    if inspection is not None and not inspection.fovs.empty:
        found, key = _inspected(inspection)
        flags += found
    columns = integrity.settings.get("field_columns", []) if integrity is not None else []
    key = key or list(columns)
    if list(columns) != key:  # its identities are of another key: named, never in the code
        copies = [flag._replace(identity=None) for flag in copies]
    return copies + flags, key


def _copies(integrity: Any) -> list[Flag]:
    """The integrity's fields. Of a pair of copies one is the original: the identity, for the
    code, is the other's (the copy), its typed key and never one parsed back from its label."""
    flags: list[Flag] = []
    if integrity is None or not len(integrity.findings):
        return flags
    labels, typed = (integrity.settings.get(k, {}) for k in ("field_labels", "field_keys"))
    for finding in integrity.findings.itertuples():
        field = labels.get(finding.field, finding.field)
        other = labels.get(finding.other_field, finding.other_field)
        same = isinstance(other, str) and other and other != field
        why = REASONS["copied"].format(field=other if same else "the same field, twice")
        flags.append(Flag(str(field), why, typed.get(str(finding.other_field))))
    return flags


def _anomaly(row: dict[str, Any], key: list[str]) -> Flag:
    why = unusual(row["feature"], row["z"], difference_words(row, fold=False))
    return Flag(str(row["field"]), why, tuple(row[c] for c in key))


def _inspected_words(row: dict[str, Any]) -> str:
    """Why the inspection lists a field: its number of observations, or its weight."""
    if row["reason"] == "count":
        cells, others = str(row["detail"]).split("; ")
        return REASONS["number"].format(cells=cells, others=re.findall(r"[\d.]+", others)[-1])
    if row["reason"] == "influence":
        return REASONS["moves"].format(percent=percent(abs(row["value"])))
    return str(row["detail"])


def _inspected(inspection: Any) -> tuple[list[Flag], list[str]]:
    """The inspection's fields, but for their new states, and their key."""
    groups, fov_key, _ = _keys(inspection)
    key = [*groups, *fov_key]
    flags = []
    for group, name, own in _fields(inspection):
        label = " · ".join(p for p in (field_group(inspection, group) if groups else "", name) if p)
        own = own[own["reason"] != "new state"]
        # Flagged only for cells of the declared rare label: biology, never an artefact.
        labelled = own["detail"].astype(str).str.contains("(all labelled", regex=False).all()
        for row in own.to_dict("records"):
            identity = None if labelled else tuple(row[c] for c in key)
            flags.append(Flag(label, _inspected_words(row), identity))
    return flags, key


def fields_table(rows: Sequence[tuple[str, str]], annotate: Callable[[str], str]) -> str:
    """One row per field with why, sortable."""
    body = "".join(
        f"<tr><td>{html.escape(field)}</td><td>{annotate(html.escape(why))}</td></tr>"
        for field, why in rows
    )
    inside = f"<thead><tr><th>field</th><th>why</th></tr></thead><tbody>{body}</tbody>"
    return folded_rows(inside, len(rows), "fields", "fields", FIRST_FIELDS)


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
    tables: Sequence[tuple[str, str]],
    annotate: Callable[[str], str],
    unnamed: bool | None = None,
) -> tuple[str, str]:
    """The card's tables, the fields then what is to check in the ``tables``, and its Details, with
    the code that leaves fields out (``unnamed``: ``fields_next``'s)."""
    flags, key = flagged_fields(result)
    results = result.results or {}
    identities = given_identities(result, [f.identity for f in flags if f.identity], key)
    view = fields_table([(f.field, f.why) for f in flags], annotate) if flags else ""
    if tables:
        rows = [(html.escape(what), html.escape(todo)) for what, todo in tables]
        view += todo_table(rows, "In the tables", "What to do")
    details = _unusual_words(results.get("acquisition")) + _not_judged(results.get("inspection"))
    return view, details + fields_next(identities, key, unnamed)
