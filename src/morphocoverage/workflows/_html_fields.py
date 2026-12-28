"""The card "Which fields have unusual measurements?" of the HTML report (private;
``html_report``): the measured values of single fields, as quality control, and apart from it
the fields holding a new state.

- ``flagged_fields``: the fields and why, the integrity's (a copy), the acquisition anomalies'
  (unusual values) and the inspection's but its new states, which ``new_state_fields`` lists
  apart (owner, 2026-10-06, audit 10): exploratory, to look at, never to remove.
- ``fields_card``: the two cards, the second only with a new state or a reason for none.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from typing import Any, NamedTuple

from .._style import Status
from .._wording import count, listing
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..retrospective.inspection_text import _elsewhere, _fields, _keys, _skipped, field_group
from ..sampling_unit.acquisition import ANOMALY_Z, difference_words
from ..strategies.novelty_null import uninformative_line
from ._before_compare import Checks, Findings, checked_tables
from ._exploratory import exploratory_line
from ._html_next import fields_next
from ._html_render import frame, in_units

NEW_STATES = "new-states"
# The card stands after the groups of cells, or the last of these that the page has.
NEW_STATES_AFTER = ("inspect", "dataset", "populations")
# The fields named in the card itself; the others are in its Details.
FEW_NEW = 5
NEW_STATES_TITLE = "Do some fields hold a new kind of cell?"
NEW_STATES_HELP = (
    "Fields holding a state no other field shows, by the declared definition of new: a rare "
    "phenotype, or an artefact. Exploratory: open their images. They are never removed."
)
# What a field was listed for, and how the card's first line counts the fields listed for it.
COPIED, UNUSUAL, NUMBER, MOVES = "copied", "unusual", "number", "moves"
_COUNTED = {
    COPIED: ("holds data copied from another field", "hold data copied from another field"),
    UNUSUAL: ("has unusual values", "have unusual values"),
    NUMBER: ("has an unusual number of cells", "have an unusual number of cells"),
    MOVES: ("changes the result strongly", "change the result strongly"),
}
_KIND_OF = {"count": NUMBER, "influence": MOVES}


class Flag(NamedTuple):
    """One field listed: its name, why, what for (``_COUNTED``) and its identity, its values of
    the field key (None when it must not be offered for removal)."""

    field: str
    why: str
    kind: str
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
        # The first clause of the detail; the rest is in the full text.
        detail = re.sub(r"\s*\([^)]*\)", "", str(finding.detail).split(": ")[0])
        why = f"{finding.check}: {detail}" + (f" (with {other})" if same else "")
        flags.append(Flag(str(field), why, COPIED, typed.get(str(finding.other_field))))
    return flags


def _anomaly(row: dict[str, Any], key: list[str]) -> Flag:
    side = "above" if row["z"] > 0 else "below"
    why = (
        f"{row['feature']}: {abs(row['z']):.1f} SDs {side} the other fields "
        f"({difference_words(row, fold=False)})"
    )
    return Flag(str(row["field"]), why, UNUSUAL, tuple(row[c] for c in key))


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
            why = re.sub(r"; the median is", " in this field. The median is", str(row["detail"]))
            flags.append(Flag(label, why, _KIND_OF.get(row["reason"], MOVES), identity))
    return flags, key


def new_state_fields(result: Any) -> tuple[list[tuple[str, str]], list[str]]:
    """The fields holding a new state, ``(field, why)``, and why a group lists none (the
    definition not informative at its size): exploratory, to look at, never to remove
    (owner, 2026-10-06, audit 10)."""
    inspection = (getattr(result, "results", {}) or {}).get("inspection")
    if inspection is None:
        return [], []
    rows = []
    if not inspection.fovs.empty:
        groups, _, _ = _keys(inspection)
        for group, name, own in _fields(inspection):
            own = own[own["reason"] == "new state"]
            if len(own):
                group_text = field_group(inspection, group) if groups else ""
                label = " · ".join(p for p in (group_text, name) if p)
                rows.append((label, "; ".join(own["detail"])))
    rows.sort(key=lambda row: -sum(int(n) for n in re.findall(r"^\d+|(?<=; )\d+", row[1])))
    line = uninformative_line(inspection.settings.get("uninformative_novelty", []))
    return rows, [line] if line else []


def fields_table(rows: list[tuple[str, str]], annotate: Callable[[str], str]) -> str:
    """One row per field with why, sortable."""
    body = "".join(
        f"<tr><td>{html.escape(field)}</td><td>{annotate(html.escape(why))}</td></tr>"
        for field, why in rows
    )
    return (
        '<div class="table-wrap"><table class="sortable fields"><thead><tr><th>field</th><th>why'
        f"</th></tr></thead><tbody>{body}</tbody></table></div>"
    )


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


def _answer(flags: list[Flag], fields: int | None, units: str, one: str) -> str:
    """The card's first lines: how many fields, and what for."""
    kinds: dict[str, set[str]] = {}
    for flag in flags:
        kinds.setdefault(flag.kind, set()).add(flag.field)
    named = {flag.field for flag in flags}
    said = [
        f"{len(held)} {in_units(_COUNTED[kind][len(held) > 1], units, one)}"
        for kind, held in kinds.items()
    ]
    both = sum(sum(field in held for held in kinds.values()) > 1 for field in named)
    more = f" ({both} for more than one reason)" if both else ""
    many = f"{len(named)} of {count(fields, 'field')}" if fields else count(len(named), "field")
    return (
        f"<strong>{many}.</strong> This card looks at the <strong>measured values</strong> of "
        f"single fields: {listing(said, 4)}{more}. Look at their images before you trust the "
        "results."
    )


def _also_first(flags: list[Flag], findings: Findings | None) -> str:
    """Which of these fields "Check first" names too, by their image; empty without images."""
    named = {} if findings is None else findings.images()
    if not named:
        return ""
    both = [f for f in dict.fromkeys(flag.field for flag in flags) if any(i in f for i in named)]
    first = "“Any issues with your images?”"
    said = (
        f"Also named in {first}: {listing(both, 6)}."
        if both
        else f"None of these fields is among the {count(len(named), 'image')} named in {first}."
    )
    return f"<p>{html.escape(said)}</p>"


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


READ_IT = (
    '<p class="note">How to read it: SDs: the distance from the other fields of the same '
    "condition and repeat. In brackets: the difference.</p>"
)
LEAVE_OUT = (
    "<p>Is an image bad (out of focus, debris)? Leave it out and run the report again. The code "
    "is in Details.</p>"
)


_NO_CHECKS = Checks()


def fields_card(
    result: Any,
    status: Status | None,
    short_html: str,
    card: Callable[..., str],
    annotate: Callable[[str], str],
    assumes: str,
    unnamed: bool | None = None,
    checks: Checks = _NO_CHECKS,
) -> str:
    """The two cards (see the module): ``card(key, body, chip)`` draws one, ``short_html``
    is the text report's short answer, ``annotate`` links the glossary and
    ``unnamed`` is ``fields_next``'s; ``checks``: the checks of the tables come first."""
    flags, key = flagged_fields(result)
    results = result.results or {}
    overview = results.get("overview")
    identities = given_identities(result, [f.identity for f in flags if f.identity], key)
    if flags:
        fields = None if overview is None else overview.counts.get("fields")
        answer = _answer(flags, fields, result.setup.unit_words, result.setup.unit_word)
        view = fields_table([(f.field, f.why) for f in flags], annotate)
        view += READ_IT if any(f.kind == UNUSUAL for f in flags) else ""
        view += LEAVE_OUT if identities else ""
    else:
        headline = result.document.headlines.get("inspect") or ""
        clean = status is Status.OK or headline.startswith("no field stands out")
        checked = "" if status is Status.OK else " in what could be checked"
        answer = f"No field looks unusual{checked}." if clean else ""
        view = "" if clean else short_html
    said, tables, unchecked = checked_tables(checks)
    answer, view = " ".join(filter(None, [said, answer])), tables + view
    details = _also_first(flags, results.get("findings"))
    details += _unusual_words(results.get("acquisition")) + _not_judged(results.get("inspection"))
    details += fields_next(identities, key, unnamed) + unchecked
    cards = card("inspect", frame(annotate(answer), view, assumes, details))
    return cards


def new_states_line(result: Any, words: Callable[[str], str]) -> str:
    """The fields that may hold a new state, in a line for "In short"; empty when there is
    none."""
    held = len(new_state_fields(result)[0])
    said = words("a new kind of cell (exploratory).")
    what = f'<a href="#{NEW_STATES}">{count(held, "field")}</a>'
    return f"<p>{what} may hold {html.escape(said)}</p>" if held else ""


def new_states_card(result: Any, card: Callable[..., str], annotate: Callable[[str], str]) -> str:
    """The card of the fields that hold a new state, the ``FEW_NEW`` with most first and the rest
    in Details; empty when there is none."""
    new, reasons = new_state_fields(result)
    if not (new or reasons):
        return ""
    said = exploratory_line(["novelty"])
    first = f"the first {FEW_NEW}" if len(new) > FEW_NEW else "their images"
    look = "its image" if len(new) == 1 else first
    answer = f"<strong>In {count(len(new), 'field')}.</strong> Exploratory. Look at {look}."
    answer = answer if new else ""
    notes = "".join(f'<p class="note">{html.escape(line)}</p>' for line in [*reasons, said])
    first, rest = new[:FEW_NEW], new[FEW_NEW:]
    view = fields_table(first, annotate) if new else notes
    more = f"<h3>The other fields</h3>{fields_table(rest, annotate)}" if rest else ""
    return card(NEW_STATES, frame(answer, view, details=more + notes if new else ""))
