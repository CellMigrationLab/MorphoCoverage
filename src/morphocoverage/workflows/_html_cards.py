"""The short cards of the HTML report (private; ``html_report``), each its answer first and
the rest under "Show more" (owner, 2026-10-02):

- ``help_icon``: what a section is for, beside its title, shown on hover or a tap.
- ``check_rows``: "The data" as one row per check (the data checks, the integrity), each
  with its chip and its finding in a few words.
- ``flagged_fields``: the fields to check and why, the integrity's, the acquisition
  anomalies' and the inspection's but its new states, which ``new_state_fields`` lists apart
  (owner, 2026-10-06, audit 10).
- ``significant_summary``: "Do the conditions differ?" in bullets, condition by condition:
  the features reproducible across repeats; with fewer than 3 biological repeats, the
  candidates of the exploratory cell-level screen, said as such; ``readout_summary`` with
  one feature, the conditions by their verdict on it.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .._control import under_none
from .._statistics_roles import REPRODUCIBILITY_ROLE, screen_role
from .._style import MARKER_LINE, MARKERS, Status, span
from .._too_few import TOO_FEW
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import change, count, listing, p_value, unpaired_code
from ..retrospective.inspection_text import _fields, _keys, field_group
from ..retrospective.report_status_conditions import screened_alone
from ..sampling_unit._discovery_ranking import none_screened
from ..sampling_unit._experiments import not_compared
from ..sampling_unit._reading_cells import _cell_version, chance_words, too_few_words
from ..sampling_unit.acquisition import difference_words
from ..sampling_unit.contrast_repeats import MIN_REPEATS, TREND_REPEATS
from ..sampling_unit.reading_text import (
    VERDICTS,
    condition_readings,
    one_repeat,
    unpaired_conditions,
)
from ..schema import observation_words
from ..statistics import ALPHA
from ..strategies.novelty_null import uninformative_line
from ._distribution import split_words
from ._enough_features import NOT_YET
from ._populations import only_labelled, share_word
from ._verdict_notes import TWO_FIELDS, copies_first, two_fields
from ._whole_table import shifted_conditions

# The chip of a check: its kind (the page's colours) and its word.
_CHECK_WORDS = {
    Status.OK: ("ok", "OK"),
    Status.CAUTION: ("caution", "Please check"),
    Status.PROBLEM: ("problem", "Please check"),
    Status.NOT_ASSESSED: ("na", "Partly checked"),
}
# The features named per condition in the summary; the rest are counted.
NAMED = 6


def help_icon(text: str | None) -> str:
    """A "?" beside a title that shows ``text`` on hover, focus or a tap."""
    if not text:
        return ""
    words = html.escape(text)
    return (
        f'<span class="help" tabindex="0" role="note" aria-label="{words}" '
        f'data-help="{words}">?</span>'
    )


def check_chip(status: Status) -> str:
    """The chip of one check of "The data": its marker and word ("OK", "Please check",
    "Partly checked")."""
    kind, word = _CHECK_WORDS[status]
    icon = f'<span aria-hidden="true">{status.marker}</span>'
    return f'<span class="chip {kind}">{icon} {word}</span>'


def _marker_lines(text: str) -> list[tuple[Status, str]]:
    """The lines of ``text`` that open with a marker, their wrapped continuations joined."""
    found: list[tuple[Status | None, str]] = []
    for line in text.splitlines():
        match = MARKER_LINE.match(line)
        if match:
            found.append((MARKERS[match.group(1)], match.group(2).strip()))
        elif found and line.startswith("   ") and line.strip():
            status, words = found[-1]
            found[-1] = (status, f"{words} {line.strip()}")
        elif line.strip():
            found.append((None, ""))  # a line without a marker ends the one before
    return [(s, w) for s, w in found if s is not None]


def check_rows(text: str, annotate: Callable[[str], str], fields_named: bool) -> str:
    """One row per check of "The data": its chip, its name and its finding in a few words
    (the rest of the sentence is under "Show more")."""
    rows = []
    for status, words in _marker_lines(text):
        name, _, rest = words.partition(": ")
        short = re.split(r"; |: ", rest, maxsplit=1)[0].rstrip(".") if rest else ""
        if (
            fields_named
            and status in (Status.PROBLEM, Status.CAUTION)
            and ("integrity" in name.lower() or "acquisition anomalies" in name.lower())
        ):
            short += " (listed under “Fields to check”)"
        rows.append(
            f"<li>{check_chip(status)} <strong>{html.escape(name)}</strong>"
            + (f" {annotate(html.escape(short))}" if short else "")
            + "</li>"
        )
    return f'<ul class="check-rows">{"".join(rows)}</ul>' if rows else ""


def flagged_fields(result: Any) -> tuple[list[tuple[str, str]], list[tuple[Any, ...]], list[str]]:
    """The fields to check, quality control: ``(field, why)`` rows (the integrity's first,
    then the acquisition anomalies, then the inspection's reasons but its new states), the
    fields' identities (their values of the key) and the key's columns. The new states are
    exploratory and listed apart (``new_state_fields``), never among the fields to remove."""
    results = getattr(result, "results", {}) or {}
    identities: list[tuple[Any, ...]] = []
    key: list[str] = []
    integrity = results.get("integrity")
    rows, named = _integrity_rows(integrity)
    inspection = results.get("inspection")
    anomalies = results.get("acquisition")
    if anomalies is not None and anomalies.found:
        key = _add_anomalies(anomalies, rows, identities)
    if inspection is not None and not inspection.fovs.empty:
        key = _add_inspected(inspection, rows, identities)
    columns = integrity.settings.get("field_columns", []) if integrity is not None else []
    key = key or list(columns)
    if named and list(columns) == key:
        # The integrity's fields first, as in the table: "condition=a, biological_repeat=1".
        # The typed key of each field the integrity names (never parsed back from its label).
        typed = integrity.settings["field_keys"]
        identities = [typed[name] for name in dict.fromkeys(named) if name in typed] + identities
    return rows, identities, key


def _integrity_rows(integrity: Any) -> tuple[list[tuple[str, str]], list[str]]:
    """The integrity's ``(field, why)`` rows and the fields it names, the copy of each pair."""
    rows: list[tuple[str, str]] = []
    named: list[str] = []
    if integrity is None or not len(integrity.findings):
        return rows, named
    labels = integrity.settings.get("field_labels", {})
    for finding in integrity.findings.itertuples():
        # Of a pair of copies one is the original: the code lists the other (the copy).
        named.append(str(finding.other_field))
        field = labels.get(finding.field, finding.field)
        other = labels.get(finding.other_field, finding.other_field)
        same = isinstance(other, str) and other and other != field
        # The first clause of the detail; the rest is in the full text.
        detail = re.sub(r"\s*\([^)]*\)", "", str(finding.detail).split(": ")[0])
        why = f"{finding.check}: {detail}" + (f" (with {other})" if same else "")
        rows.append((str(field), why))
    return rows, named


def _add_anomalies(
    anomalies: Any, rows: list[tuple[str, str]], identities: list[tuple[Any, ...]]
) -> list[str]:
    """Add the acquisition anomalies' fields to ``rows`` and ``identities``; their key."""
    key = list(anomalies.settings["fov_key"])
    for row in anomalies.fields.to_dict("records"):
        side = "above" if row["z"] > 0 else "below"
        why = (
            f"far from its condition and repeat: {row['feature']}, "
            f"{abs(row['z']):.1f} SDs {side}, {difference_words(row)}"
        )
        rows.append((str(row["field"]), why))
        identities.append(tuple(row[c] for c in key))
    return key


def _add_inspected(
    inspection: Any, rows: list[tuple[str, str]], identities: list[tuple[Any, ...]]
) -> list[str]:
    """Add the inspection's fields, but for their new states, to ``rows`` and ``identities``;
    their key."""
    groups, fov_key, _ = _keys(inspection)
    key = [*groups, *fov_key]
    for group, name, own in _fields(inspection):
        own = own[own["reason"] != "new state"]
        if own.empty:
            continue
        label = " · ".join(p for p in (field_group(inspection, group) if groups else "", name) if p)
        rows.append((label, "; ".join(own["detail"])))
        # Flagged only for cells of the declared rare label: biology, never an artefact.
        if own["detail"].astype(str).str.contains("(all labelled", regex=False).all():
            continue
        first = own.iloc[0]
        identities.append(tuple(first[c] for c in key))
    return key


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
    line = uninformative_line(inspection.settings.get("uninformative_novelty", []))
    return rows, [line] if line else []


def fields_table(rows: list[tuple[str, str]], annotate: Callable[[str], str]) -> str:
    """The fields to check, one row per field with why, sortable."""
    body = "".join(
        f"<tr><td>{html.escape(field)}</td><td>{annotate(html.escape(why))}</td></tr>"
        for field, why in rows
    )
    return (
        '<div class="table-wrap"><table class="sortable fields"><thead><tr><th>field</th><th>why'
        f"</th></tr></thead><tbody>{body}</tbody></table></div>"
    )


def _direction(row: Any) -> str:
    return "higher" if float(row.d) > 0 else "lower"


def _named(rows: Any, words: Callable[[Any], str]) -> str:
    """One sub-bullet per feature, the first ``NAMED``; the rest counted. With explainable
    tables (a ``table`` column), the features listed under their table (owner, 2026-10-06)."""
    first = rows.head(NAMED)
    if "table" in first:
        shown = [
            f"<li>{html.escape(str(table))}<ul>"
            + "".join(f"<li>{html.escape(words(r))}</li>" for r in mine.itertuples())
            + "</ul></li>"
            for table, mine in first.groupby("table", sort=False)
        ]
    else:
        shown = [f"<li>{html.escape(words(r))}</li>" for r in first.itertuples()]
    more = len(rows) - len(first)
    if more > 0:
        shown.append(f"<li>and {more} more (the heatmap below)</li>")
    return f"<ul>{''.join(shown)}</ul>"


def _change(row: Any) -> str:
    """The change against the control, as the paired test compares it (``×1.25``)."""
    value = getattr(row, "change", np.nan)
    return change(value, getattr(row, "paired_values", "")) if pd.notna(value) else ""


def _in_repeats(row: Any) -> tuple[str, str]:
    """The direction and its count from the repeats (``3 of 3 repeats``), as the test across
    repeats reads them."""
    word = "higher" if row.higher >= row.lower else "lower"
    return word, f"{max(row.lower, row.higher)} of {row.repeats} repeats"


def _significant(row: Any, unit: str) -> str:
    q = f"adjusted p {p_value(row.q_paired)}" if np.isfinite(row.q_paired) else ""
    # Beside it, over every test against a control label several families share (audit 10).
    screen = getattr(row, "q_screen", np.nan)
    q += f" (screen-wide {p_value(screen)})" if q and pd.notna(screen) else ""
    size = ", ".join(x for x in (_change(row), q) if x)
    word, held = _in_repeats(row)
    return f"{row.feature}: {word} in {held} ({size}" + (
        f"; {unit}-level d {row.d:+.2f})" if pd.notna(row.d) else ")"
    )


def _candidate(row: Any, unit: str) -> str:
    q = p_value(row.q_cells)
    size = f"{_change(row)}, " if _change(row) else ""
    return f"{row.feature}: {_direction(row)} ({size}{unit}-level d {row.d:+.2f}, adjusted p {q})"


def _condition_words(
    rows: Any,
    beyond: list[str],
    unit: str,
    split: str = "",
    alone: str = "",
    first: str = "",
    shifted: bool = False,
) -> tuple[str, str]:
    """A condition's words and its named features (markup), for its bullet (``unit``: the
    word for one observation; ``alone``: what its candidates of one repeat are worth,
    ``_one_repeat_words``; ``first``: the fields to look at before its reproducible features
    are believed, ``copies_first``; ``shifted``: whether a whole feature table shifted for it,
    ``_not_shown``)."""
    # Largest |d| first; without a d (too few values for the screen), the smallest q (#788).
    few = rows["status"] == TOO_FEW
    keyed = rows.assign(_size=rows["d"].abs(), _q=rows["q_paired"].where(few))
    rows = keyed.sort_values(["_size", "_q"], ascending=[False, True])
    repeats = int(rows["repeats"].max())
    listed = ""
    confirmed = rows[rows["confirmed"].fillna(False).astype(bool)]
    candidates = rows[rows["passes"].fillna(False).astype(bool)]
    if repeats >= MIN_REPEATS:
        if len(confirmed):
            words = count(len(confirmed), "feature") + (f"; {first}" if first else "")
            listed = _named(confirmed, lambda row: _significant(row, unit))
        else:
            # The trend line from TREND_REPEATS repeats only (owner, 2026-10-06, audit 8).
            consistent = candidates[
                (
                    (candidates["lower"] == candidates["repeats"])
                    | (candidates["higher"] == candidates["repeats"])
                )
                & (candidates["repeats"] >= TREND_REPEATS)
            ]
            words = _not_shown(repeats, shifted)
            if len(consistent):
                named = [f"{r.feature} {_direction(r)}" for r in consistent.itertuples()]
                trend = listing(named, 4)
                words += f"; the same direction in every repeat, not significant: {trend}"
    else:
        same = candidates[
            (candidates["lower"] == candidates["repeats"])
            | (candidates["higher"] == candidates["repeats"])
        ]
        kept = same if repeats > 1 else candidates
        go = "goes" if len(kept) == 1 else "go"
        both = f" that {go} the same way in both repeats" if repeats == 2 else ""
        words = f"{count(len(kept), 'candidate')}{both}" if len(kept) else _none_found(unit)
        words += f"; {alone}" if alone and len(kept) else ""
        if none_screened(rows):  # the screen was run for no feature: no candidate sought
            words = f"described only, too few values for the {unit}-level screen"
        listed = _named(kept, lambda row: _candidate(row, unit)) if len(kept) else ""
    if beyond:
        words += f"; beyond the mean, the distribution differs for {listing(beyond, 4)}"
    if split:
        words += f"; {split}"
    return words, listed


def _not_shown(repeats: int, shifted: bool = False) -> str:
    """A condition no feature is shown for; its whole feature table may have ``shifted``, as
    "At a glance" says (``shown_for``)."""
    said = "no single feature yet" if shifted else "not shown yet"
    return f"{said} with {count(repeats, 'repeat')}"


def _none_found(unit: str) -> str:
    return f"no candidate in the {unit}-level screen"


NOT_NO_EFFECT = "This is not evidence of no effect."


def _largest_change(rows: Any) -> str:
    """The largest change of a condition no feature is reproducible for (owner, 25 December
    2026). The rule: among its features tested across repeats, the one with the largest
    |Cohen's d| over all observations, the order the report ranks features by; without a d (too
    few values for the screen), the smallest adjusted p, then the largest |d| within the
    repeats. Named with its change, its direction in the repeats and its adjusted p, never as a
    trend."""
    tested = rows[(rows["repeats"] >= MIN_REPEATS) & rows["change"].notna()]
    if not len(tested):
        return NOT_NO_EFFECT
    keyed = tested.assign(
        _size=tested["d"].abs(),
        _q=tested["q_paired"].where(tested["d"].isna()),
        _within=tested["d_repeat_mean"].abs(),
    )
    order = ["_size", "_q", "_within"]
    row = next(keyed.sort_values(order, ascending=[False, True, False]).itertuples())
    way, held = _in_repeats(row)
    q = f", adjusted p {p_value(row.q_paired)}" if np.isfinite(row.q_paired) else ""
    return f"Largest change: {row.feature} {_change(row)}, {way} in {held}{q}. {NOT_NO_EFFECT}"


def _one_repeat_words(contrast: Any, condition: Any) -> str:
    """What the candidates of one biological repeat are worth (owner, 25 December 2026): how
    often the screen finds a difference without any effect (the readout's, ``_cell_version``),
    and with one field a side, that they may be a difference between two fields; empty for more
    repeats and for repeats that were not paired."""
    settings = getattr(contrast, "settings", None) or {}
    cells = getattr(contrast, "cells", None)
    if cells is None or not len(cells) or settings.get("repeat_col") is None:
        return ""
    if not one_repeat(contrast):
        return ""
    said = []
    for _, row in cells[cells["condition"] == condition].iterrows():
        if chance := chance_words(*_cell_version(row)[3:5]):
            said.append(
                "one repeat: if repeats vary as they often do, this test finds a difference "
                f"without any effect in {chance} of experiments (p ≤ {ALPHA:g})"
            )
    if two_fields(contrast, condition):
        said.append(TWO_FIELDS)
    return "; ".join(said)


# From this many quiet conditions on, they share one line (stress test, 2026-10-05: 150
# bullets saying the same).
QUIET_FOLDED = 4


def _candidates_head(discovery: Any, controls: str, held: list[int], unit: str) -> str:
    """The heading of the candidates when no feature can be called reproducible: too few
    repeats (``held``, each condition's number), or repeats that could not be paired (the
    exploratory screen of unpaired tables, owner decision 68)."""
    have = (
        count(held[0], "biological repeat")
        if len(held) == 1
        else f"{span(held)} biological repeats"
    )
    code = unpaired_code(getattr(discovery, "settings", {}))
    why = (
        f"with {have}, no feature can be called reproducible (the test across repeats "
        f"needs {MIN_REPEATS})"
        if code is None
        else "the design is declared unpaired, and its test across biological repeats is in "
        "“Unpaired design, declared”"
        if declared_unpaired(code)
        else f"{not_paired(code)}, so no feature can be called reproducible (the paired "
        f"t-test on the repeat means, which {REPRODUCIBILITY_ROLE}, was skipped)"
    )
    if none_screened(discovery.tests):
        words = observation_words(getattr(discovery, "settings", {}))
        return f"Compared with {controls}: {why}. {too_few_words(words)}:"
    return (
        f"Compared with {controls}: {why}. The candidates of the {unit}-level screen "
        f"({screen_role(unit)}):"
    )


def significant_summary(result: Any, annotate: Callable[[str], str]) -> str:
    """The bullets of "Do the conditions differ?" (see the module); empty without a feature
    discovery."""
    discovery = getattr(result, "discovery", None)
    tests = getattr(discovery, "tests", None)
    if tests is None or not len(tests):
        return ""
    results = getattr(result, "results", {}) or {}
    distribution, contrast = results.get("distribution"), results.get("contrast")
    shifted = shifted_conditions(results.get("whole_table"))
    differing = distribution.differing() if distribution is not None else None
    controls = list(dict.fromkeys(tests["control_condition"].astype(str)))
    unit = observation_words(getattr(discovery, "settings", {}))[0]
    # Each condition's own number of repeats: one count when they share it, else the range.
    held = sorted({int(n) for n in tests.groupby("condition", sort=False)["repeats"].max()})
    repeats = held[-1]
    if repeats >= MIN_REPEATS:
        across = (
            f"the {held[0]} biological repeats"
            if len(held) == 1
            else f"the biological repeats, {span(held)} per condition"
        )
        head = (
            f"Compared with {listing(controls, 8)}, the features reproducible across {across} "
            "(the paired t-test on the repeat means, adjusted p ≤ 0.05):"
        )
    else:
        head = _candidates_head(discovery, listing(controls, 8), held, unit)
    bullets, quiet = [], {}
    for condition, rows in tests.groupby("condition", sort=False):
        beyond = []
        if differing is not None and len(differing):
            mine = differing[differing["condition"] == condition]
            beyond = [str(f) for f in mine["feature"]]
        split = split_words(distribution, condition)
        alone = _one_repeat_words(contrast, condition)
        first = copies_first(results, {str(condition), *rows["control_condition"].astype(str)})
        words, listed = _condition_words(
            rows, beyond, unit, split, alone, first, str(condition) in shifted
        )
        here = int(rows["repeats"].max())
        quiet_words = _not_shown(here, str(condition) in shifted)
        unshown = words.startswith(quiet_words)
        if words in (quiet_words, _none_found(unit)) and not listed:
            quiet.setdefault(words, []).append(str(condition))
        name = f"<strong>{html.escape(str(condition))}</strong>"
        said = f"{words}. {_largest_change(rows)}" if unshown else words
        bullets.append((words, f"<li>{name}: {html.escape(said)}{listed}</li>"))
    folded = {w for w, names in quiet.items() if len(names) >= QUIET_FOLDED}
    bullets = [b for w, b in bullets if w not in folded] + [
        f"<li><strong>{count(len(quiet[w]), 'condition')}</strong>: {html.escape(w)} "
        f"({html.escape(listing(quiet[w], 6))})"
        + ("" if w == _none_found(unit) else f". Their changes: the heatmap below. {NOT_NO_EFFECT}")
        + "</li>"
        for w in quiet
        if w in folded
    ]
    unpaired = [str(c) for c in getattr(discovery, "settings", {}).get("unpaired", [])]
    return (
        f'<div class="summary"><p>{annotate(html.escape(head))}</p>'
        f'<ul class="significant">{annotate("".join(bullets))}</ul>'
        + _not_compared(unpaired, listing(controls, 8), annotate, contrast)
        + "</div>"
    )


def _not_compared(
    unpaired: list[str], control: str, annotate: Callable[[str], str], contrast: Any
) -> str:
    """The conditions no biological repeat holds beside the control, once, and those of the
    ``contrast`` under none of several controls (empty without)."""
    said = [not_compared(unpaired, control)] if unpaired else []
    said += under_none(getattr(contrast, "settings", {}))
    return "".join(f"<p>{annotate(html.escape(text))}</p>" for text in said)


def readout_summary(result: Any, annotate: Callable[[str], str]) -> str:
    """With one feature (no feature discovery): the conditions by verdict on the readout,
    each with its direction; empty without a contrast across repeats."""
    contrast = (getattr(result, "results", {}) or {}).get("contrast")
    readings = condition_readings(contrast) if contrast is not None else None
    if readings is None or readings.empty:
        return ""
    controls = list(dict.fromkeys(readings["control_condition"].astype(str)))
    alone = unpaired_conditions(contrast)
    unpaired = _not_compared(alone, listing(controls, 8), annotate, contrast)
    bullets = []
    for verdict in VERDICTS:
        rows = readings[readings["verdict"] == verdict]
        if rows.empty:
            continue
        by_direction = [
            f"{listing([str(c) for c in group['condition']], 8)} ({direction})"
            for direction, group in rows.groupby("direction", sort=False)
        ]
        words = "; ".join(by_direction)
        bullets.append(
            f"<li><strong>{html.escape(verdict[:1].upper() + verdict[1:])}</strong>: "
            f"{html.escape(words)}</li>"
        )
    head = f"{result.setup.readout}, compared with {listing(controls, 8)}, condition by condition:"
    return (
        f'<div class="summary"><p>{annotate(html.escape(head))}</p>'
        f'<ul class="significant">{annotate("".join(bullets))}</ul>{unpaired}</div>'
    )


def _data_partly_checked(result: Any) -> bool:
    """Whether "The data" is ✅ while a check was not possible or preprocessing's findings are
    not known."""
    document, findings = result.document, (result.results or {}).get("findings")
    if (getattr(document, "statuses", None) or {}).get("overview") is not Status.OK:
        return False
    if findings is not None and findings.unknown is not None:
        return True
    lines = _marker_lines(document.short.get("overview") or document.overview or "")
    not_run = "not run" in (document.headlines.get("overview") or "")
    return not_run or any(status is Status.NOT_ASSESSED for status, _ in lines)


def chip_words(result: Any) -> dict[str, str]:
    """The chip words the results decide, by question, where the headline's words could
    mislead: "Not yet" when no feature has enough fields to compare with the control, "The
    declared label" when the only group found is the rare label's, "No conclusion" when the
    conditions were screened with no repeat paired, the direction of the groups' shares, and
    "Nothing found", not "Clean", when a check of the data could not be made or what
    preprocessing found is not known (owner, 26 December 2026)."""
    words = {}
    results = getattr(result, "results", {}) or {}
    if _data_partly_checked(result):
        words["overview"] = "Nothing found"
    if screened_alone(results.get("contrast")):
        words["conditions"] = "No conclusion"
    table = getattr(results.get("enough_features"), "table", None)
    if table is not None and len(table) and (table["verdict"] == NOT_YET).all():
        words["enough"] = "Not yet"
    # The only group is the declared label's, compared as its share: nothing enriched here.
    if only_labelled(results.get("populations")):
        words["populations"] = "The declared label"
    elif (side := share_word(results.get("populations"))) is not None:
        headline = result.document.headlines.get("populations") or ""
        if "(exploratory;" in headline:  # else a declared label's group, or a shift, is told
            words["populations"] = f"{side} (exploratory)"
    return words
