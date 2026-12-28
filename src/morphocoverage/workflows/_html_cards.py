"""The short lines of the HTML report's cards (private; ``html_report``), each the card's
answer:

- ``help_icon``: what a section is for, beside its title, shown on hover or a tap.
- ``overview_line``: what was imaged, in one line of counts.
- ``table_checks``: what the checks of the tables found, for the card on the measurements.
- ``significant_summary``: "Do the conditions differ?" in bullets, condition by condition:
  the features reproducible across repeats; with fewer than 3 biological repeats, the
  candidates of the exploratory cell-level screen, said as such; ``readout_summary`` with
  one feature, the conditions by their verdict on it.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._control import under_none
from .._statistics_roles import REPRODUCIBILITY_ROLE, screen_role
from .._style import MARKER_LINE, MARKERS, Status, span
from .._too_few import TOO_FEW
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import change, count, listing, p_value, unpaired_code
from ..retrospective.report_status_conditions import screened_alone
from ..sampling_unit._discovery_ranking import none_screened
from ..sampling_unit._discovery_tests import POOLED_CONTROL
from ..sampling_unit._experiments import not_compared
from ..sampling_unit._reading_cells import _cell_version, chance_words, too_few_words
from ..sampling_unit.contrast_repeats import MIN_REPEATS, TREND_REPEATS
from ..sampling_unit.reading_text import (
    VERDICTS,
    condition_readings,
    one_repeat,
    unpaired_conditions,
)
from ..schema import observation_words
from ..statistics import ALPHA
from ._acquisition_block import HEADING
from ._answers_text import capital
from ._before_compare import Checks
from ._distribution import split_words
from ._populations import only_labelled, share_word
from ._sampling_unit import UNIT_KEY, no_field
from ._unit_names import names_of
from ._verdict_notes import TWO_FIELDS, copies_first, two_fields
from ._whole_table import shifted_conditions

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


def without_markers(text: str, said: str = "") -> str:
    """``text`` without its lines that open with a marker (``_marker_lines``) and, when the
    counts are ``said`` already, without its first line, unless this names more than counts."""
    first = text.lstrip().split("\n", 1)[0]
    if said and first.rstrip().endswith("none empty."):
        text = text.lstrip().split("\n", 1)[1] if "\n" in text.strip() else ""
    kept, inside = [], False
    for line in text.splitlines():
        marked = bool(MARKER_LINE.match(line))
        inside = marked or (inside and line.startswith("   ") and bool(line.strip()))
        if not inside:
            kept.append(line)
    return "\n".join(kept)


# The checks of the tables in the page's words; an acquisition anomaly is a field, under "Which
# fields have unusual measurements?".
_CHECKED = {
    "data checks": "the tables, missing values",
    "integrity": "copied data",
}
# ``1 warning (what it says)``, and the code in it, which only the text report names.
_WARNINGS = re.compile(r"\d+ warnings? \((.*)\)\.?$")
_CODE = re.compile(r" \([WE]_[A-Z_]+\)")
_NOT_CHECKED = {"integrity": "Copied data", HEADING.lower(): "Unusual values"}


def table_checks(text: str, fields_named: bool) -> Checks:
    """What the checks of the tables found, from the text report's lines on the data (``text``):
    for the card on the measurements; ``fields_named``: the copied fields are listed there."""
    problems, fine, unchecked = [], [], []
    for status, words in _marker_lines(text):
        name, _, rest = words.partition(": ")
        known = _CHECKED.get(name.lower())
        if status is Status.OK and known:
            fine.append(known)
        elif status is Status.NOT_ASSESSED:
            said = (
                f"{_NOT_CHECKED[name.lower()]}: {rest}" if name.lower() in _NOT_CHECKED else words
            )
            unchecked.append(f"{said.rstrip('.')}.")
        elif (
            status in (Status.CAUTION, Status.PROBLEM) and "acquisition anomal" not in name.lower()
        ):
            said = re.split(r"; ", rest, maxsplit=1)[0].rstrip(".") if rest else ""
            if name.lower() == "integrity" and fields_named:
                name, said = "Copied data", "The fields are listed below"
            elif name.lower() == "data checks" and (found := _WARNINGS.match(rest)):
                name, said = "The tables", _CODE.sub("", found.group(1)).rstrip(". ")
            problems.append((name, said))
    return Checks(tuple(problems), tuple(fine), tuple(unchecked))


def with_table_checks(
    doc: Any, shown: Sequence[str]
) -> tuple[Checks, list[str], dict[str, Status]]:
    """The checks of the tables; the sections ``shown`` with the card on the measurements, which
    holds what they found; and its mark in the menu when they found something to check."""
    checks = table_checks(doc.short.get("overview") or doc.overview or "", "inspect" in shown)
    shown = list(shown)
    if "inspect" not in shown and any(checks):
        shown.insert(1, "inspect")
    return checks, shown, {"inspect": Status.CAUTION} if checks.problems else {}


def _many(n: int, one: str, many: str | None = None) -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def tables_first(markup: str) -> tuple[str, str]:
    """The tables of ``markup``, for the front of a card, and its text, for the Details."""
    tables = re.findall(r'<div class="table-wrap">.*?</table></div>', markup, re.DOTALL)
    for held in tables:
        markup = markup.replace(held, "", 1)
    return "".join(tables), markup


def to_check(listed: int, tables: int, fields: int, in_fields: bool) -> str:
    """What to check before the answers are trusted: the ``listed`` things in the
    images, those in the ``tables`` and the unusual ``fields``; empty when nothing is."""
    named = []
    if listed:
        named.append(
            f'<a href="#before-compare">{count(listed, "thing")} in the images and outlines</a>'
        )
    if tables:
        named.append(f'<a href="#inspect">{count(tables, "thing")} in the tables</a>')
    if fields:
        what = count(fields, "field" if in_fields else "row")
        named.append(f'<a href="#inspect">{what} with unusual measurements</a>')
    if not named:
        return ""
    said = listing(named, 3)
    return f'<p class="status-line">⚠️ Before you trust these answers, check {said}.</p>'


def not_compared_line(result: Any, shown: Sequence[str]) -> str:
    """Said in "In short" when several conditions were imaged and no card compares them, as no
    control was named; else empty."""
    overview = result.results.get("overview")
    held = 0 if overview is None else overview.counts.get("conditions") or 0
    if held < 2 or "conditions" in shown or result.setup.control:
        return ""
    return "<p>The conditions were not compared: name your control and run the report again.</p>"


def notes_card(notes: Sequence[str]) -> list[str]:
    """The "About the input" card of ``notes``, each as given, or none without them."""
    if not notes:
        return []
    said = "".join(f"<p>{html.escape(note)}</p>" for note in notes)
    return [f'<section class="card" id="input-notes"><h2>About the input</h2>{said}</section>']


def overview_line(result: Any) -> str:
    """What was imaged, in one line of counts; empty without the counts."""
    overview = result.results.get("overview")
    if overview is None:
        return ""
    held, settings = overview.counts, overview.settings
    unit, units = observation_words(settings)
    said = _many(held["objects"], unit, units)
    if not no_field((result.settings or {}).get(UNIT_KEY)):
        empty = held.get("empty_fields")
        known = not settings.get("fovs_from_observations") and not pd.isna(empty)
        said += f" in {_many(held['fields'], 'field')}"
        said += " of view (FOV)" if names_of(result.settings) is None else ""
        said += f", {empty or 'none'} empty" if known else ""
    parts = [("technical_repeats", "well"), ("conditions", "condition"), ("repeats", "repeat")]
    design = [_many(held[key], word) for key, word in parts if held.get(key)]
    contrast = result.results.get("contrast")
    controls = [] if contrast is None else contrast.table.get("control_condition", ())
    controls = list(dict.fromkeys(str(c) for c in controls)) or [
        str(c) for c in (result.setup.single_control or {}).values()
    ]
    word = "Control" if len(controls) == 1 else "Controls"
    named = f" {word}: {listing(controls, 6)}." if controls else ""
    return f"{said}.{' ' + ', '.join(design) + '.' if design else ''}{named}"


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
    q = f"p {p_value(row.q_paired)}" if np.isfinite(row.q_paired) else ""
    size = ", ".join(x for x in (_change(row), q) if x)
    word, held = _in_repeats(row)
    return f"{row.feature}: {word} in {held} ({size}" + (
        f"; {unit}-level d {row.d:+.2f})" if pd.notna(row.d) else ")"
    )


def _candidate(row: Any, unit: str) -> str:
    q = p_value(row.q_cells)
    size = f"{_change(row)}, " if _change(row) else ""
    return f"{row.feature}: {_direction(row)} ({size}{unit}-level d {row.d:+.2f}, p {q})"


def _condition_words(
    rows: Any,
    beyond: list[str],
    unit: str,
    unshown: str,
    split: str = "",
    alone: str = "",
    first: str = "",
) -> tuple[str, str]:
    """A condition's words and its named features (markup), for its bullet (``unit``: the
    word for one observation; ``unshown``: the words when no feature is reproducible,
    ``_not_shown``; ``alone``: what its candidates of one repeat are worth,
    ``_one_repeat_words``; ``first``: the fields to look at before its reproducible features
    are believed, ``copies_first``)."""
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
            words = f"{len(confirmed)} of {len(rows)}" + (f"; {first}" if first else "")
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
            words = unshown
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
        if (rows["status"] == POOLED_CONTROL).all():
            words = f"not screened: {POOLED_CONTROL}"
        if none_screened(rows):  # the screen was run for no feature: no candidate sought
            words = f"described only, too few values for the {unit}-level screen"
        elif len(kept):
            words += f": {listing([str(f) for f in kept['feature']], 3)}"
            worth = f"<p>{html.escape(capital(alone))}.</p>" if alone else ""
            listed = worth + _named(kept, lambda row: _candidate(row, unit))
    if beyond:
        words += f"; beyond the mean, the distribution differs for {listing(beyond, 4)}"
    if split:
        words += f"; {split}"
    return words, listed


def _not_shown(features: int, shifted: bool = False) -> str:
    """A condition no feature is shown for; its whole feature table may have ``shifted``
    (``shown_for``)."""
    return f"0 of {features}" + (" single features" if shifted else "")


def _none_found(unit: str) -> str:
    return f"no candidate in the {unit}-level screen"


NOT_NO_EFFECT = "Nothing is proven: neither a difference nor its absence."


def _largest_change(rows: Any) -> str:
    """The largest change of a condition no feature is reproducible for (owner, 25 December
    2026). The rule: among its features tested across repeats, the one with the largest
    |Cohen's d| over all observations, the order the report ranks features by; without a d (too
    few values for the screen), the smallest p, then the largest |d| within the
    repeats. Named with its change, its direction in the repeats and its p, never as a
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
    p = f" (p {p_value(row.q_paired)}; the limit is {ALPHA:g})"
    p = p if np.isfinite(row.q_paired) else ""
    return (
        f"The largest change is {row.feature}, {_change(row)}: {way} in {held}, but not "
        f"statistically reproducible{p}. {NOT_NO_EFFECT}"
    )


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
    if code is None and not none_screened(discovery.tests):
        return (
            f"Not known: a reproducible difference needs at least {MIN_REPEATS} "
            f"repeats (you have {span(held) if len(held) > 1 else held[0]}). Candidates against "
            f"{controls}:"
        )
    if none_screened(discovery.tests):
        words = observation_words(getattr(discovery, "settings", {}))
        return f"Compared with {controls}: {why}. {too_few_words(words)}:"
    return (
        f"Compared with {controls}: {why}. The candidates of the {unit}-level screen "
        f"({screen_role(unit)}):"
    )


def _candidates_apart(bullets: list[str]) -> str:
    """The conditions with too few repeats, when others have enough: their candidates never stand
    under "a reproducible difference"."""
    if not bullets:
        return ""
    head = f"Not known: fewer than {MIN_REPEATS} repeats. Candidates:"
    return f'<p>{head}</p><ul class="significant">{"".join(bullets)}</ul>'


def _folded(bullets: list[tuple[str, str]], quiet: dict[str, list[str]], unit: str) -> list[str]:
    """The ``bullets``, the conditions that say the same (``quiet``, by their words) in one line
    from ``QUIET_FOLDED`` of them on."""
    folded = {w for w, names in quiet.items() if len(names) >= QUIET_FOLDED}
    return [b for w, b in bullets if w not in folded] + [
        f"<li><strong>{count(len(quiet[w]), 'condition')}</strong>: {html.escape(w)} "
        f"({html.escape(listing(quiet[w], 6))})"
        + ("" if w == _none_found(unit) else f". Their changes: the heatmap below. {NOT_NO_EFFECT}")
        + "</li>"
        for w in quiet
        if w in folded
    ]


def significant_summary(result: Any, annotate: Callable[[str], str]) -> tuple[str, str]:
    """The bullets of "Do the conditions differ?" (see the module), and the reproducible (with
    too few repeats: the candidate) features by name, for its Details; both empty without a
    feature discovery."""
    discovery = getattr(result, "discovery", None)
    tests = getattr(discovery, "tests", None)
    if tests is None or not len(tests):
        return "", ""
    results = getattr(result, "results", {}) or {}
    distribution, contrast = results.get("distribution"), results.get("contrast")
    shifted = shifted_conditions(results.get("whole_table"))
    differing = distribution.differing() if distribution is not None else None
    controls = list(dict.fromkeys(tests["control_condition"].astype(str)))
    unit = observation_words(getattr(discovery, "settings", {}))[0]
    # Each condition's own number of repeats: one count when they share it, else the range.
    held = sorted({int(n) for n in tests.groupby("condition", sort=False)["repeats"].max()})
    repeats = held[-1]
    head = _reproducible_head(controls)
    if repeats < MIN_REPEATS:
        head = _candidates_head(discovery, listing(controls, 8), held, unit)
    bullets, apart, quiet, named = [], [], {}, []
    for condition, rows in tests.groupby("condition", sort=False):
        beyond = _beyond(differing, condition)
        split = split_words(distribution, condition)
        alone = _one_repeat_words(contrast, condition)
        first = copies_first(results, {str(condition), *rows["control_condition"].astype(str)})
        unshown = _not_shown(len(rows), str(condition) in shifted)
        words, listed = _condition_words(rows, beyond, unit, unshown, split, alone, first)
        few = repeats >= MIN_REPEATS > int(rows["repeats"].max())
        if words in (unshown, _none_found(unit)) and not listed and not few:
            quiet.setdefault(words, []).append(str(condition))
        name = f"<strong>{html.escape(str(condition))}</strong>"
        said = f"{words}. {_largest_change(rows)}" if words.startswith(unshown) else words
        if two_fields(contrast, condition):
            said += f". One field for each condition: {TWO_FIELDS}."
        if listed:  # the heatmap marks them: named in Details
            named.append(f"<li>{name}{listed}</li>")
            listed = ""
        bullet = f"<li>{name}: {html.escape(said)}{listed}</li>"
        if few:
            apart.append(bullet)
        else:
            bullets.append((words, bullet))
    unpaired = [str(c) for c in getattr(discovery, "settings", {}).get("unpaired", [])]
    summary = (
        f'<div class="summary answer"><p>{annotate(html.escape(head))}</p>'
        f'<ul class="significant">{annotate("".join(_folded(bullets, quiet, unit)))}</ul>'
        + annotate(_candidates_apart(apart))
        + _not_compared(unpaired, listing(controls, 8), annotate, contrast)
        + "</div>"
    )
    return summary, annotate(_features_by_name(named, repeats))


def _features_by_name(named: list[str], repeats: int) -> str:
    """The reproducible, or with too few repeats the candidate, features, for the Details."""
    kind = "reproducible" if repeats >= MIN_REPEATS else "candidate"
    return f"<h3>The {kind} features</h3><ul>{''.join(named)}</ul>" if named else ""


def _beyond(differing: pd.DataFrame | None, condition: Any) -> list[str]:
    """The features whose spread also changes in ``condition``."""
    if differing is None or not len(differing):
        return []
    return [str(f) for f in differing.loc[differing["condition"] == condition, "feature"]]


def _reproducible_head(controls: list[str]) -> str:
    """The first line of the summary with enough repeats."""
    against = controls[0] if len(controls) == 1 else f"the control ({listing(controls, 8)})"
    return f"Features with a reproducible difference from {against}:"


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


def chip_words(result: Any) -> dict[str, str]:
    """The chip words the results decide, by question, where the headline's words could
    mislead: "The declared label" when the only group found is the rare label's, "No conclusion"
    when the conditions were screened with no repeat paired, and the direction of the groups'
    shares."""
    words = {}
    results = getattr(result, "results", {}) or {}
    if screened_alone(results.get("contrast")):
        words["conditions"] = "No conclusion"
    # The only group is the declared label's, compared as its share: nothing enriched here.
    if only_labelled(results.get("populations")):
        words["populations"] = "The declared label"
    elif (side := share_word(results.get("populations"))) is not None:
        headline = result.document.headlines.get("populations") or ""
        if "(exploratory;" in headline:  # else a declared label's group, or a shift, is told
            words["populations"] = f"{side} (exploratory)"
    return words
