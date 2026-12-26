"""The HTML report's reading order and its plain-language pieces (private; ``html_report``).

- ``ORDER`` and ``TITLES``: the sections in the order a user acts on them, the data and the
  fields to check first, then the whole dataset, its populations and whether the conditions
  differ, then how far the sampling supports it (owner, 2026-10-02); titled in
  words, without the question numbers of the text report (whose 4, 5, 7 and 8 are the
  planning questions of ``optimise``).
- ``INTROS``: what each section is for, shown by the "?" beside its title.
- ``hidden``: a section whose answer is "not applicable" for this design is left out of the
  page (its reason stays in "What this dataset cannot tell me").
- ``what_checked``: what the run checked, in short lines, instead of the declaration's
  sentences (kept under "Full detail"); ``not_declared``: what it could not check.
- ``enough_reading``: "Did I sample enough?" answered in plain sentences, with what to do.
- ``unnumbered``: the text report's question numbers replaced by these titles.
- ``heatmap``: Cohen's d of every feature and condition against the control, as an SVG, with
  the discovery's gates marked.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from functools import lru_cache
from math import ceil
from typing import Any

import numpy as np

from .._rule_tallies import answering_first, rule_tallies, several_per_field
from .._statistics_roles import DIFFERS, Q_UNPAIRED
from .._style import Status, rule_label
from .._too_few import TOO_FEW
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import count, listing, p_value, rate, shortened, unpaired_code
from ..plots_pairwise import D_CAP, HIGHER, LOWER, MIDDLE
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
from ..sufficiency_short import met_count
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
    "profile",
    "unit",
    "controls",
)
TITLES = {
    "overview": "The data",
    "inspect": "Fields to check (quality control)",
    "dataset": "The whole dataset at once",
    "conditions": "Do the conditions differ?",
    "populations": "Are there populations or groups of cells?",
    "enough": "Did I sample enough?",
    "profile": "What limits the sampling?",
    "unit": "Why count fields, and not only cells?",
    "controls": "Can these features detect what I care about?",
}
INTROS = {
    "overview": "What the tables hold, and whether they read cleanly (missing values, copies).",
    "inspect": (
        "Fields far from the other fields of their condition and repeat, that move the result "
        "strongly or hold an unusual count, or that the copy checks name. Each may be an "
        "artefact (out of focus, debris, a field exported twice) or real biology: open their "
        "images before trusting the answers below. Focus and segmentation are not checked, so "
        "a field not flagged is not thereby a good image. Fields holding a new state are "
        "apart, under the next card."
    ),
    "dataset": (
        "Every cell on all the features at once, as a PCA and a UMAP: where the conditions "
        "and the populations sit, and which features set a group of cells apart. They "
        "describe, they do not test."
    ),
    "conditions": (
        "Each condition against the control: the features reproducible across repeats first, "
        "then every feature at once, the best-ranked plotted, then the tests behind them."
    ),
    "populations": (
        "Groups of cells that sit together on all the features, from whichever condition, "
        "and whether a condition holds more or fewer of its cells in one than the control."
    ),
    # Said here once rather than in every feature's tab (``enough_intro``).
    "enough": "",
    "profile": (
        "What limits the sampling: how much the fields differ from each other, unusual cells, "
        "and whether rare states sit in a few fields."
    ),
    "unit": (
        "How alike the cells of one field are: the more alike, the more the field, the sampling "
        "unit, is what counts, and the less extra cells per field help."
    ),
    "controls": (
        "Whether the features can see a known change: a positive control (a condition known "
        "to change the phenotype) against the negative control."
    ),
}


def enough_intro(
    single_repeat: bool = False, group: str = "group", listed: bool = True, compared: bool = True
) -> str:
    """The "?" of "Did I sample enough?": what a comparison is, that the answer is per repeat
    (not with one biological repeat, where there is nothing across repeats to answer), what
    each group's own mean is for, and, when a tab lists only the comparisons not yet shown
    (``listed``), where every one is. Without a comparison with the control (``compared``),
    what the stopping rules answer."""
    if not compared:
        return (
            f"Whether the fields imaged are enough to pin down each {group}'s own mean, and "
            "whether one more field would show something new: the stopping rules, as optimise "
            "and live run them."
        )
    where = "the biological repeat" if single_repeat else "each biological repeat"
    one = "against the control" + ("" if single_repeat else " in one repeat")
    parts = [
        (
            f"Whether the fields imaged are enough to show each condition's difference from "
            f"the control within {where}, a comparison being one condition {one}, and to pin "
            f"down each {group}'s own mean."
        )
    ]
    if not single_repeat:
        parts.append(
            "This is per repeat: whether the conditions differ across the repeats is answered "
            f"in \u201c{TITLES['conditions']}\u201d, which does not need each repeat to show it "
            "alone."
        )
    parts.append(
        "A mean-precision rule asks that the estimated standard error of the mean be at most the "
        "share of the mean in its name; a 95% interval reaches about twice as far either side. "
        f"Each {group}'s own mean is a different goal from the comparison: it matters when the "
        f"value of a mean is reported, not for comparing conditions; more fields per {group} "
        "is the lever."
    )
    if listed:
        parts.append(
            "A tab with many comparisons lists those not yet shown; every one is in the full "
            "report."
        )
    return " ".join(parts)


INTROS["enough"] = enough_intro()


def intros_for(
    units: str,
    one: str,
    *,
    single_repeat: bool = False,
    group: str = "group",
    listed: bool = True,
    compared: bool = True,
) -> dict[str, str]:
    """``INTROS`` in the report's own words for its observations (tracks, patches), the "?"
    of "Did I sample enough?" for its design (``enough_intro``)."""
    intros = {**INTROS, "enough": enough_intro(single_repeat, group, listed, compared)}
    return {key: in_units(text, units, one) for key, text in intros.items()}


def titles_for(units: str, one: str) -> dict[str, str]:
    """``TITLES`` in the words of the report's observations."""
    return {key: in_units(title, units, one) for key, title in TITLES.items()}


def hidden(status: Status | None, headline: str) -> bool:
    """A section that only says this design cannot answer it."""
    return status is Status.NOT_ASSESSED and headline.lower().startswith("not applicable")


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
            f"Enough to pin down each {word}'s own mean of {readout}? The {first['label']} "
            f"was met in {met_count(first, word)}."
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
            f"Enough to have seen every phenotype? '{t['label']}' was met in "
            f"{met_count(t, word)} (the numbers below)."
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
def _numbered(units: str = "cells", one: str = "cell") -> dict[str, str]:
    """Each numbered title of the text report, to its title here (unnumbered), in the words
    of the report's observations."""
    names = {}
    titles = titles_for(units, one)
    for key, title in [*questions_for(units), *short_questions_for(units).items()]:
        plain = re.sub(r"^(\d\.|Foundation[.:])\s*", "", title)
        names[title] = titles.get(key, plain[:1].upper() + plain[1:])
    return names


@lru_cache(maxsize=8)
def _title_pattern(units: str, one: str) -> re.Pattern:
    names = _numbered(units, one)
    return re.compile("|".join(re.escape(t) for t in sorted(names, key=len, reverse=True)))


_NUMBER_KEYS = {title.split(".")[0]: key for key, title in QUESTIONS if title[:1].isdigit()}
_QUESTION = re.compile(r"\b[Qq]uestion (\d)\b")
_FOUNDATION = re.compile(r"\b(?:the )?Foundation\b")


def unnumbered(markup: str, units: str = "cells", one: str = "cell") -> str:
    """``markup`` with the text report's numbered titles and "question N" given the titles of
    this page, which has no numbers, in the words of the report's observations (``units``,
    ``one``)."""
    names, titles = _numbered(units, one), titles_for(units, one)
    markup = _title_pattern(units, one).sub(lambda m: html.escape(names[m.group(0)]), markup)
    questions = dict(questions_for(units))

    def title(match: re.Match) -> str:
        key = _NUMBER_KEYS.get(match.group(1))
        name = titles.get(key) or names.get(questions.get(key, ""), "")
        return f"\u201c{html.escape(name)}\u201d" if name else match.group(0)

    unit = titles["unit"]
    markup = _FOUNDATION.sub(f"\u201c{html.escape(unit)}\u201d", markup)
    return _QUESTION.sub(title, markup)


def _colour(d: float) -> tuple[str, str]:
    """The fill for ``d`` and a text colour that reads on it."""
    if not np.isfinite(d):
        return "#f0efec", "#52514e"
    share = min(abs(d), D_CAP) / D_CAP
    pole = LOWER if d < 0 else HIGHER
    rgb = [round(m + (p - m) * share) for m, p in zip(MIDDLE, pole, strict=True)]
    text = "#ffffff" if share > 0.55 else "#0b0b0b"
    return "#" + "".join(f"{v:02x}" for v in rgb), text


# The longest name the heatmap writes in full; the cell's hover and the CSV hold it whole.
HEATMAP_NAME = 30


def _label(x: float, y: float, name: Any, css: str, extra: str = "") -> str:
    """A heatmap label, cut to ``HEATMAP_NAME`` characters, the full name on hover."""
    full = html.escape(str(name))
    return (
        f'<g><title>{full}</title><text class="{css}" x="{x}" y="{y}"{extra}>'
        f"{html.escape(shortened(name, HEATMAP_NAME))}</text></g>"
    )


def heatmap(discovery: Any, conditions: list[Any], one: str = "cell", order: str = "") -> str:
    """Cohen's d of every feature (best-ranked first) and condition against the control, as
    an SVG at a readable size that scrolls sideways rather than shrinks: the features are the
    rows, or the conditions when there are more of them than features (owner, 2026-10-05);
    ● a candidate of the screen on every observation (``one``: the observation unit's word),
    ✓ also confirmed across repeats; ``order``: the key's line on it. Empty without tests."""
    if discovery is None or discovery.tests is None or not len(discovery.tests):
        return ""
    tests = discovery.tests
    features = list(discovery.ranking["feature"])
    present = set(tests["condition"])
    columns = [c for c in conditions if c in present] or sorted(present, key=str)
    named = tests["control_condition"].dropna() if "control_condition" in tests else []
    controls = sorted({str(c) for c in named})
    against = controls[0] if len(controls) == 1 else "its control"
    condition_title = f"condition, against {html.escape(against)}"
    feature_title = "feature, best-ranked first"
    transposed = len(columns) > len(features)
    rows, cols = (columns, features) if transposed else (features, columns)
    titles = (condition_title, feature_title) if transposed else (feature_title, condition_title)
    left, top, parts = _frame(rows, cols, titles)
    lookup = {(r.feature, r.condition): r for r in tests.itertuples()}
    for i, name in enumerate(rows):
        y = top + i * _CELL_H
        parts.append(_label(left - 8, y + _CELL_H / 2 + 4, name, "hm-row", ' text-anchor="end"'))
        for j, other in enumerate(cols):
            feature, condition = (other, name) if transposed else (name, other)
            row = lookup.get((feature, condition))
            parts.append(_square(row, feature, condition, (left + j * _CELL_W, y), one))
    parts.append("</svg>")
    # Scrolls sideways at its own size instead of shrinking to the page (owner, 2026-10-05).
    unpaired = declared_unpaired(unpaired_code(getattr(discovery, "settings", None)))
    few = f", alone where the {html.escape(one)}-level screen was not run (–: too few values)"
    few = few if (tests["status"] == TOO_FEW).any() else ""
    key = _heatmap_key(one, unpaired, few) + order
    return f'{key}<div class="heatmap-scroll">{"".join(parts)}</div>'


# A heatmap square's width and height.
_CELL_W, _CELL_H = 72, 24
# The room one character of an axis's title takes (``hm-axis``: 13 px, semi-bold).
_TITLE_CHAR = 7.5


def _frame(rows: list[Any], cols: list[Any], titles: tuple[str, str]) -> tuple[int, int, list[str]]:
    """The heatmap's left and top margins and its start: the SVG element, the axes' titles
    (``titles``: the rows', the columns') and the column labels."""
    row_title, col_title = titles
    # The column labels slant up to the right: room above and beside for the longest, and
    # for each axis's title (the rows' turned up its left side). With few rows or columns the
    # picture is as long as the title, which is moved to stay whole inside it.
    longest = max(len(shortened(c, HEATMAP_NAME)) for c in cols)
    title = 22
    left = title + 10 + 7 * max(len(shortened(r, HEATMAP_NAME)) for r in rows)
    top = title + 24 + round(4.2 * longest)
    half_y, half_x = (4 + _TITLE_CHAR * len(html.unescape(t)) / 2 for t in titles)
    width = max(left + _CELL_W * len(cols) + 10 + round(5.8 * longest), ceil(2 * half_x))
    height = max(top + _CELL_H * len(rows) + 10, ceil(2 * half_y))
    middle_x = min(max(left + _CELL_W * len(cols) / 2, half_x), width - half_x)
    middle_y = min(max(top + _CELL_H * len(rows) / 2, half_y), height - half_y)
    parts = [
        (
            f'<svg class="heatmap" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" '
            'aria-label="Cohen\'s d of every feature against the control">'
        ),
        (f'<text class="hm-axis" x="{middle_x}" y="16" text-anchor="middle">{col_title}</text>'),
        (
            f'<text class="hm-axis" x="16" y="{middle_y}" text-anchor="middle" '
            f'transform="rotate(-90 16 {middle_y})">{row_title}</text>'
        ),
    ]
    for j, name in enumerate(cols):
        x = left + j * _CELL_W + _CELL_W / 2
        parts.append(_label(x, top - 8, name, "hm-col", f' transform="rotate(-35 {x} {top - 8})"'))
    return left, top, parts


def _square(row: Any, feature: Any, condition: Any, corner: tuple[int, int], one: str) -> str:
    """One heatmap square at ``corner`` (x, y): d coloured, its mark (● a candidate, ✓ also
    confirmed) and its q-values on hover; "–" without a test."""
    x, y = corner
    d = float(row.d) if row is not None and row.d == row.d else float("nan")
    fill, ink = _colour(d)
    mark = ""
    if row is not None and bool(row.confirmed):  # with a candidate, or alone (#788)
        mark = " ✓"
    elif row is not None and bool(row.passes):
        mark = " ●"
    shown = "–" if not np.isfinite(d) else f"{d:+.2f}"
    tip = f"{feature}, {condition}: d {shown}"
    if row is not None and np.isfinite(row.q_cells):
        tip += f"; {one}-level q {p_value(row.q_cells)}"
    q_repeats = getattr(row, Q_UNPAIRED, getattr(row, "q_paired", np.nan))
    if np.isfinite(q_repeats):
        tip += f"; repeat means q {p_value(q_repeats)}"
    return (
        f'<g><title>{html.escape(tip)}</title><rect x="{x + 1}" y="{y + 1}" '
        f'width="{_CELL_W - 2}" height="{_CELL_H - 2}" rx="3" fill="{fill}"/>'
        f'<text x="{x + _CELL_W / 2}" y="{y + _CELL_H / 2 + 4}" text-anchor="middle" '
        f'fill="{ink}" class="hm-cell">{shown}{mark}</text></g>'
    )


def _heatmap_key(one: str, unpaired: bool = False, few: str = "") -> str:
    """The key first: which test each value and mark comes from (owner, 2026-10-02);
    ``unpaired``: the design is declared unpaired, so ✓ reads Welch's t-test; ``few``: when
    ✓ stands without the screen (too few values)."""
    test = (
        "Welch's t-test on the biological-repeat means (unpaired design)"
        if unpaired
        else "the paired t-test on the repeat means"
    )
    said = DIFFERS if unpaired else "reproducible across repeats"
    one = html.escape(one)
    return (
        '<p class="note hm-legend">Each square: Cohen\'s d of the condition against the '
        f"control on every {one}, as the {one}-level screen computes it "
        '(<span class="hm-key" style="background:#2a78d6"></span> lower · '
        '<span class="hm-key" style="background:#e34948"></span> higher, colour full at '
        f"|d| ≥ {D_CAP:g}). ● a candidate: the {one}-level screen's randomization test, "
        f"q ≤ 0.05, exploratory. ✓ also {said}: {test}, "
        f"q ≤ 0.05{few}. Hover a square for its q-values.</p>"
    )
