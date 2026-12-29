"""'The tests behind the reading' on the HTML page (private; ``html_report``; owner, 2026-10-02,
after an audit found it hard to read): what each test is, first, then one table per test, built
from the results rather than cut from the text report.

- **The tests, in short**: each test in a paragraph (what it compares, on which unit, and its
  role, ``_statistics_roles``: the paired t-test assesses whether a difference is reproducible
  across biological repeats, the screen is exploratory), what comparing cells
  means, Cohen's d in each table and p.
- **Across repeats** (the result): every feature and condition: the direction in each repeat,
  the change, the mean and range of the per-repeat d and p (``_families``), the
  verdict, the raw values folded; its rows (``across_frame``) give each figure's legend.
- **Cell-level screen** (exploratory): the balance of the repeats, d on the cells, p and
  p in the version the report trusts, and for the readout how often it gives p <= 0.05
  with no effect; the readout's other versions folded, never a version whose control comes from
  repeats the condition was not imaged in.
- **Beyond the mean** (a fingerprint declared): each statistic's value and p;
  **Reagents**: its paragraph from the text report.

The plan for the next experiment is not on this card (owner, 2026-10-02); the card's "Details"
holds the section's assumptions only (``page_assumptions``). Each table can be saved as CSV
(``_html_data``); every number is also in the full text.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._caveats import _SENTENCE_END, _assumption_block, assumption, assumption_lines
from .._gels import BLOTS
from .._statistics_roles import (
    EVIDENCE_NOTE,
    UNPAIRED_EVIDENCE_NOTE,
    across_column,
    compares_the,
    comparing_observations,
)
from .._too_few import TOO_FEW
from .._unequal_words import unequal_words
from .._unpaired_declared import declared_unpaired
from .._wording import count, listing, p_value, unpaired_code
from ..metadata import CONDITION_COLUMN
from ..sampling_unit._discovery_ranking import none_screened
from ..sampling_unit._reading_cells import (
    FIELDS_NOT_COUNTED,
    chance_words,
    decided_for,
    too_few_words,
)
from ..sampling_unit.cells_text import (
    ONE_REPEAT_CHANCE,
    balance_lines,
    few_not_run,
    not_run_lines,
    still_run,
)
from ..sampling_unit.distribution import shift_words, spread_words
from ..sampling_unit.legend_text import TEXT as LEGEND
from ..sampling_unit.legend_text import Drawn, feature_counts, figure_legend, same_number
from ..sampling_unit.reading_text import one_repeat
from ..sampling_unit.repeat_plan_text import plan_parts
from ..sampling_unit.repeats_verdict import _order, across_frame
from ..sampling_unit.unpaired_text import unpaired_legend
from ._exploratory import exploratory_html
from ._families import _CELL_VERSIONS
from ._feature_space import with_table
from ._html_across import _across, _direction, _table
from ._html_data import data_buttons, write_csv
from ._html_tabs import OFF_PAGE, tabs_html, test_blocks
from ._rare_share import share_column, with_share
from ._sampling_unit import UNIT_KEY, no_field
from ._unpaired_screen import report_inputs
from .answers.conditions import TEXT

# The readout's cell-level versions: (label, column suffix, chance columns), the suffixes
# the discovery's (``_families``).
_VERSIONS = tuple(
    (
        f"{'balanced' if balanced else 'as provided'}, {'normalised' if normalised else 'raw'}",
        _CELL_VERSIONS[(normalised, balanced)],
        ("chance_balanced_low", "chance_balanced_high")
        if balanced
        else ("chance_low", "chance_high"),
    )
    for balanced in (True, False)
    for normalised in (True, False)
)
# The version of a test that was not run (``contrast_cells.too_few_values``).
NOT_RUN = "not run: too few values"


def _drawn(result: Any, feature: Any, by_field: bool) -> Drawn:
    """What the figure of ``feature`` draws, and on which values its tests are."""
    setup, tests = result.setup, result.discovery.tests
    tests, blot = tests[tests["feature"].eq(feature)], setup.observation_unit in BLOTS
    return Drawn(
        setup.scale_of(feature),
        by_field,
        "normalised" if setup.normalize else "blot" if blot else "raw",
        bool(tests["normalised"].all()),
        same_number(tests["balanced"].astype(bool)),
        (setup.figure_control or {}).get(CONDITION_COLUMN),
    )


def figure_legends(
    result: Any,
    objects: pd.DataFrame | None = None,
    fovs: pd.DataFrame | None = None,
    figures: Mapping[str, Sequence[Any]] | None = None,
) -> dict[str, str]:
    """Each feature's figure legend (``legend_text.figure_legend``): its rows of the table
    across repeats, its points shown from the tables given (a labelled state's share: the
    fields, as its figure draws them, #556); its panels from its ``figures``, when given."""
    contrast, setup = result.results.get("contrast"), result.setup
    frame = across_frame(result.discovery, setup.unit_word)
    if contrast is None or frame.empty:
        return {}
    shown = {}
    share = share_column(setup)
    if objects is not None and fovs is not None:
        # Counted on the tables the contrast read (paired, or the screen's): bx B5.
        objects, fovs, common = report_inputs(objects, fovs, setup, result.settings)
        objects = with_share(objects, setup)
        features = [f for f in dict.fromkeys(frame["feature"]) if f in objects.columns]
        shown = feature_counts(objects, fovs, features, contrast, common, share)
    legends, unpaired = {}, result.results.get("unpaired")
    for feature, rows in frame.groupby("feature", sort=False):
        drawn = _drawn(result, feature, feature == share and feature in shown)
        if feature in (figures or {}):
            drawn = drawn.of_figures(figures[feature])
        text = figure_legend(contrast, rows, setup.unit_words, shown.get(feature), drawn)
        if text and unpaired is not None:
            text += unpaired_legend(unpaired, feature)
        if text:
            tested = rows["p"].notna().any() or "(C) P" in text or unpaired is not None
            legends[feature] = f"{text} {LEGEND.corrected}" if tested else text
    return legends


def _chance(row: Any, columns: tuple[str, str]) -> str:
    low, high = (row.get(c, np.nan) for c in columns)
    return chance_words(low, high) or "–"


def _version(normalised: Any, balanced: Any) -> str:
    return f"{'balanced' if balanced else 'as provided'}, {'normalised' if normalised else 'raw'}"


def _cells(result: Any, folder: Path) -> str:
    """The cell-level screen: the version trusted, and the readout's others folded."""
    discovery, contrast = result.discovery, result.results.get("contrast")
    cells = getattr(contrast, "cells", None)
    by_condition = (
        {r["condition"]: r for _, r in cells.iterrows()} if cells is not None and len(cells) else {}
    )
    readout = result.setup.readout
    if discovery is None or not len(discovery.tests):
        return ""
    frame = _screen_frame(_order(discovery.tests, discovery))
    chance = _chances(frame, by_condition, readout)
    frame["p_le_0.05_with_no_effect"] = chance
    many = frame["feature"].nunique() > 1
    rows = _cells_rows(frame, chance, many)
    columns = (["feature"] if many else []) + [
        "condition",
        f"{result.setup.unit_words} (vs control)",
        f"d ({result.setup.unit_words})",
        "p",
        "candidate",
    ]
    columns += [] if many else [_chance_column(contrast)]
    caption = _cells_caption(result, frame, chance, many)
    code = unpaired_code(getattr(result, "settings", None))
    saved = frame.assign(**across_column(frame, code, result.results.get("unpaired")))
    files = [(write_csv(saved, folder, "tests_cell_level.csv"), "Data (CSV)")]
    body = caption + _table(columns, rows, "rows") + f'<p class="tools">{data_buttons(files)}</p>'
    column = _chance_column(contrast)
    return body + _other_versions(
        by_condition, frame, readout, result.setup.unit_words, column, unpaired=code is not None
    )


def _chances(frame: pd.DataFrame, by_condition: dict, readout: str) -> list[str]:
    """Per row, how often the readout's version gives p <= 0.05 with no effect; "–" for
    another feature or without it."""
    chance = []
    for r in frame.itertuples():
        row = by_condition.get(r.condition) if r.feature == readout else None
        columns = next((c for label, _, c in _VERSIONS if label == r.version), None)
        chance.append(_chance(row, columns) if row is not None and columns else "–")
    return chance


def _cells_rows(frame: pd.DataFrame, chance: list[str], many: bool) -> list[list[str]]:
    """The screen's table rows: the feature with ``many``, else how often the test gives
    p <= 0.05 with no effect, last."""
    return [
        ([r.feature] if many else [])
        + [
            r.condition,
            f"{int(r.cells)} vs {int(r.control_cells)}" if pd.notna(r.cells) else "–",
            f"{r.d:+z.2f}" if pd.notna(r.d) else "–",
            p_value(r.p),
            "not run" if r.version == NOT_RUN else "yes" if r.candidate else "no",
        ]
        + ([] if many else [c])
        for r, c in zip(frame.itertuples(), chance, strict=True)
    ]


def _screen_frame(tests: pd.DataFrame) -> pd.DataFrame:
    """The screen's rows from ``tests``, the discovery's (every feature and condition)."""
    return pd.DataFrame(
        {
            "feature": tests["feature"],
            **({"table": tests["table"]} if "table" in tests else {}),
            "condition": tests["condition"],
            "cells": tests["observations"],
            "control_cells": tests["control_observations"],
            "version": [
                NOT_RUN if status == TOO_FEW else _version(n, b)
                for n, b, status in zip(
                    tests["normalised"], tests["balanced"], tests["status"], strict=True
                )
            ],
            "d": tests["d"],
            "p": tests["p_cells"],
            "candidate": tests["passes"],
            "few_repeats": tests["few_repeats"],
        }
    )


def _cells_caption(result: Any, frame: pd.DataFrame, chance: list[str], many: bool) -> str:
    """What the screen's table holds, the balance of the repeats, and with several features
    how often the test gives p <= 0.05 with no effect, for the readout."""
    readout = result.setup.readout
    versions = [v for v in dict.fromkeys(frame["version"]) if v != NOT_RUN]
    many_words = html.escape(result.setup.unit_words)
    said = TEXT.tests["screen"].format(many=many_words, versions=listing(versions, 3))
    caption = f"<p>{said}</p>" if versions else ""
    # The balance of the repeats, once, here (owner, 2026-10-02).
    warning = unequal_words(frame["few_repeats"], result.setup.unit_words)
    lines = balance_lines(result.results.get("contrast"), warning)
    caption += "".join(f"<p>{html.escape(line)}</p>" for line in lines)
    caption += _not_run_caption(result, frame, many)
    known = [(r.condition, c) for r, c in zip(frame.itertuples(), chance, strict=True) if c != "–"]
    if known and many:
        rates = "; ".join(f"{condition}: {c}" for condition, c in known)
        said = TEXT.tests["chance"].format(
            readout=readout, rates=rates, not_counted=FIELDS_NOT_COUNTED
        )
        caption += f"<p>{html.escape(said)}</p>"
    return caption


def ranking_note(discovery: Any) -> str:
    """The order of the ranking, as the text report says it (owner, 23 December 2026), under the
    best-ranked features and in the heatmap's key; empty when no feature ranks."""
    if discovery is None or not discovery.top():
        return ""
    return f'<p class="note">{html.escape(discovery._ranked_by())}.</p>'


def _not_run_caption(result: Any, frame: pd.DataFrame, many: bool) -> str:
    """The conditions the screen was not run for, and why: the readout's, or with several
    features how many tests; empty without."""
    left = frame[frame["version"] == NOT_RUN]
    if not len(left):
        return ""
    lines = not_run_lines(result.results.get("contrast"))
    if many:
        words = (result.setup.unit_word, result.setup.unit_words)
        tests = result.discovery.tests
        every = none_screened(tests)
        some = "" if every else f" for {count(len(left), 'comparison')}"
        code = unpaired_code(getattr(result, "settings", None))
        lines = [
            f"{too_few_words(words, some)}. {decided_for(tests[tests['status'] == TOO_FEW], code)}"
        ]
        lines += [few] if (few := few_not_run(result.results.get("contrast"))) else []
    lines += [still] if (still := still_run(result.results.get("contrast"))) else []
    return "".join(f"<p>{html.escape(line)}</p>" for line in lines)


def _chance_column(contrast: Any) -> str:
    """The chance column's name: with one biological repeat, what its p is for (decision 91)."""
    one = contrast is not None and one_repeat(contrast)
    return ONE_REPEAT_CHANCE if one else "p ≤ 0.05 with no effect"


def _other_versions(
    by_condition: dict,
    frame: pd.DataFrame,
    readout: str,
    unit: str = "observations",
    chance_column: str = "p ≤ 0.05 with no effect",
    unpaired: bool = False,
) -> str:
    """The readout's other versions of the screen, the contrast's own numbers (``unpaired``:
    the screen of unpaired tables, normalised to the control over the whole table)."""
    shown = set(
        zip(
            frame.loc[frame["feature"] == readout, "condition"],
            frame.loc[frame["feature"] == readout, "version"],
            strict=True,
        )
    )
    rows, skipped = [], []
    for condition, row in by_condition.items():
        for label, suffix, chance in _VERSIONS:
            if (condition, label) in shown or pd.isna(row.get(f"p_{suffix}")):
                continue
            if label.startswith("as provided") and row.get("withheld", False):
                skipped.append(str(condition))
                continue
            rows.append(
                [
                    condition,
                    label,
                    f"{row[f'd_{suffix}']:+z.2f}",
                    p_value(row[f"p_{suffix}"]),
                    _chance(row, chance),
                ]
            )
    if not rows and not skipped:
        return ""
    names = html.escape(listing(sorted(set(skipped)), 4))
    note = f"<p>{TEXT.tests['withheld'].format(conditions=names)}</p>" if skipped else ""
    how = TEXT.tests["other versions, unpaired" if unpaired else "other versions"]
    columns = ["condition", "version", f"d ({unit})", "p"]
    columns.append(chance_column)
    title = TEXT.tests["versions"].format(readout=html.escape(readout))
    return (
        f"<details><summary>{title}</summary>"
        f"<p>{how.format(many=html.escape(unit))} </p>"
        + note
        + (_table(columns, rows, "rows") if rows else "")
        + "</details>"
    )


def _beyond(result: Any, folder: Path) -> str:
    distribution = result.results.get("distribution")
    tests = getattr(distribution, "tests", None)
    if tests is None or not len(tests):
        return ""
    names = {
        "spread": "spread (SD ratio)",
        "q10": "10% quantile",
        "q50": "median",
        "q90": "90% quantile",
    }
    rows = []
    for _, r in tests.iterrows():
        value = spread_words(r) if r["statistic"] == "spread" else shift_words(r).split(" ", 2)[-1]
        rows.append(
            [
                r["feature"],
                r["condition"],
                names.get(r["statistic"], r["statistic"]),
                value,
                _direction(int(r["lower"]), int(r["higher"]), int(r["repeats"])),
                p_value(r["p"]),
            ]
        )
    frame = with_table(tests.drop(columns=["values"]), result.setup)
    files = [(write_csv(frame, folder, "tests_beyond_the_mean.csv"), "Data (CSV)")]
    caption = f"<p>{TEXT.tests['beyond the mean']}</p>" + exploratory_html(result, "conditions")
    columns = [
        "feature",
        "condition",
        "statistic",
        "value: mean (range)",
        "in the repeats",
        "p",
    ]
    return caption + _table(columns, rows, "rows") + f'<p class="tools">{data_buttons(files)}</p>'


def _explainer(result: Any, kinds: Sequence[str]) -> str:
    """The tests, in short: one paragraph per test on the page, then d and p. The test across
    biological repeats is the paired t-test, or Welch's under a declared unpaired design; the
    screen is balanced and normalised within each repeat, or, of unpaired tables (owner decision
    68), normalised to the control over the whole table and never balanced."""
    unit, one = result.setup.unit_words, result.setup.unit_word
    code = unpaired_code(getattr(result, "settings", None))
    unpaired = declared_unpaired(code)
    in_fields = not no_field((getattr(result, "settings", None) or {}).get(UNIT_KEY))
    places = {
        "many": unit,
        "One": one.capitalize(),
        "compares": compares_the(unit),
        "comparing": comparing_observations(unit, in_fields),
        "versions": TEXT.versions["paired" if code is None else "not paired"],
        "evidence": UNPAIRED_EVIDENCE_NOTE if unpaired else EVIDENCE_NOTE,
    }
    keys = ["across, unpaired" if unpaired else "across", "screen"]
    keys += [kind for kind in ("Beyond the mean", "Reagents") if kind in kinds]
    said = [
        [html.escape(text.format(**places)) for text in TEXT.explained[key]]
        for key in (*keys, "d", "p")
    ]
    items = "".join(f"<dt>{name}</dt><dd>{text}</dd>" for name, text in said)
    return f'<h4>The tests, in short</h4><dl class="tests-explained">{items}</dl>'


def tests_section(result: Any, rest: str, render: Callable[[str], str], folder: Path) -> str:
    """The tests behind the reading (see the module); ``rest`` is the text report's part
    below the readings, for Reagents and the cautions. The plan for the next experiment is
    not on this card (owner, 2026-10-02), nor are the assumptions (under "Details")."""
    head, blocks, tail = test_blocks(rest)
    cautions = [p for p in tail if p.strip().startswith("⚠️")]
    across, _ = _across(result, folder)
    if not across:
        kept = [p for kind, block in blocks.items() if kind not in OFF_PAGE for p in block]
        return render("\n".join([*head, *kept, *cautions]))
    items = [("Across repeats", "", across)]
    cells = _cells(result, folder)
    if cells:
        items.append((f"{result.setup.unit_word.capitalize()}-level screen", "", cells))
    beyond = _beyond(result, folder)
    if beyond:
        items.append(("Beyond the mean", "", beyond))
    if "Reagents" in blocks:
        items.append(("Reagents", "", render("\n".join(blocks["Reagents"]))))
    return (
        _explainer(result, [name for name, _, _ in items])
        + tabs_html("tests", items, "Tests")
        + (render("\n".join(cautions)) if cautions else "")
    )


def _plain(text: str) -> str:
    return " ".join(str(text).split()).rstrip(".").lower()


def page_assumptions(section: str, contrast: Any, tests: str = "") -> str:
    """The standing assumptions of the full ``section`` text, each once, as an "Assumptions:"
    list: what the card's "Details" holds. The plan's are left to the plan (``contrast``'s
    ``plan_parts``), which is not on this card; nor the sentences of the
    ``tests`` above it."""
    lines = section.splitlines()
    found: list[str] = []
    for index in range(len(lines)):
        block = _assumption_block(lines, index)
        if block is not None:
            texts = block[1] if block[2] else _SENTENCE_END.split(block[1][0])
            found += [t for t in texts if t not in found]
    shown = html.unescape(re.sub(r"<[^>]+>", " ", tests))
    for note in (n for n in (UNPAIRED_EVIDENCE_NOTE, EVIDENCE_NOTE) if n in shown):
        found = [t.replace(note, "").strip() for t in found]
    parts = [[s for s in _SENTENCE_END.split(t) if s not in shown] for t in found]
    found = [" ".join(part) for part in parts if part]
    plan = [_plain(n) for n in plan_parts(contrast, 0, full=True)[1]] if contrast else []
    kept = [t for t in found if not any(_plain(t).startswith(n) for n in plan)]
    return "\n".join(assumption_lines([assumption(t) for t in kept], 2, detail="full"))
