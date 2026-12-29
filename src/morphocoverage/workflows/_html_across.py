"""The table across repeats on the HTML page (private; ``_html_tests``, ``html_report``): one
row per feature and condition, the direction in the repeats, the change, the per-repeat d, p,
p and the verdict, saved as ``tests_across_repeats.csv``.

With exactly 3 biological repeats (the minimum for a test) each row also shows the three
repeat contrasts and the t-based 95% interval of the effect, and the caption says once that
this is very limited biological replication (plan v2, owner, 2026-10-06); the CSV always
carries them (``repeat_contrasts``, ``ci_low``, ``ci_high``).
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .._statistics_roles import REPRODUCIBILITY_ROLE
from .._style import low_to_high
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import change, contrasts_words, p_value, unpaired_code
from ..sampling_unit._discovery_tests import declared_scales
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.reading_text import LIMITED_REPLICATION
from ..sampling_unit.repeats_verdict import across_frame, medians_differ
from ._html_data import data_buttons, write_csv
from ._html_tabs import folded_rows

# Under the table: what the change of the median adds (owner, 26 December 2026).
MEDIAN_NOTE = (
    "Change of the median: calculated in each repeat, then averaged. When it is far from "
    "the change, a few very high or very low values move the mean. The tests compare the means."
)

# The verdict's cells: never broken within a word (``_html_style``).
WHOLE_WORDS = ' class="words"'


def _table(columns: Sequence[str], rows: Sequence[Sequence[str]], name: str) -> str:
    """A sortable table, its first rows and a button above that."""
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join(
        "<tr>"
        + "".join(
            f"<td{WHOLE_WORDS if column == 'verdict' else ''}>{html.escape(str(v))}</td>"
            for column, v in zip(columns, row, strict=True)
        )
        + "</tr>"
        for row in rows
    )
    inside = f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody>"
    return folded_rows(inside, len(rows), name)


def _direction(lower: int, higher: int, n: int) -> str:
    if n == 0:
        return "–"
    if lower == n:
        return f"lower in {n} of {n}"
    if higher == n:
        return f"higher in {n} of {n}"
    return f"lower in {lower}, higher in {higher} of {n}"


def d_per_repeat(row: Any) -> str:
    """``-0.57 (-1.13 to -0.09)``: the mean and range of the per-repeat d of a table row
    (the mean alone for one repeat)."""
    mean, low, high = row.d_per_repeat_mean, row.d_per_repeat_min, row.d_per_repeat_max
    if pd.isna(mean):
        return "–"
    low_text, high_text = f"{low:+.2f}", f"{high:+.2f}"
    if low_text == high_text:
        return f"{mean:+.2f}"
    return f"{mean:+.2f} ({low_to_high(low_text, high_text)})"


def _declared(result: Any) -> str:
    """``; declared in the Setup: velocity, the difference``: the scales the Setup declares
    (plan v2, owner, 2026-10-06), which replace the rule; empty without."""
    return declared_scales(getattr(result.setup, "scales", None))


def _limited(row: Any) -> list[str]:
    """Each repeat's change and the 95% t interval of a row on exactly 3 repeats; dashes on
    another row of the same table."""
    if row.repeats != MIN_REPEATS or not isinstance(row.repeat_contrasts, str):
        return ["–", "–"]
    interval = (
        low_to_high(change(row.ci_low, row.values), change(row.ci_high, row.values))
        if pd.notna(row.ci_low)
        else "–"
    )
    return [contrasts_words(row.repeat_contrasts, row.values), interval]


def _caption(result: Any, medians: bool, three: bool) -> str:
    """What the table across repeats compares, and how to read its columns."""
    return (
        "<p>Each condition against the control of the same biological repeats, on the "
        "repeat means divided by that control's mean. Change: the condition's mean over the "
        "control's, a fold change (the geometric mean over the repeats; the difference of the "
        "means for a feature with a value that is not positive, the same scale for every "
        f"condition{html.escape(_declared(result))}), so a significant change can be read for "
        "its size. Significant: p ≤ 0.05. d: Cohen's d of the "
        f"{html.escape(result.setup.unit_words)}, as in the figures and the "
        "heatmap; the d of each repeat is calculated within that repeat.</p>"
        + (f"<p>{html.escape(MEDIAN_NOTE)}</p>" if medians else "")
        + (f"<p>{html.escape(LIMITED_REPLICATION)}</p>" if three else "")
    )


def _on_raw_values(frame: pd.DataFrame, many: bool) -> str:
    """The same test on the raw differences, folded; empty when no row was normalised."""
    raw_rows = [
        ([r.feature] if many else []) + [r.condition, p_value(r.p_raw)]
        for r in frame.itertuples()
        if r.values == "normalised" and pd.notna(r.p_raw)
    ]
    return (
        "<details><summary>On raw values</summary><p>The same test on the raw differences "
        "between the repeat means (not divided by each repeat's control mean): a shift shared "
        "by a whole repeat, such as a staining batch, stays in it. Shown for comparison; the "
        "verdict uses the normalised values.</p>"
        + _table((["feature"] if many else []) + ["condition", "p"], raw_rows, "rows")
        + "</details>"
        if raw_rows
        else ""
    )


def _across(result: Any, folder: Path) -> tuple[str, int]:
    """The paired t-test across repeats: the table, its raw values folded, and its row count."""
    contrast, setup = result.results.get("contrast"), result.setup
    frame = across_frame(result.discovery, contrast, setup.readout, setup.unit_word)
    if frame.empty:
        return "", 0
    code = unpaired_code(getattr(result, "settings", None))
    if code is not None:
        # The exploratory screen of an unpaired table (owner decision 68): no repeat was
        # paired, so there is no row to give, never "higher in 1 of 1" or "needs 3 repeats".
        said = (
            "No paired test: the design is declared unpaired. The test across biological "
            "repeats, Welch's t-test on their means, is in “Unpaired design, declared”."
            if declared_unpaired(code)
            else f"No test across repeats: {not_paired(code)}, so the paired "
            "t-test on the repeat means, which "
            f"{REPRODUCIBILITY_ROLE}, was skipped. The conditions were compared over the "
            "whole table: see the screen's tab."
        )
        return f"<p>{html.escape(said)}</p>", 0
    many = frame["feature"].nunique() > 1
    # Exactly 3 repeats: each repeat's change and the 95% t interval (plan v2).
    three = bool((frame["repeats"] == MIN_REPEATS).any())
    medians = "median_change" in frame and medians_differ(frame["change"], frame["median_change"])
    rows = []
    for r in frame.itertuples():
        row = [r.feature] if many else []
        row += [r.condition, r.verdict, _direction(r.lower, r.higher, r.repeats)]
        row += [change(r.change, r.values)]
        row += [change(r.median_change, r.values)] if medians else []
        row += _limited(r) if three else []
        row += [f"{r.d:+.2f}" if pd.notna(r.d) else "–", d_per_repeat(r), p_value(r.p)]
        rows.append(row)
    columns = (["feature"] if many else []) + ["condition", "verdict", "in the repeats", "change"]
    columns += ["change of the median"] if medians else []
    columns += ["change in each repeat", "95% t interval"] if three else []
    columns += ["d", "mean of the d of each repeat (range)", "p"]
    files = [(write_csv(frame, folder, "tests_across_repeats.csv"), "Data (CSV)")]
    raw = _on_raw_values(frame, many)
    shown = _table(columns, rows, "rows") + f'<p class="tools">{data_buttons(files)}</p>' + raw
    return _caption(result, medians, three) + shown, len(rows)
