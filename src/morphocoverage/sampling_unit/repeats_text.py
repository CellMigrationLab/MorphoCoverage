"""The words of the comparison across biological repeats (“Do the features differ between
conditions?”, ``contrast_repeats``).

One table with a row per condition: the direction against the control of the
same repeat in every repeat, the mean and range of the per-repeat Cohen's d,
and from ``MIN_REPEATS`` repeats the paired t-test on the repeat means, raw and
normalised (log ratio to the control), with the sign-flip test in the full form
where it can reach 0.05. ``repeat_cautions`` gives its notes: what each test
assumes, what it costs in power, and why a test the repeats cannot support is
left out rather than flagged.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._caveats import assumption
from .._control import versus
from .._single_values import SINGLE_VALUES
from .._style import span
from .._too_few import none_run
from .._wording import NOT_CORRECTED, column_word, count, listing, p_value
from ..schema import observation_words
from .contrast_repeats import FEW_REPEATS, MIN_REPEATS, NO_SPREAD


def _range(values: pd.Series) -> str:
    """``-1.52 to 1.42``, or ``1.42`` for one value: statistics to two decimals."""
    low, high = float(values.min()), float(values.max())
    return f"{low:.2f}" if f"{low:.2f}" == f"{high:.2f}" else f"{low:.2f} to {high:.2f}"


def _repeats(contrast: Any) -> pd.DataFrame:
    """The across-repeat table, empty for a contrast made before it existed."""
    return getattr(contrast, "repeats", pd.DataFrame())


def _direction(row: dict[str, Any]) -> str:
    """``lower in 3 of 3``, ``higher in 3 of 3`` or ``2 lower, 1 higher``."""
    n, lower, higher = int(row["repeats"]), int(row["lower"]), int(row["higher"])
    if lower == n:
        return f"lower in {n} of {n}"
    if higher == n:
        return f"higher in {n} of {n}"
    same = n - lower - higher
    return f"{lower} lower, {higher} higher" + (f", {same} equal" if same else "")


def _page_p(row: dict[str, Any]) -> float:
    """The p of the paired t-test that is read: normalised, else raw."""
    normalised = row["p_paired_t_normalised"]
    return row["p_paired_t"] if pd.isna(normalised) else normalised


def _repeat_rows(contrast: Any, full: bool = False) -> tuple[list[list[str]], list[str]]:
    """One row per condition across the biological repeats, and the columns. The short form has
    the p of the page (``_page_p``); the full form the d of each repeat, the paired t-test on raw
    and on normalised values, and the sign-flip test."""
    words = observation_words(contrast.settings)[1]
    repeats = _repeats(contrast)
    flip = full and bool(repeats["p_sign_flip"].notna().any())
    tested = bool(repeats["p_paired_t"].notna().any())
    rows = []
    for row in repeats.to_dict("records"):
        cells = [versus(row["condition"], row["control_condition"]), _direction(row)]
        if not full:
            rows.append([*cells, *([p_value(_page_p(row))] if tested else [])])
            continue
        d = (
            "–"
            if pd.isna(row["d_mean"])
            else f"{row['d_mean']:+.2f} ({_range(pd.Series([row['d_min'], row['d_max']]))})"
        )
        cells.append(d)
        if tested:
            cells.append(p_value(row["p_paired_t"]))
            cells.append(p_value(row["p_paired_t_normalised"]))
        if flip:
            cells.append(p_value(row["p_sign_flip"]))
        rows.append(cells)
    columns = ["condition", "vs control, by repeat"]
    if not full:
        return rows, [*columns, *(["p of the paired t-test"] if tested else [])]
    columns.append(f"d {words} per repeat: mean (range)")
    columns += [
        *(["paired t, raw: p", "paired t, normalised: p"] if tested else []),
        *(["sign-flip: p"] if flip else []),
    ]
    return rows, columns


def where_the_numbers_are(contrast: Any) -> str:
    """What to read without a test within a repeat: the exploratory screen when it ran, and
    where every number is."""
    unit, units = observation_words(contrast.settings)
    every = "Every number is in the full report (report_full.txt)."
    if none_run(contrast.cells):  # no screen above, no d
        return every
    return (
        f"The {units} of one well share its conditions: the {unit}-level screen above is "
        "exploratory, and whether a difference is reproducible is tested on the biological "
        f"repeats. {every}"
    )


def _repeat_head(contrast: Any) -> str:
    repeats = _repeats(contrast)
    word = column_word(contrast.settings["repeat_col"])
    words = observation_words(contrast.settings)[1]
    held = sorted({int(n) for n in repeats["repeats"]})
    # Each condition's own number of repeats: one count when they share it, else the range.
    across = (
        f"the {count(held[0], word)}"
        if len(held) == 1
        else f"the {word}s, {span(held)} per condition"
    )
    return (
        f"Across {across} (each repeat's value is the mean of its {words}, paired with the "
        "control of the same repeat):"
    )


def repeat_cautions(contrast: Any, full: bool = True) -> list[str]:
    """The notes of the across-repeat table, once each (see ``contrast_repeats``): which
    tests ran and what they assume, in a sentence (``full=False``, the short report) or with
    the simulated power (``full=True``). None is a caution: the tests the repeats cannot
    support are left out, not flagged."""
    repeats = _repeats(contrast)
    if repeats.empty:
        return []
    word = column_word(contrast.settings["repeat_col"])
    notes = _untested_notes(repeats, word)
    if repeats["p_paired_t"].notna().any() and not full:
        notes.append(_short_paired_note(contrast, repeats, word))
    elif repeats["p_paired_t"].notna().any():
        notes.append(_full_paired_note(contrast, repeats, word))
    return notes


def _untested_notes(repeats: pd.DataFrame, word: str) -> list[str]:
    """The conditions with no paired test: those whose change is the same in every repeat,
    then those held in too few repeats (empty without)."""
    notes = []
    untested = repeats[repeats["status"] == FEW_REPEATS]
    flat = repeats[repeats["status"] == NO_SPREAD]
    if len(flat):  # enough repeats, no variance to test with: never "needs 3" (issue 90)
        names = listing([str(c) for c in flat["condition"]], 3)
        notes.append(
            assumption(
                f"{names} {'has' if len(flat) == 1 else 'have'} the same change in every "
                f"{word}, so the paired test has no variance to test with: no p is given, and "
                "the change is described by its direction and size."
            )
        )
    if len(untested):
        held = [int(n) for n in untested["repeats"]]
        names = listing([str(c) for c in untested["condition"]], 3)
        # Each condition's own number of repeats holding both sides (the range beyond three).
        numbers = (
            count(held[0], word)
            if len(set(held)) == 1
            else f"{listing([str(n) for n in held])} {word}s"
            if len(held) <= 3
            else f"{span(held)} {word}s"
        )
        notes.append(
            assumption(  # never a condition's name first, capitalised (audit 10, C21)
                f"With {numbers} holding both sides, {names} "
                f"{'is' if len(untested) == 1 else 'are'} described by direction and effect "
                f"size; the paired test across repeats needs {MIN_REPEATS}."
            )
        )
    return notes


def _short_paired_note(contrast: Any, repeats: pd.DataFrame, word: str) -> str:
    """The paired test in a sentence: what it keeps and which p the verdict
    reads (the short report)."""
    # As ``reading_text._paired``: the normalised p, the raw p where there is none.
    raw = repeats["p_paired_t"].notna() & repeats["p_paired_t_normalised"].isna()
    why = (
        "the feature is declared on the difference scale (scales)"
        if contrast.settings.get("scale") == "difference"
        else "a value of the feature is not positive, so there is no ratio to the control"
    )
    used = (
        f"the raw values: {why}"
        if raw[repeats["p_paired_t"].notna()].all()
        else "the normalised values, or the raw values for a feature with zero or negative values"
        + (
            f"; here for {listing([str(c) for c in repeats.loc[raw, 'condition']], 3)},"
            " where a repeat mean is not positive"
            if raw.any()
            else ""
        )
    )
    # "with 3 repeats only large effects" only where 3 is the most held (audit 10, C24).
    few = (
        f", but with 3 {word}s only large, consistent effects reach p ≤ 0.05"
        if repeats["repeats"].max() <= MIN_REPEATS
        else ""
    )
    return assumption(
        f"The paired t-test on the repeat means treats each {word} as one replicate: "
        f"it keeps false positives at 5%{few}. "
        f"'Reproducible across repeats' uses {used}. {NOT_CORRECTED}"
    )


def _full_paired_note(contrast: Any, repeats: pd.DataFrame, word: str) -> str:
    """The paired test's assumptions with its simulated power, the sign-flip test's when it
    ran, and its correction (the full report)."""
    unit = observation_words(contrast.settings)[0]
    flip = repeats["p_sign_flip"].notna().any()
    # Simulated with 30 cells a well: it says nothing of one value per repeat.
    cost = (
        ": small differences are missed more often"
        if contrast.settings.get(SINGLE_VALUES)
        else f" is power: with 3 {word}s and 30 cells a well, d 1.5 is found in 98, 90 and 63% of "
        f"experiments and d 1.0 in 85, 67 and 39% as {word}s differ by 0, 0.25 and 0.5 "
        "cell SD (data/simulations/test_choice.py)"
    )
    return assumption(
        f"Across {word}s, the paired t-test on the repeat means (as in SuperPlots) "
        f"treats each {word} as one replicate and assumes the differences (raw) or the "
        "log ratios to the control (normalised) are normally distributed and "
        f"independent between {word}s. It keeps false positives at 5% when the effect "
        f"varies between {word}s, which the {unit}-level test does not; the cost{cost}"
        + (
            "; the exact sign-flip test (full report) assumes only that each "
            "difference is as likely positive as negative"
            if flip
            else ""
        )
        + ". "
        + NOT_CORRECTED
    )


__all__ = ["repeat_cautions"]
