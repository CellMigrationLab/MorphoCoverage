"""The cell-level screen in a condition's reading (``reading_text``): the version of the test
trusted most (balanced and normalised, balanced, normalised, raw), its corrected and
uncorrected p, and how often it gives p <= 0.05 without an effect, in words; and the heading
of the readings (``reading_head``): which test decides, over the whole table, with too few
repeats, or across the repeats.
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd

from .._statistics_roles import REPRODUCIBILITY_ROLE, UNPAIRED_ROLE
from .._style import low_to_high
from .._too_few import MIN_PER_REPEAT, MIN_VALUES, none_run
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import listing, p_value, percent, unpaired_code
from ..schema import observation_words
from ._experiments import family_words
from .contrast_cells import ALPHA
from .contrast_repeats import MIN_REPEATS, TREND_REPEATS

_VALUES = {
    None: "values normalised to each repeat's control",
    "ratio": "values normalised to each repeat's control, as declared in the Setup",
    "difference": "the differences from each repeat's control, as declared in the Setup",
}


def too_few_words(words: tuple[str, str], conditions: str = "") -> str:
    """That the cell-level screen was not run, for which ``conditions``, and the limits
    (``contrast_cells.too_few_values``); ``words``: the observations' singular and plural."""
    return (
        f"The {words[0]}-level screen (exploratory) was not run{conditions}: it needs at least "
        f"{MIN_PER_REPEAT} {words[1]} in a typical repeat (the median) and {MIN_VALUES} in "
        "total, for the condition and for its control"
    )


def decided_by(repeats: int, code: str | None = None) -> str:
    """What answers without the screen, with ``repeats`` biological repeats: the test on the
    repeat means, or with too few a description, and what would allow a test. ``code``: why
    the repeats were not paired."""
    if declared_unpaired(code):
        return (
            "Only Welch's t-test on the biological-repeat means can say whether the feature "
            "differs."
        )
    if code is None and repeats >= MIN_REPEATS:
        return "The paired t-test on the repeat means decides alone."
    more = (
        f"With {MIN_REPEATS} biological repeats"
        if code is None
        else f"With {MIN_REPEATS} biological repeats that each hold the condition and its control "
        "(or an unpaired design, declared)"
    )
    return (
        f"The values are described. {more}, a test on the repeat means can say whether the "
        "difference is reproducible."
    )


def decided_for(rows: pd.DataFrame, code: str | None = None) -> str:
    """``decided_by`` for the tests ``rows`` of a discovery left without the screen: one
    sentence, or, when some hold enough repeats and others do not, one for each, named."""
    enough = rows["repeats"] >= MIN_REPEATS
    parts = [rows[enough], rows[~enough]]
    said = [decided_by(int(part["repeats"].max()), code) if len(part) else "" for part in parts]
    if not all(said) or said[0] == said[1]:
        return said[0] or said[1]
    named = [list(dict.fromkeys(part["condition"].astype(str))) for part in parts]
    if set(named[0]) & set(named[1]):  # a condition whose features hold different repeats
        named = [[f"{r.feature} ({r.condition})" for r in part.itertuples()] for part in parts]
    return " ".join(
        f"For {listing(names, 4)}: {words[0].lower()}{words[1:]}"
        for names, words in zip(named, said, strict=True)
    )


def unresolved_columns(value: Any) -> list[str]:
    """The p columns a cell-table row's ``unresolved`` names: the list itself, or its form in
    a CSV the table was written to and read back (``"['p_cells']"``, ``"[]"``: pandas writes a
    list as its repr) or as the array a Parquet file gives back, or none when the cell is
    empty. Any other value is refused, never read as "not unresolved" (review of #681)."""
    if isinstance(value, (list, tuple, np.ndarray)):  # an array: read back from Parquet
        return [str(column) for column in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = value.strip() if isinstance(value, str) else None
    if text == "":
        return []
    parsed = _literal(text) if text is not None else None
    if isinstance(parsed, list) and all(isinstance(column, str) for column in parsed):
        return parsed
    raise ValueError(f"a cell table's unresolved column holds a list of p columns, not {value!r}")


def _literal(text: str) -> Any:
    """``text`` read as a Python literal, or ``text`` itself when it is not one (refused by
    ``unresolved_columns``, as any value that is not a list of p columns)."""
    try:
        return ast.literal_eval(text)
    # fallback: not a literal; the caller refuses it with the value named
    except (ValueError, SyntaxError):
        return text


def _cell_version(row: pd.Series) -> tuple[str, float, float, float, float, float]:
    """``(label, d, q, chance low, chance high, p)`` of the most trustworthy cell-level test
    computed (balanced and normalised, balanced, normalised, raw): its corrected and its
    uncorrected p."""
    chance = (row["chance_low"], row["chance_high"])
    balanced = (row.get("chance_balanced_low", np.nan), row.get("chance_balanced_high", np.nan))
    versions = [
        ("balanced, normalised", "d_balanced_normalised", "p_balanced_normalised", balanced),
        ("balanced", "d_balanced", "p_balanced", balanced),
        ("normalised", "d_cells_normalised", "p_cells_normalised", chance),
        ("raw", "d_cells", "p_cells", chance),
    ]
    # As provided, a control pooled from repeats the condition was not imaged in gets no
    # number (cells_text): only the balanced test, against its own repeats' control.
    pooled = row.get("other_control_repeats", 0) > 0
    unresolved = unresolved_columns(row.get("unresolved"))
    for label, d, p, limits in versions[:2] if pooled else versions:
        if p in unresolved:
            # The version read is numerically unresolved: no q, and no other version instead.
            return label, float(row[d]), np.nan, np.nan, np.nan, np.nan
        if pd.notna(row.get(p)):
            q = float(row[p.replace("p_", "q_", 1)])
            return label, float(row[d]), q, *map(float, limits), float(row[p])
    return "", np.nan, np.nan, np.nan, np.nan, np.nan


# What the chance of p <= 0.05 without an effect leaves out (owner, 25 December 2026).
FIELDS_NOT_COUNTED = "differences between fields are not counted here"


def chance_words(low: float, high: float) -> str:
    """How often the cell-level test gives p <= 0.05 without an effect, in words: "at least",
    since ``FIELDS_NOT_COUNTED``."""
    if pd.isna(low):
        return ""
    if np.isclose(low, high):
        return f"at least {percent(low)}"
    return low_to_high(percent(low), percent(high))


# One biological repeat (owner decision 91): the cell-level comparison describes the cells
# imaged; its p and q check the data's distribution; reproducibility needs biological repeats.
ONE_REPEAT_SCREEN = "a check of the data's distribution, not of reproducibility"


# The screen over a whole table (repeats not paired, ``repeat_col=None``), as main read it:
# the one-repeat caution, its repeat named as the whole table by ``reading_text._whole``.
WHOLE_TABLE_CHANCE = "whole"


def _chance_sentence(chance: str, single: bool | str = False) -> str:
    """How often the cell-level test gives p <= alpha with no real effect; with one repeat
    the variation between repeats is not seen, so the range is for typical variation, and it
    says what the p is for (decision 91). ``single=WHOLE_TABLE_CHANCE``: a whole table, which
    cannot show the variation between repeats either (the caution ``_whole`` rewrites)."""
    if single == WHOLE_TABLE_CHANCE:
        return (
            f"one repeat cannot show how much repeats vary: at typical variation, with no real "
            f"effect this test gives p ≤ {ALPHA:g} in {chance} of experiments"
        )
    if single:
        return (
            f"what its p is for: at typical variation between biological repeats, which one "
            f"repeat cannot show, it gives p ≤ {ALPHA:g} in {chance} of experiments whose "
            "conditions do not differ"
        )
    least = chance if chance.startswith("at least") else f"at least {chance}"
    return (
        f"with no real effect it gives p ≤ {ALPHA:g} in {least} of experiments like this one: "
        f"{FIELDS_NOT_COUNTED}"
    )


def _why_raw(row: pd.Series, label: str, units: str) -> str:
    """What the raw pooled test does that the version read does not (``units``: the
    observations' plural word)."""
    if row["other_control_repeats"] > 0:
        return "it pools the control of repeats this condition was not imaged in"
    if label.startswith("balanced"):
        return f"it lets the repeat with most {units} weigh more"
    return "it keeps a scale shared within each repeat"


def _cells(row: pd.Series | None, words: tuple[str, str], single: bool | str = False) -> str:
    """The cell-level screen in words, with its chance of p <= alpha without an effect
    (``words``: the observations' singular and plural words; ``single``: one repeat, or
    ``WHOLE_TABLE_CHANCE`` for a whole table, read as exploratory)."""
    if row is None:
        return ""
    if bool(row.get("too_few_values", False)):
        return f"{words[0]}-level screen (exploratory) not run: too few values"
    label, _, q, low, high, _p_value = _cell_version(row)
    if pd.isna(q):
        if label:  # the version read is numerically unresolved (_cell_version)
            return (
                f"{words[0]}-level screen (exploratory) unresolved ({label}: beyond the "
                "precision of the values)"
            )
        return ""
    chance = chance_words(low, high)
    one = single is True
    what = f", {ONE_REPEAT_SCREEN}," if one else " (exploratory)"
    text = f"{words[0]}-level screen{what} q {p_value(q)} ({label}" + (
        f"; {_chance_sentence(chance, single)})" if chance else ")"
    )
    # A withheld test as provided has no q (contrast_cells): its p says whether to explain.
    raw = row["p_cells"] if row["other_control_repeats"] > 0 else row["q_cells"]
    if label != "raw" and q > ALPHA and pd.notna(raw) and raw <= ALPHA:
        text += f"; the raw pooled test is not read here: {_why_raw(row, label, words[1])}"
    return text


def _one_repeat_screen(contrast: Any, screen: str, unit: str) -> str:
    """What the heading says of the screen with one repeat: what its p and q are, or
    ``screen`` as it is where it was run for no condition."""
    if none_run(contrast.cells):
        return screen
    return f"{unit}-level screen's p and q are {ONE_REPEAT_SCREEN}:"


def reading_head(contrast: Any, control: str, screen: str, held: int, word: str) -> str:
    """The heading of the readings: what is read against ``control`` and which test decides,
    over the whole table, with fewer than ``MIN_REPEATS`` repeats, or across the repeats;
    ``screen`` is the sentence on the exploratory screen that ends it. Where the screen was
    run for no condition (too few values) no Cohen's d is named."""
    size = "the change" if none_run(contrast.cells) else "Cohen's d"
    if contrast.settings.get("repeat_col") is None:
        code = unpaired_code(contrast.settings)
        why = "the table holds no biological repeats to pair" if code is None else not_paired(code)
        if declared_unpaired(code):  # its own test is said before (``unpaired_text``)
            return (
                f"Reading, condition by condition, against {control}, over the whole table: the "
                f"direction and {size}, a description; the design is declared unpaired, so "
                f"Welch's t-test on the biological-repeat means {UNPAIRED_ROLE}. The "
                f"{screen}"
            )
        head = (
            f"Reading, condition by condition, against {control}, over the whole table: the "
            f"direction and {size}; {why}, so the paired t-test on the repeat means, which "
            f"{REPRODUCIBILITY_ROLE}, is not run (it needs {MIN_REPEATS} paired repeats). The "
            f"{screen}"
        )
    elif held == 1:
        # One repeat (owner decision 91): a description of the cells imaged; reproducibility,
        # what needs biological repeats, not assessed; the screen's p for the distribution.
        unit, units = observation_words(contrast.settings)
        head = (
            f"Reading, condition by condition, against {control}, in one {word}: the direction "
            f"and {size} of the {units} imaged in it, a description of these {units}. "
            "Whether a difference is reproducible across independent experiments needs "
            f"biological repeats, at least {MIN_REPEATS} (the paired t-test on the repeat "
            f"means); with one it is not assessed. "
            f"The {_one_repeat_screen(contrast, screen, unit)}"
        )
    elif held < MIN_REPEATS:
        # One or two repeats: no verdict, no trend; only what applies (audit 10, A22, C24).
        where = f"one {word}" if held == 1 else f"{held} {word}s"
        head = (
            f"Reading, condition by condition, against {control}, in {where}: the direction "
            f"and {size} of {'that repeat' if held == 1 else 'each'}; whether a difference "
            f"holds across repeats needs {MIN_REPEATS} of them (the paired t-test on the "
            f"repeat means). The {screen}"
        )
    else:
        # The scale declared said (plan v2); the trend, the 3-repeat clause where they apply.
        values = _VALUES.get(contrast.settings.get("scale"), _VALUES[None])
        few = " (with 3 repeats only large, consistent effects reach it)" if held == 3 else ""
        trend = (
            "Same direction, not significant: on one side of the control in every repeat without "
            "reaching q ≤ 0.05, a consistent trend and not evidence of no effect, said from "
            f"{TREND_REPEATS} repeats"
            if held >= TREND_REPEATS
            else "All repeats going the same way is not evidence by itself: with 3 repeats this "
            f"happens by chance 1 time in 4. A trend is called from {TREND_REPEATS} repeats"
        )
        head = (
            f"Reading, condition by condition, against {control}. Reproducible across repeats: "
            f"the paired t-test on the biological repeat means (as SuperPlots; {values}) gives "
            f"q ≤ 0.05 after Benjamini-Hochberg {family_words(contrast.settings, own=True)}: "
            f"this is the result to report{few}. {trend}. Beside it, the {screen}"
        )
    return head
