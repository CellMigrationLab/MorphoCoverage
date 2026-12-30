"""The cell-level screen in a condition's reading (``reading_text``): the version of the test
trusted most (balanced and normalised, balanced, normalised, raw), its p,
and how often it gives p <= 0.05 without an effect, in words; and the heading
of the readings (``reading_head``): which test decides, over the whole table, with too few
repeats, or across the repeats.
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd

from .._style import low_to_high
from .._too_few import none_run
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import listing, p_value, percent, unpaired_code
from ..schema import observation_words
from ._text_bank import section
from .contrast_cells import ALPHA
from .contrast_repeats import MIN_REPEATS, TREND_REPEATS

TEXT = section("tests").reading_cells

_VALUES = {
    None: TEXT["normalised"],
    "ratio": TEXT["normalised, declared"],
    "difference": TEXT["difference, declared"],
}


def too_few_words(words: tuple[str, str], conditions: str = "") -> str:
    """That the cell-level screen was not run, for which ``conditions``, and the limits
    (``contrast_cells.too_few_values``); ``words``: the observations' singular and plural."""
    return TEXT["not run"].format(unit=words[0], conditions=conditions, units=words[1])


def decided_by(repeats: int, code: str | None = None) -> str:
    """What answers without the screen, with ``repeats`` biological repeats: the test on the
    repeat means, or with too few a description, and what would allow a test. ``code``: why
    the repeats were not paired."""
    if declared_unpaired(code):
        return TEXT["unpaired decides"]
    if code is None and repeats >= MIN_REPEATS:
        return TEXT["paired decides"]
    more = (
        f"With {MIN_REPEATS} biological repeats" if code is None else TEXT["enough repeats, paired"]
    )
    return TEXT["described"].format(more=more)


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


def _cell_version(row: pd.Series) -> tuple[str, float, float, float, float]:
    """``(label, d, p, chance low, chance high)`` of the most trustworthy cell-level test
    computed (balanced and normalised, balanced, normalised, raw)."""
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
    withheld = row["withheld"]
    unresolved = unresolved_columns(row.get("unresolved"))
    for label, d, p, limits in versions[:2] if withheld else versions:
        if p in unresolved:
            # The version read is numerically unresolved: no p, and no other version instead.
            return label, float(row[d]), np.nan, np.nan, np.nan
        if pd.notna(row.get(p)):
            return label, float(row[d]), float(row[p]), *map(float, limits)
    return "", np.nan, np.nan, np.nan, np.nan


def trusted_d(contrast: Any) -> dict[Any, float]:
    """Each condition's Cohen's d in the version read (``_cell_version``)."""
    cells = getattr(contrast, "cells", None)
    if cells is None or not len(cells):
        return {}
    return {row["condition"]: _cell_version(row)[1] for _, row in cells.iterrows()}


# What the chance of p <= 0.05 without an effect leaves out (owner, 25 December 2026).
FIELDS_NOT_COUNTED = TEXT["fields not counted"]


def chance_words(low: float, high: float) -> str:
    """How often the cell-level test gives p <= 0.05 without an effect, in words: "at least",
    since ``FIELDS_NOT_COUNTED``."""
    if pd.isna(low):
        return ""
    if np.isclose(low, high):
        return f"at least {percent(low)}"
    return low_to_high(percent(low), percent(high))


# One biological repeat (owner decision 91): the cell-level comparison describes the cells
# imaged; its p check the data's distribution; reproducibility needs biological repeats.
ONE_REPEAT_SCREEN = TEXT["one repeat"]


# The screen over a whole table (repeats not paired, ``repeat_col=None``), as main read it:
# the one-repeat caution, its repeat named as the whole table by ``reading_text._whole``.
WHOLE_TABLE_CHANCE = "whole"


def _chance_sentence(chance: str, single: bool | str = False) -> str:
    """How often the cell-level test gives p <= alpha with no real effect; with one repeat
    the variation between repeats is not seen, so the range is for typical variation, and it
    says what the p is for (decision 91). ``single=WHOLE_TABLE_CHANCE``: a whole table, which
    cannot show the variation between repeats either (the caution ``_whole`` rewrites)."""
    if single == WHOLE_TABLE_CHANCE:
        return TEXT["chance, whole table"].format(chance=chance)
    if single:
        return TEXT["chance, one repeat"].format(chance=chance)
    least = chance if chance.startswith("at least") else f"at least {chance}"
    return TEXT["chance"].format(least=least, fields_not_counted=FIELDS_NOT_COUNTED)


def _why_raw(row: pd.Series, label: str, units: str) -> str:
    """What the raw pooled test does that the version read does not (``units``: the
    observations' plural word)."""
    if row["withheld"]:
        return TEXT["pools"]
    if label.startswith("balanced"):
        return TEXT["weighs"].format(units=units)
    return TEXT["keeps a scale"]


def _cells(row: pd.Series | None, words: tuple[str, str], single: bool | str = False) -> str:
    """The cell-level screen in words, with its chance of p <= alpha without an effect
    (``words``: the observations' singular and plural words; ``single``: one repeat, or
    ``WHOLE_TABLE_CHANCE`` for a whole table, read as exploratory)."""
    if row is None:
        return ""
    if bool(row.get("too_few_values", False)):
        return TEXT["too few values"].format(unit=words[0])
    label, _, p, low, high = _cell_version(row)
    if pd.isna(p):
        if label:  # the version read is numerically unresolved (_cell_version)
            return TEXT["unresolved"].format(unit=words[0], version=label)
        return ""
    chance = chance_words(low, high)
    one = single is True
    what = f", {ONE_REPEAT_SCREEN}," if one else " (exploratory)"
    text = f"{words[0]}-level screen{what} p {p_value(p)} ({label}" + (
        f"; {_chance_sentence(chance, single)})" if chance else ")"
    )
    # A withheld test as provided is never reported: its p says whether to explain.
    raw = row["p_cells"]
    if label != "raw" and p > ALPHA and pd.notna(raw) and raw <= ALPHA:
        text += TEXT["raw not read"].format(why=_why_raw(row, label, words[1]))
    return text


def _one_repeat_screen(contrast: Any, screen: str, unit: str) -> str:
    """What the heading says of the screen with one repeat: what its p are, or
    ``screen`` as it is where it was run for no condition."""
    if none_run(contrast.cells):
        return screen
    return f"{unit}-level screen's p is {ONE_REPEAT_SCREEN}:"


def reading_head(contrast: Any, control: str, screen: str, held: int, word: str) -> str:
    """The heading of the readings: what is read against ``control`` and which test decides,
    over the whole table, with fewer than ``MIN_REPEATS`` repeats, or across the repeats;
    ``screen`` is the sentence on the exploratory screen that ends it. Where the screen was
    run for no condition (too few values) no Cohen's d is named."""
    size = "the change" if none_run(contrast.cells) else "Cohen's d"
    if contrast.settings.get("repeat_col") is None:
        code = unpaired_code(contrast.settings)
        why = TEXT["no repeats"] if code is None else not_paired(code)
        if declared_unpaired(code):  # its own test is said before (``unpaired_text``)
            return TEXT["head, declared unpaired"].format(control=control, size=size, screen=screen)
        head = TEXT["head, whole table"].format(control=control, size=size, why=why, screen=screen)
    elif held == 1:
        # One repeat (owner decision 91): a description of the cells imaged; reproducibility,
        # what needs biological repeats, not assessed; the screen's p for the distribution.
        unit, units = observation_words(contrast.settings)
        head = TEXT["head, one repeat"].format(
            control=control,
            word=word,
            size=size,
            units=units,
            one_screen=_one_repeat_screen(contrast, screen, unit),
        )
    elif held < MIN_REPEATS:
        # One or two repeats: no verdict, no trend; only what applies (audit 10, A22, C24).
        where = f"one {word}" if held == 1 else f"{held} {word}s"
        head = TEXT["head, few repeats"].format(
            control=control,
            where=where,
            size=size,
            each="that repeat" if held == 1 else "each",
            screen=screen,
        )
    else:
        # The scale declared said (plan v2); the trend, the 3-repeat clause where they apply.
        values = _VALUES.get(contrast.settings.get("scale"), _VALUES[None])
        few = TEXT["three repeats"] if held == 3 else ""
        trend = TEXT["trend"] if held >= TREND_REPEATS else TEXT["no trend"]
        head = TEXT["head"].format(
            control=control, values=values, few=few, trend=trend, screen=screen
        )
    return head
