"""The words of the cell-level test (Plot&Stats), part of “Do the features differ between
conditions?” (``contrast_cells``).

One sentence on the balance check (whether one repeat weighs more than the
others, and whether the control comes from repeats a condition was not
imaged in), then a table with a row per condition: Cohen's d on the
observations and its randomization p, on raw and on normalised values, and
the chance the test gives p <= 0.05 without an effect at the variation
between repeats seen here. When the data are unbalanced, a second table gives
the same balanced over the repeats; with a repeat too small to balance to, every
observation is used and a warning names the repeat. The short form has one table, with the d
and p of the page. The notes state the assumptions and limitations of the test, of the
normalisation and of the balancing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._caveats import assumption
from .._control import versus
from .._identity import identity_key
from .._statistics_roles import compares_the
from .._style import span, table, wrap
from .._too_few import not_run
from .._unequal_words import unequal_words
from .._wording import (
    NOT_CORRECTED,
    column_word,
    count,
    folder_unit,
    listing,
    p_value,
    unpaired_code,
)
from ..schema import observation_words
from ._experiments import control_only
from ._few_observations import few_in_test, few_of
from ._reading_cells import (
    FIELDS_NOT_COUNTED,
    ONE_REPEAT_SCREEN,
    _cell_version,
    decided_by,
    too_few_words,
    unresolved_columns,
)
from ._text_bank import section
from .contrast_cells import IMBALANCE
from .contrast_repeats import MIN_REPEATS
from .reading_text import chance_words, one_repeat

TEXT = section("tests").cells


def _cells(contrast: Any) -> pd.DataFrame:
    """The conditions the cell-level test was run for: not those with too few values."""
    cells = getattr(contrast, "cells", pd.DataFrame())
    few = not_run(cells)
    return cells[~cells["condition"].isin(few)] if few else cells


def not_run_lines(contrast: Any) -> list[str]:
    """The conditions the test was not run for, the limits, and what decides or what would,
    by the biological repeats they hold (``contrast_cells.too_few_values``); empty without."""
    cells = getattr(contrast, "cells", pd.DataFrame())
    left = cells[cells["condition"].isin(not_run(cells))] if len(cells) else cells
    words, code = observation_words(contrast.settings), unpaired_code(contrast.settings)
    lines = []
    for enough in (True, False):
        rows = left[(left["repeats"] >= MIN_REPEATS) == enough] if len(left) else left
        if len(rows):
            named = "" if len(rows) == len(cells) else f" for {_which(rows, cells)}"
            decided = decided_by(int(rows["repeats"].max()), code)
            lines.append(f"{too_few_words(words, named)}. {decided}")
    few = few_not_run(contrast)
    return [*lines, few] if few else lines


def few_not_run(contrast: Any) -> str:
    """The very small repeats of the conditions the test was not run for (``few_in_test``):
    said there too, where the test across repeats decides alone; empty without."""
    left = not_run(getattr(contrast, "cells", None))
    return few_in_test(contrast, {identity_key(condition) for condition in left}) if left else ""


def still_run(contrast: Any) -> str:
    """Why the randomization over whole repeat folders is run for conditions with too few values
    for the cell-level test (owner, 23 December 2026: one animal a row, the unpaired design not
    declared); empty when it was not."""
    few, table = not_run(getattr(contrast, "cells", None)), contrast.table
    if not few or contrast.settings.get("repeat_col") is not None:
        return ""
    tested = table[table["condition"].isin(few) & table["p_value"].notna()]
    if not tested["permutation_unit"].map(folder_unit).any():
        return ""
    return TEXT["still run"].format(words=observation_words(contrast.settings)[1])


def _places(contrast: Any) -> dict[str, str]:
    """The words of the places: one observation (``unit``: ``nucleus``; ``cell`` when none was
    declared), several (``words``) and one biological repeat (``word``)."""
    unit, words = observation_words(contrast.settings)
    word = column_word(contrast.settings["repeat_col"])
    return {"unit": unit, "Unit": unit.capitalize(), "words": words, "word": word}


def _test(d: float, p: float, unresolved: bool = False) -> str:
    """``d, p``: the effect and its p; ``unresolved`` says why a
    defined d has no p (``_null_counts.UNRESOLVED``)."""
    if pd.isna(d):
        return "–"
    if unresolved:
        return f"{d:+.2f}, p unresolved (beyond the precision of the values)"
    return f"{d:+.2f}" if pd.isna(p) else f"{d:+.2f}, {p_value(p)}"


def _chance(row: dict[str, Any], prefix: str = "chance") -> str:
    return chance_words(row[f"{prefix}_low"], row[f"{prefix}_high"]) or "–"


def _which(rows: pd.DataFrame, cells: pd.DataFrame) -> str:
    """The conditions a reason holds for: ``every condition`` or their names."""
    # Each reason names the conditions it holds for (audit, 2026-10-02).
    return (
        "every condition"
        if len(rows) == len(cells)
        else listing([str(c) for c in rows["condition"]], 3)
    )


def _pooled_from(others: pd.DataFrame, cells: pd.DataFrame, named: dict[str, str]) -> str:
    """The repeats a pooled control comes from that its condition was not imaged in."""
    which = _which(others, cells)
    # Each condition's own number, in the order named (their range beyond three).
    held_out = [int(n) for n in others["other_control_repeats"]]
    if len(set(held_out)) == 1:
        return TEXT["pooled"].format(which=which, repeats=count(held_out[0], named["word"]))
    each = len(held_out) <= 3 and len(others) != len(cells)
    numbers = listing(held_out) if each else span(held_out)
    return TEXT["pooled from several"].format(which=which, numbers=numbers, **named)


def _shifted(others: pd.DataFrame, cells: pd.DataFrame, named: dict[str, str]) -> str:
    """The sentence on control means that differ between repeats; empty when they do not."""
    shift = others["control_shift"].max() if len(others) and "control_shift" in others else np.nan
    # A pooled control mixes these levels: the raw test as provided then compares a condition
    # with other repeats' level.
    if not shift > IMBALANCE:
        return ""
    columns = "normalised or balanced" if cells["p_balanced"].notna().any() else "normalised"
    return TEXT["shifted"].format(shift=f"{shift:.1f}", columns=columns, **named)


def _also(cells: pd.DataFrame) -> str:
    """Which tests are given: balanced too, or as provided only, and why."""
    # "Also given balanced" only when some condition got that test (audit 10, C6).
    if cells["p_balanced"].notna().any():
        return TEXT["also balanced"]
    none = (cells["sparse_repeats"].map(len) >= cells["repeats"]).all()
    return TEXT["none balanced" if none else "few left"]


def _balance(contrast: Any, cells: pd.DataFrame) -> str:
    """The balance check in a sentence."""
    named = _places(contrast)
    unbalanced = cells[cells["unbalanced"]]
    uneven = unbalanced[unbalanced["spread"] > IMBALANCE]
    others = unbalanced[unbalanced["withheld"]]
    reasons = []
    if len(uneven):
        most = f"{uneven['spread'].max():.1f}"
        reasons.append(TEXT["uneven"].format(which=_which(uneven, cells), most=most, **named))
    if len(others):
        reasons.append(_pooled_from(others, cells, named))
    said = [TEXT["balanced"].format(**named)]
    if len(unbalanced):
        also = _also(cells).format(**named)
        said = [TEXT["unbalanced"].format(reasons="; and ".join(reasons), also=also, **named)]
    said += [_shifted(others, cells, named), _control_only(contrast, cells)]
    return " ".join(filter(None, said))


def _control_only(contrast: Any, cells: pd.DataFrame) -> str:
    """The repeats holding only the control, which no comparison pools; empty without."""
    repeats = [str(r) for r in contrast.settings.get("control_only_repeats", [])]
    if not repeats:
        return ""
    word = column_word(contrast.settings["repeat_col"])
    control = listing(sorted(set(map(str, cells["control_condition"]))), 2)
    return control_only(repeats, control, word)


def _sparse(contrast: Any, cells: pd.DataFrame, said: str | None) -> list[str]:
    """The warning of the repeats with very few observations among the conditions of ``cells``
    (``said``: the page's own, of every feature), and what their averages count in across
    repeats; empty without."""
    conditions = {identity_key(c) for c in cells["condition"]}
    if said is None:
        few = few_of(contrast, conditions)
        said = unequal_words([few], observation_words(contrast.settings)[1])
    return [f"⚠️ {said} {few_in_test(contrast, conditions)}".strip()] if said else []


def balance_lines(contrast: Any, warning: str | None = None) -> list[str]:
    """The balance check in a sentence and the ``warning`` of the very small repeats (the
    readout's when not given), unwrapped (the text report's and the page's cell-level screen).
    The warning alone for one repeat compared with its own control, which has no balance to
    check, or without the cell-level test."""
    cells = _cells(contrast)
    if cells.empty or contrast.settings.get("repeat_col") is None:
        return [f"⚠️ {warning}"] if warning else []
    balance = (
        [_balance(contrast, cells)]
        if cells["repeats"].max() > 1 or cells["unbalanced"].any()
        else []
    )
    return balance + _sparse(contrast, cells, warning)


def _as_provided(cells: pd.DataFrame) -> list[list[str]]:
    """The rows of the test as provided, for the conditions compared with their own repeats'
    control only."""
    return [
        [
            versus(row["condition"], row["control_condition"]),
            _test(
                row["d_cells"],
                row["p_cells"],
                "p_cells" in unresolved_columns(row.get("unresolved")),
            ),
            _test(
                row["d_cells_normalised"],
                row["p_cells_normalised"],
                "p_cells_normalised" in unresolved_columns(row.get("unresolved")),
            ),
            _chance(row),
        ]
        for row in cells.to_dict("records")
        if not row["withheld"]
    ]


def _pooled_note(contrast: Any, cells: pd.DataFrame, pooled: list[str], indent: int) -> str:
    """Why the conditions whose control pools other repeats get no test as provided, and which
    of them get no test at all."""
    # Neither test for a condition: said, with why (audit 10, C6).
    none = set(cells.loc[cells["p_balanced"].isna(), "condition"].astype(str))
    neither = [c for c in pooled if c in none]
    text = TEXT["not given" if neither else "not provided"].format(
        conditions=listing(pooled, 3),
        its="its" if len(pooled) == 1 else "their",
        neither=listing(neither, 3),
        has="has" if len(neither) == 1 else "have",
        **_places(contrast),
    )
    return wrap(text, indent, hang=indent + 2)


def _balanced_table(cells: pd.DataFrame, words: str, indent: int) -> list[str]:
    """The test balanced over the repeats: its title and table, with the observations per repeat
    of each draw."""
    rows = []
    for row in cells[cells["p_balanced"].notna()].to_dict("records"):
        values = [
            versus(row["condition"], row["control_condition"]),
            _test(row["d_balanced"], row["p_balanced"]),
            _test(
                row["d_balanced_normalised"],
                row["p_balanced_normalised"],
            ),
        ]
        values.append(f"{int(row['balanced_cells'])} / {int(row['balanced_control_cells'])}")
        values.append(_chance(row, "chance_balanced"))
        rows.append(values)
    names = ["condition", "raw: d, p", "normalised: d, p"]
    names += [f"{words} per repeat, condition / control", TEXT["chance"]]
    return [
        wrap("Balanced over the repeats:", indent, hang=indent + 2),
        table(rows, names, indent=indent),
    ]


def _family_note(settings: dict[str, Any], indent: int) -> list[str]:
    """That p is not corrected, with several features (empty with one)."""
    features = settings.get("family_features")
    return [wrap(NOT_CORRECTED, indent, hang=indent + 2)] if features and features > 1 else []


# The chance column with one biological repeat: what the p is for (owner decision 91).
ONE_REPEAT_CHANCE = TEXT["chance, one repeat"]


def _version_read(cells: pd.DataFrame, chance: str, indent: int) -> str:
    """The table of the short form: the d and p of the page (``_cell_version``) and which
    version of the test they are; ``chance``: the name of its last column."""
    rows = []
    for row in cells.to_dict("records"):
        label, d, p, low, high = _cell_version(pd.Series(row))
        tested = _test(d, p, bool(label) and pd.isna(p))
        given = chance_words(low, high) or "–"
        rows.append([versus(row["condition"], row["control_condition"]), tested, label, given])
    return table(rows, ["condition", "d, p", "values", chance], indent=indent)


def cells_parts(contrast: Any, indent: int = 2, full: bool = False) -> tuple[list[str], list[str]]:
    """The balance check, the table of the cell-level test and its note (empty without it);
    the conditions it was not run for, last."""
    cells = _cells(contrast)
    left = [wrap(line, indent, hang=indent + 2) for line in not_run_lines(contrast)]
    left += [wrap(still, indent, hang=indent + 2)] if (still := still_run(contrast)) else []
    if cells.empty or contrast.settings.get("repeat_col") is None:
        return left, []
    named = _places(contrast)
    balanced = bool(cells["p_balanced"].notna().any())
    single = one_repeat(contrast)  # one biological repeat: decision 91
    chance = ONE_REPEAT_CHANCE if single else TEXT["chance"]
    heading = TEXT["heading, one repeat" if single else "heading"]
    lines = [wrap(heading.format(screen=ONE_REPEAT_SCREEN, **named), indent, hang=indent + 2)]
    under = [TEXT["other versions"], *_sparse(contrast, cells, None)]
    under = balance_lines(contrast) if full else under
    said = [wrap(line, indent + 2, hang=indent + 4) for line in under]
    family = _family_note(contrast.settings, indent + 2)
    if not full:
        lines += [_version_read(cells, chance, indent + 2), *said, *family, *left]
        return lines, _short_notes(contrast, balanced)
    lines += said
    # A test that pools the control of repeats the condition was not imaged in gets no
    # number (the page leaves it out too): its d reads the batch between repeats.
    pooled = [str(r["condition"]) for r in cells.to_dict("records") if r["withheld"]]
    as_provided = _as_provided(cells)
    if balanced and as_provided:
        lines.append(wrap("As provided:", indent + 2, hang=indent + 4))
    if as_provided:
        columns = ["condition", "raw: d, p", "normalised: d, p", chance]
        lines.append(table(as_provided, columns, indent=indent + 2))
    if pooled:
        lines.append(_pooled_note(contrast, cells, pooled, indent + 2))
    if balanced:
        lines += _balanced_table(cells, named["words"], indent + 2)
    return [*lines, *family, *left], _notes(contrast, cells, balanced)


def _short_notes(contrast: Any, balanced: bool) -> list[str]:
    """The same assumptions in a sentence each, for the short report (the full report and
    docs/advanced/report/conditions.md give the formula and the simulations)."""
    named = _places(contrast)
    text = TEXT["short, balanced" if balanced else "short"]
    return [assumption(text.format(compares=compares_the(named["words"]), **named))]


def _notes(contrast: Any, cells: pd.DataFrame, balanced: bool) -> list[str]:
    """The assumptions and limitations of the cell-level test, normalisation and balancing."""
    named = _places(contrast)
    named["typical"] = TEXT["typical"] if cells["between_sd"].isna().any() else ""
    named |= {"compares": compares_the(named["words"]), "fields": FIELDS_NOT_COUNTED}
    notes = ["test", "normalised", *(["balancing"] if balanced else [])]
    return [assumption(TEXT[note].format(**named)) for note in notes]


__all__ = [
    "balance_lines",
    "cells_parts",
    "few_not_run",
    "not_run_lines",
    "still_run",
]
