"""Typing errors of a name (private; ``metadata.canonical_spelling``): ``biological_repat`` for
``biological_repeat``, ``conditon`` for ``condition``; and the settings line that says what a
near-miss column of a feature table is (``metadata.near_miss_advice``)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from functools import lru_cache, wraps

from ._brick_settings import _toml_key as toml_key


@lru_cache(maxsize=65536)
def edits(first: str, second: str) -> int:
    """The edits between two names: insertions, deletions, substitutions and swaps of two
    neighbouring letters (the optimal string alignment distance).

    Cached (strings only, at most 65,536 pairs, so an embedding's thousands of names fit): a
    report checks the same column names some forty times and a parameter search on every trial
    (#601), and the result depends on the two names alone."""
    rows = [list(range(len(second) + 1))]
    for i, a in enumerate(first, 1):
        row = [i]
        for j, b in enumerate(second, 1):
            row.append(min(rows[-1][j] + 1, row[j - 1] + 1, rows[-1][j - 1] + (a != b)))
            if i > 1 and j > 1 and a == second[j - 2] and first[i - 2] == b:
                row[j] = min(row[j], rows[-2][j - 2] + 1)
        rows.append(row)
    return rows[-1][-1]


def typing_error_of(name: str, targets: Mapping[str, str]) -> str | None:
    """The target ``name`` is a typing error of, from ``{written form: name meant}``: one edit
    for a name of up to 11 letters, two for a longer one when the lengths differ by at most
    one, so a longer column (``technicalrepeatid``) is not taken for the shorter name."""
    for target, meant in targets.items():
        allowed = 2 if len(target) >= 12 and abs(len(name) - len(target)) <= 1 else 1
        # Names whose lengths differ by more than that are further apart: not compared.
        if abs(len(name) - len(target)) <= allowed and 0 < edits(name, target) <= allowed:
            return meant
    return None


def remembered_by_name(answer: Callable[[str], str | None]) -> Callable[[object], str | None]:
    """``answer``, a function of a column name alone, kept by the name's text (at most 65,536
    names, as ``edits``); ``None`` for a label that is not text. A report checks the same names
    some hundred times, thousands of them with an embedding. Nothing is kept about a table, so
    a column renamed in place is judged by its new name."""
    remembered = lru_cache(maxsize=65536)(answer)

    @wraps(answer)
    def of(column: object) -> str | None:
        return remembered(column) if isinstance(column, str) else None

    return of


__all__ = ["edits", "remembered_by_name", "typing_error_of"]


def table_settings_line(column: str, meant: str, *, coordinate: bool) -> str:
    """The settings line of a feature table given to the entry (Spec ADR 0007 T4, T6) that says
    what the near-miss ``column`` of ``meant`` is: a plane, channel or time ``coordinate``
    analysed apart or selected, else a key mapped with ``[entry.columns]``."""
    if coordinate:
        return (
            "For a feature table given to morphocoverage, say what it is in the settings: "
            f"entry.group_cols = [{json.dumps(column)}] (each value apart) or entry.select = "
            f'{{{toml_key(column)} = "<value>"}} (the rows of one value).'
        )
    return (
        "For a feature table given to morphocoverage, map it in the settings: "
        f"[entry.columns] {meant} = {json.dumps(column)}."
    )
