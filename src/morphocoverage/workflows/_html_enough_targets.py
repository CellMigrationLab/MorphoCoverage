"""The declared rare phenotype and fingerprint in the page's "Did I image enough?" (private;
``_html_enough``): a line each for the top of the card and a tab each."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._style import NOT_ASSESSED
from .._wording import count, joined_clauses, listing, plural
from ._enough_targets import (
    assessable_reason,
    fingerprint_lines,
    rare_lines,
)
from ._fingerprint_space import EXPLAINABLE
from ._html_render import text_html
from .answers import enough

TEXT = enough.TEXT.declared


def _targets(result: Any, word: str, field: str) -> tuple[list[str], list[tuple[str, str, str]]]:
    """The declared rare phenotype and fingerprint: a line each for the top, a tab each."""
    setup, results = result.setup, result.results
    clustering = results.get("rare_clustering") if setup.rare is not None else None
    precision = results.get("fingerprint_precision")
    lines, tabs = [], []
    if clustering is not None and len(clustering.table):
        line, tab = _rare_target(clustering, setup, word, field)
        lines.append(line)
        tabs.append(tab)
    if precision is not None:
        criteria = list(dict.fromkeys(precision["criterion"]))
        lines += [
            _criterion_line(precision, criterion, len(criteria), word) for criterion in criteria
        ]
        tabs += _fingerprint_tab(precision, setup, word, field)
    return lines, tabs


def _rare_target(
    clustering: Any, setup: Any, word: str, field: str
) -> tuple[str, tuple[str, str, str]]:
    """The rare phenotype's line for the top (in how many groups it was seen) and its tab."""
    rows = clustering.table
    k = setup.rare.min_fov_occurrences
    seen = rows["fovs_with_state"] >= k
    name = setup.rare_label or setup.rare.phenotype
    where = (
        f"in every {word}"
        if seen.all()
        else f"in {int(seen.sum())} of {count(len(rows), word)}"
        + _seen_by_condition(seen, rows, word)
    )
    line = TEXT["rare"].format(name=name, fields=count(k, field), where=where)
    text = "\n".join(rare_lines(clustering, setup, word, field))
    return line, ("rare phenotype", "✅" if seen.all() else "⚠️", text_html(text))


def _seen_by_condition(seen: pd.Series, rows: pd.DataFrame, word: str) -> str:
    """Where the rare phenotype was seen, condition by condition (``: every well of a, ...``),
    or nothing when no condition saw it."""
    parts = []
    for condition, block in seen.groupby(rows["condition"], sort=False):
        if block.all():
            parts.append(("every", str(condition)))
        elif block.any():
            parts.append((f"{int(block.sum())} of the {count(len(block), word)}", str(condition)))
    full = [c for kind, c in parts if kind == "every"]
    said = [f"every {word} of {listing(full, len(full))}"] if full else []
    said += [f"{kind} of {c}" for kind, c in parts if kind != "every"]
    return f": {joined_clauses(said)}" if said else ""


def _criterion_line(precision: pd.DataFrame, criterion: Any, criteria: int, word: str) -> str:
    """The fingerprint line of one criterion (of ``criteria``): not assessable, not judged,
    or within its tolerance in how many groups."""
    judged = precision[precision["met"].notna()]
    own = judged[judged["criterion"] == criterion]
    rows = precision[precision["criterion"] == criterion]
    table_name = rows["table"].iloc[0] if "table" in rows else None
    # With other feature tables, each table its own verdict (owner, 2026-10-06).
    named = (
        f" of {table_name}"
        if isinstance(table_name, str)
        else ("" if criteria == 1 else f", {criterion},")
    )
    reason = assessable_reason(rows)
    features = table_name if table_name == EXPLAINABLE else f"the features{named}"
    what = TEXT[rows["noun"].iloc[0] if "noun" in rows else "fingerprint"]
    what = what.format(of=named, features=features)
    if reason is not None:  # a wide table and small groups (owner, 2026-10-06)
        return TEXT["not assessable"].format(what=what, reason=reason)
    if not len(own):
        return TEXT["not judged"].format(what=what, well=word)
    met = int(own["met"].sum())
    every = (precision["criterion"] == criterion).sum() == len(own)
    within = (
        f"in every {word}"
        if met == len(own) and every
        else f"in {met} of {count(len(own), word)}" + ("" if every else " judged")
    )
    return TEXT["within"].format(what=what, where=within, well=word, wells=plural(word))


def _fingerprint_tab(
    precision: pd.DataFrame, setup: Any, word: str, field: str
) -> list[tuple[str, str, str]]:
    """The fingerprint's tab, none when there is nothing to show."""
    text = "\n".join(
        fingerprint_lines(precision, word, plural(field), held_back=False, unit=setup.unit_word)
    )
    if not text:
        return []
    judged = precision[precision["met"].notna()]
    # ✅ only when every group was judged and met it (owner, 2026-12-22, #333); no group
    # judged: not assessed.
    every = len(judged) == len(precision) and judged["met"].astype(bool).all()
    mark = "✅" if every else "⚠️"
    mark = mark if len(judged) else NOT_ASSESSED
    return [("fingerprint", mark, text_html(text))]
