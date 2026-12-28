"""The table of what was imaged, in the Details of "What did I image?" (private; ``html_report``):
a row for each condition, a column for each biological repeat, and in each square the fields, the
wells and the observations (owner, 28 December 2026)."""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from .._wording import count
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN


def imaged_table(objects: pd.DataFrame, fovs: pd.DataFrame, units: Mapping[str, Any]) -> str:
    """The table, with totals; empty when a table names no condition or repeat. ``units``: the
    page's words for the observations; without fields of view only the observations."""
    words, in_fields = (units["one"], units["words"]), units["in_fields"]
    keys = [CONDITION_COLUMN, REPEAT_COLUMN]
    if any(key not in table for table in (objects, fovs) for key in keys):
        return ""
    conditions, repeats = (list(dict.fromkeys(fovs[key].dropna())) for key in keys)

    def square(inside: dict[str, Any], tag: str = "td") -> str:
        fields, held = (_of(table, inside) for table in (fovs, objects))
        if fields.empty and held.empty:
            return f"<{tag}>not imaged</{tag}>"
        many = words[0] if len(held) == 1 else words[1]
        lines = [f"<strong>{len(held):,} {many}</strong>"]
        if in_fields:
            lines.insert(0, count(len(fields), "FOV", "FOV"))
            if TECHNICAL_REPEAT_COLUMN in fields:
                wells = fields.drop_duplicates([*keys, TECHNICAL_REPEAT_COLUMN])
                lines.insert(1, count(len(wells), "well"))
        return f"<{tag}>{'<br>'.join(lines)}</{tag}>"

    def row(name: str, inside: dict[str, Any]) -> str:
        squares = "".join(square({**inside, REPEAT_COLUMN: repeat}) for repeat in repeats)
        return f"<tr><th>{html.escape(name)}</th>{squares}{square(inside)}</tr>"

    body = [row(str(c), {CONDITION_COLUMN: c}) for c in conditions]
    if len(conditions) > 1:
        body.append(row("All conditions", {}))
    return (
        "<h3>What was imaged, for each condition and repeat</h3>"
        '<div class="table-wrap"><table class="imaged"><thead><tr><th>condition</th>'
        f"{_heads([*map(str, repeats), 'All repeats'])}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _of(table: pd.DataFrame, inside: dict[str, Any]) -> pd.DataFrame:
    for key, value in inside.items():
        table = table[table[key].eq(value)]
    return table


def _heads(names: Sequence[str]) -> str:
    return "".join(f"<th>{html.escape(name)}</th>" for name in names)


__all__ = ["imaged_table"]
