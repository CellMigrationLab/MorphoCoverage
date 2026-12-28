"""The table of "Are there distinct groups?" on the page (private; ``html_report``): a row for
each group, the main population first. Its answer is ``answers.groups``'; how the groups were
searched and their rules are the text report's, in Details."""

from __future__ import annotations

import html
from collections import Counter
from typing import Any

import pandas as pd

from .._identity import row_keys
from .._wording import listing, percent, percent_fine
from ..data_check import validate_input_tables
from ..metadata import CONDITION_COLUMN
from ..sampling_unit.populations import defined_by
from ._html_tabs import folded_rows
from ._population_spaces import described, found_words
from ._populations import FEW_EXPECTED, enriched, labelled_populations
from .answers.words import Words

FIRST_GROUPS = 10
# The fields named to open for a group, and the conditions whose share is named.
FIELDS_SHOWN, CONDITIONS_SHOWN = 3, 6


def groups_table(result: Any, objects: pd.DataFrame, fovs: pd.DataFrame, words: Words) -> str:
    """The table (markup); empty when no group was found."""
    found = (result.results or {}).get("populations")
    if found is None or not found.populations.names:
        return ""
    features = result.setup.columns[:1] or found.populations.settings.get("features", [])[:1]
    data = validate_input_tables(objects, fovs=fovs, feature_cols=features, **result.setup.common)
    held = data.objects
    key = [c for c in data.fov_key if c in held] if words.fields else []
    several = CONDITION_COLUMN in held and held[CONDITION_COLUMN].nunique() > 1
    heads = ["group", words("{many}"), "defined by", "fields", "repeats", "in the largest repeat"]
    if found.control is not None:
        named = "its control" if isinstance(found.control, tuple) else found.control
        heads.append(f"most different share (vs {named})")
    elif several:
        heads.append("share in each condition")
    heads += ["fields to open"] if key else []
    body = []
    for row in found.populations.table.to_dict("records"):
        inside = found.populations.membership(row["population"]).reindex(held.index)
        cells = _described(found, row, words("{many}"))
        if found.control is None and several:
            cells.append(_shares(inside, held[CONDITION_COLUMN]))
        if key:
            cells.append(_fields(held.loc[inside.eq(1).to_numpy(), key], key))
        body.append(f"<tr>{''.join(f'<td>{html.escape(cell)}</td>' for cell in cells)}</tr>")
    head = "".join(f"<th>{html.escape(h)}</th>" for h in heads)
    markup = f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
    table = folded_rows(markup, len(body), "groups", first=FIRST_GROUPS)
    note = f'<p class="note">⚠️ {html.escape(words(FEW_EXPECTED))}</p>'
    if found.control is not None and found.enrichment is not None and len(found.enrichment):
        table += '<p class="note">The shares are those of the repeat in the middle.</p>'
    return table + (note if f", too few {words('{many}')}<" in markup else "")


def _described(found: Any, row: dict[str, Any], many: str) -> list[str]:
    """The cells of one group: its size, what defines it, where it is, and with a control the
    condition whose share differs most."""
    name, main = row["population"], row["kind"] == "main"
    own = name in labelled_populations(found.label)
    defined = defined_by(row["defining"][:2]) if described(row) else found_words(row, rule=False)
    cells = [
        f"{name} (the rest)" if main else f"{name} (the declared label)" if own else name,
        f"{row['observations']:,} ({percent_fine(row['share'])})",
        "–" if main else defined,
        f"{row['fields']}",
        f"{row['repeats']}",
        "–" if pd.isna(row["largest_repeat"]) else percent(row["largest_repeat"]),
    ]
    if found.control is not None:
        cells.append("–" if main or own else enriched(found, name, many))
    return cells


def _shares(inside: pd.Series, conditions: pd.Series) -> str:
    """The share of each condition's observations that are in the group."""
    shares = inside.groupby(conditions, sort=False, observed=True).mean().dropna()
    return listing([f"{c} {percent_fine(s)}" for c, s in shares.items()], CONDITIONS_SHOWN)


def _fields(mine: pd.DataFrame, key: list[str]) -> str:
    """The fields that hold most of a group's observations, with their number."""
    held = Counter(row_keys(mine, key))  # by the typed key: field 1 is not field "1"
    return "; ".join(
        f"{' · '.join(text for text, _ in field)} ({n})"
        for field, n in held.most_common(FIELDS_SHOWN)
    )
