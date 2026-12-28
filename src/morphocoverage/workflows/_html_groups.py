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
from ._populations import enriched, labelled_populations
from .answers.words import Words

FIRST_GROUPS = 10
# The fields named to open for a group, and the conditions whose share is named.
FIELDS_SHOWN, CONDITIONS_SHOWN = 3, 6


def groups_table(result: Any, objects: pd.DataFrame, fovs: pd.DataFrame, words: Words) -> str:
    """The table (markup); empty when no group was found."""
    found = (result.results or {}).get("populations")
    if found is None or not found.populations.names:
        return ""
    table = found.populations.table
    features = result.setup.columns[:1] or found.populations.settings.get("features", [])[:1]
    data = validate_input_tables(objects, fovs=fovs, feature_cols=features, **result.setup.common)
    held = data.objects
    key = [c for c in data.fov_key if c in held]
    control = found.control
    heads = ["group", words("{many}"), "defined by", "fields", "repeats", "in the largest repeat"]
    if control is not None:
        named = "its control" if isinstance(control, tuple) else control
        heads.append(f"most different share (vs {named})")
    elif CONDITION_COLUMN in held and held[CONDITION_COLUMN].nunique() > 1:
        heads.append("share in each condition")
    if words.fields and key:
        heads.append("fields to open")
    own = labelled_populations(found.label)
    body = []
    for row in table.to_dict("records"):
        name = row["population"]
        inside = found.populations.membership(name).reindex(held.index)
        cells = [
            f"{name} (the declared label)" if name in own else name,
            f"{row['observations']:,} ({percent_fine(row['share'])})",
            defined_by(row["defining"][:2]) if described(row) else found_words(row, rule=False),
            f"{row['fields']}",
            f"{row['repeats']}",
            "–" if pd.isna(row["largest_repeat"]) else percent(row["largest_repeat"]),
        ]
        if row["kind"] == "main":
            cells[0], cells[2] = f"{name} (the rest)", "–"
        if control is not None:
            cells.append("–" if row["kind"] == "main" or name in own else enriched(found, name))
        elif "share in each condition" in heads:
            shares = inside.groupby(held[CONDITION_COLUMN], sort=False, observed=True).mean()
            said = [f"{c} {percent_fine(s)}" for c, s in shares.dropna().items()]
            cells.append(listing(said, CONDITIONS_SHOWN))
        if "fields to open" in heads:
            cells.append(_fields(held.loc[inside.eq(1).to_numpy(), key], key))
        body.append(f"<tr>{''.join(f'<td>{html.escape(cell)}</td>' for cell in cells)}</tr>")
    head = "".join(f"<th>{html.escape(h)}</th>" for h in heads)
    inside_ = f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
    return folded_rows(inside_, len(body), "groups", first=FIRST_GROUPS)


def _fields(mine: pd.DataFrame, key: list[str]) -> str:
    """The fields that hold most of a group's observations, with their number."""
    held = Counter(row_keys(mine, key))  # by the typed key: field 1 is not field "1"
    return "; ".join(
        f"{' · '.join(text for text, _ in field)} ({n})"
        for field, n in held.most_common(FIELDS_SHOWN)
    )
