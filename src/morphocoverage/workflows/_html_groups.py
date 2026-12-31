"""The table of "Are there distinct groups?" on the page (private; ``html_report``): a row for
each group, the main population first. Its answer is ``answers.groups``'; how the groups were
searched and their rules are the text report's, in Details."""

from __future__ import annotations

import html
from collections import Counter
from typing import Any

import pandas as pd

from .._identity import row_keys
from .._style import SINGLE_LEVEL
from .._wording import count, listing, percent, percent_fine
from ..data_check import validate_input_tables
from ..feature_tables import COMBINED, EXPLAINABLE
from ..metadata import CONDITION_COLUMN
from ..sampling_unit._text_bank import section
from ..sampling_unit.populations import defined_by
from ._html_card import general
from ._html_choice import choice
from ._html_render import breakable
from ._html_tabs import folded_rows
from ._population_spaces import described, found_words
from ._populations import enriched, labelled_populations, none_apart, one_image_groups
from .answers import groups
from .answers.words import Words

FIRST_GROUPS = 10
# The fields named to open for a group, and the conditions whose share is named.
FIELDS_SHOWN, CONDITIONS_SHOWN = 3, 6


def groups_table(
    result: Any, objects: pd.DataFrame, fovs: pd.DataFrame, words: Words, mapped: bool
) -> str:
    """The table (markup); empty when no group was found."""
    found = (result.results or {}).get("populations")
    if found is None or not found.populations.names:
        return ""
    features = result.setup.columns[:1] or found.populations.settings.get("features", [])[:1]
    data = validate_input_tables(objects, fovs=fovs, feature_cols=features, **result.setup.common)
    held = data.objects
    key = [c for c in data.fov_key if c in held] if words.fields else []
    several = CONDITION_COLUMN in held and held[CONDITION_COLUMN].nunique() > 1
    heads = _heads(found, words, several, bool(key))
    body = []
    for row in found.populations.table.to_dict("records"):
        inside = found.populations.membership(row["population"]).reindex(held.index)
        cells = _described(found, row, words("{many}"))
        if found.control is None and several:
            cells.append(_shares(inside, held[CONDITION_COLUMN]))
        if key:
            cells.append(_fields(held.loc[inside.eq(1).to_numpy(), key], key))
        row_markup = f"<tr>{''.join(f'<td>{breakable(cell)}</td>' for cell in cells)}</tr>"
        body.append((row_markup, row.get("found_in") or []))
    head = "".join(f"<th>{html.escape(h)}</th>" for h in heads)
    few = any(f", too few {words('{many}')}<" in row for row, _ in body)
    tables = _by_table(head, body, list(found.populations.settings.get("spaces") or ()))
    return general(_about(found, words, few, mapped)) + tables


def _heads(found: Any, words: Words, several: bool, fields: bool) -> list[str]:
    """The columns of the table, for ``several`` conditions and with the ``fields`` to open."""
    heads = ["group", words("{many}"), "defined by", "fields", "repeats", "in the largest repeat"]
    if found.control is not None:
        named = "its control" if isinstance(found.control, tuple) else found.control
        heads.append(f"most different share (vs {named})")
    elif several:
        heads.append("share in each condition")
    return [*heads, "fields to open"] if fields else heads


def _by_table(head: str, body: list[tuple[str, list[str]]], spaces: list[str]) -> str:
    """The table of the groups (``body``: each row and where it was found), with the switch to those
    of each of the ``spaces`` searched."""

    def table(rows: list[str]) -> str:
        inside = f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody>"
        return folded_rows(inside, len(rows), "rows", first=FIRST_GROUPS)

    panels = [(section("sources").choice["every"], table([row for row, _ in body]))]
    for space in spaces if len(spaces) > 1 else ():
        held = [row for row, found_in in body if space in found_in]
        name = space.capitalize() if space in (COMBINED, EXPLAINABLE) else space
        panels.append((name, table(held) if held else general(groups.TEXT.none_here)))
    return choice(panels)


def _about(found: Any, words: Words, few: bool, mapped: bool = True) -> str:
    """How to read the table, with only the sentences that are true of it (``few``: a result
    rests on too few observations; ``mapped``: the page has the map)."""
    populations, tests = found.populations, found.enrichment
    repeats = populations.table["repeats"].max() > 1
    said = {
        groups.TEXT.table: True,
        _compared(tests): tests is not None and bool(tests["p_paired"].notna().any()),
        groups.TEXT.none_apart: none_apart(found),
        groups.TEXT.several: len(populations.settings.get("spaces") or ()) > 1,
        groups.TEXT.one_repeat: repeats,
        groups.TEXT.highlight: repeats and mapped,
        groups.TEXT.one_image: bool(one_image_groups(found)),
        groups.TEXT.images: words.fields,
        groups.TEXT.middle: tests is not None and bool((tests["repeats"] > 1).any()),
        groups.TEXT.too_few: few,
    }
    return " ".join(text for text, true in said.items() if true)


def _compared(tests: pd.DataFrame | None) -> str:
    """How many groups were compared with the control, and how many p values that gave."""
    tested = [] if tests is None else tests.loc[tests["p_paired"].notna(), "feature"]
    counted = {"groups": count(len(set(tested)), "group")}
    counted["comparisons"] = count(len(tested), "comparison")
    return groups.TEXT.compared.format(**counted)


def _described(found: Any, row: dict[str, Any], many: str) -> list[str]:
    """The cells of one group: its size, what defines it, where it is, and with a control the
    condition whose share differs most."""
    name, main = row["population"], row["kind"] == "main"
    own = name in labelled_populations(found.label)
    defined = defined_by(row["defining"][:2]) if described(row) else found_words(row, rule=False)
    cells = [
        f"{name} (the rest, not a group)"
        if main
        else f"{name} (the declared label)"
        if own
        else name,
        f"{row['observations']:,} ({percent_fine(row['share'])})",
        "–" if main else defined,
        f"{row['fields']}" + (" (all in one image)" if name in one_image_groups(found) else ""),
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
        f"{' · '.join(text for text, _ in field if text != SINGLE_LEVEL)} ({n})"
        for field, n in held.most_common(FIELDS_SHOWN)
    )
