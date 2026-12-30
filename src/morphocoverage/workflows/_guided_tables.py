"""The guided session's other feature tables (private; ``guided``): asked for at load, each
with a path, a name and its tag, checked against the observation table (owner, 2026-10-05).

``ask_tables`` asks "Do you have other feature tables for the same observations?"; each table
is read, asked whether it is explainable (each column read and tested one by one, like area
or intensity) or not (an embedding such as DINO, read only as a whole; owner, 2026-10-06),
and checked with the ones before it (``attach_feature_tables``), and one that cannot be used
is said and asked again. ``read_tables`` reads tables given to ``guide`` (a DataFrame or a
CSV path by name, or either with its tag), and ``entries`` records them in the saved answers:
each name, path, tag and checksum, of the rows sorted by their identity so that the row order
does not count; answers are reused only for the same names, checksums and tags (a saved
table without a tag is non-explainable), and ``changed`` names the table that differs (owner,
2026-10-06).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .._wording import count
from ..feature_tables import (
    EXPLAINABLE_TAG,
    NON_EXPLAINABLE_TAG,
    attach_feature_tables,
    identity_text,
    read_tag,
)
from ..metadata import (
    CANONICAL_ID_COLUMNS,
    MORPHOBRICKS_FOV_CANDIDATES,
    MORPHOBRICKS_GROUP_COLUMNS,
    column_names,
)
from ..provenance import table_checksum
from . import _guided_ask as q
from ._snapshot import snapshot
from ._table_read import read_delimited

QUESTION = (
    "Do you have other feature tables for the same observations, e.g. deep-learning "
    "embeddings such as DINO?"
)
TAG_QUESTION = (
    "Is {name} explainable, each column read and tested one by one, like area or intensity? "
    "No: an embedding such as DINO, read only as a whole."
)
# Each table: its DataFrame, the path it was read from (None for a DataFrame) and its tag.
Tables = dict[str, tuple[pd.DataFrame, str | None, str]]
# The identity columns a CSV is read with as text (#659), the shared contract's string columns
# (docs/common/data_format.md): the groups, the field identifiers and the description's IDs, so
# position_id "001" and "01" stay two fields. Never guessed from the data: label_id, patch_id,
# z/t/c, coordinates and every other column keep the type pandas reads; an empty cell stays
# missing (refused where an identity must have a value), never the text "nan".
TEXT_IDENTITY = (*MORPHOBRICKS_GROUP_COLUMNS, *MORPHOBRICKS_FOV_CANDIDATES, *CANONICAL_ID_COLUMNS)


def text_identity(fields: MutableMapping[str, Any]) -> tuple[str, ...]:
    """``TEXT_IDENTITY`` with the identity the caller declares among the ``Setup`` fields
    given to ``guide``: its ``fov_col`` and ``group_cols``. ``group_cols`` is read once and
    stored back as a tuple, so a one-shot iterable (a generator) is not used up here and then
    seen as empty by ``Setup``, which would pool every group."""
    if "group_cols" in fields:
        fields["group_cols"] = column_names(fields["group_cols"], "group_cols")
    groups = fields.get("group_cols") or ()
    declared = [fields.get("fov_col"), *groups]
    return tuple(dict.fromkeys([*TEXT_IDENTITY, *(c for c in declared if c is not None)]))


def session_identity(session: Any) -> tuple[str, ...]:
    """The FOV column and group columns of a live ``session`` (an ``OnlineSession``), as
    declared and as resolved after its first field: identity read as text in its object
    files, so a declared group's "NA" is a name, as on every route (#680 review round 2)."""
    declared = (
        getattr(session, "_requested_fov_col", None),
        session.fov_col,
        *(getattr(session, "_requested_group_cols", None) or ()),
        *(session.group_cols or ()),
    )
    return tuple(dict.fromkeys(str(c) for c in declared if c))


def read_table(
    source: Any,
    name: str = "feature table",
    text: Sequence[str] = TEXT_IDENTITY,
    *,
    sep: str = ",",
) -> tuple[pd.DataFrame, str | None]:
    """A table given as a DataFrame or a CSV path, and its path; ``name`` says which table
    a missing file was meant to be. A CSV is read by the one reader of every entry route
    (``_table_read.read_delimited``, decision 33): its header and rows checked, its ``text``
    columns as text (#659) where only an empty cell is missing, compressed as its name says
    (``.csv.gz``); a DataFrame is taken as it is. ``sep`` is the delimiter, given, never
    sniffed (``"\t"`` for a TSV)."""
    if isinstance(source, pd.DataFrame):
        return source, None
    path = Path(str(source)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"the {name} {str(path)!r} does not exist")
    with snapshot(path) as (_, handle):
        table = read_delimited(handle, sep=sep, text=text, where=f"the {name} {path}", name=path)
    return table, str(path)


def read_given(
    source: Any, name: str, text: Sequence[str] = TEXT_IDENTITY
) -> tuple[pd.DataFrame | None, str | None]:
    """``read_table`` of a table that may not be given: ``(None, None)`` for ``None``."""
    return (None, None) if source is None else read_table(source, name, text)


def read_tables(given: Mapping[str, Any] | None, text: Sequence[str] = TEXT_IDENTITY) -> Tables:
    """The tables given to ``guide`` by name, read: each a DataFrame or a CSV path,
    non-explainable, or either with its tag, ``(source, "explainable")``; a CSV's ``text``
    columns as text."""
    tables: Tables = {}
    for name, source in (given or {}).items():
        tag: str | None = NON_EXPLAINABLE_TAG
        if isinstance(source, tuple) and len(source) == 2:
            source, tag = source[0], read_tag(source[1])
        if tag is None:
            raise ValueError(f"tag the table {name!r} 'explainable' or 'non-explainable'")
        tables[name] = (*read_table(source, text=text), tag)
    return tables


def versions(exported: Any) -> dict[str, str]:
    """The model of each table of an exported set that is a version of one (``model`` in its
    ``coverage.json``: a run that measured one model with several settings)."""
    tables = exported.record["tables"].items()
    return {name: str(entry["model"]) for name, entry in tables if entry.get("model")}


def tagged(tables: Tables) -> dict[str, tuple[pd.DataFrame, str]]:
    """The tables with their tags, as ``attach_feature_tables`` takes them."""
    return {name: (table, tag) for name, (table, _, tag) in tables.items()}


def ask_tables(
    ask: Callable[[str], str],
    say: Callable[[str], None],
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    text: Sequence[str] = TEXT_IDENTITY,
) -> Tables:
    """The other feature tables, asked for one at a time, each checked with the others; a
    CSV's ``text`` columns read as text."""
    tables: Tables = {}
    if not q.yes_no(ask, say, QUESTION, False):
        return tables
    while True:
        path = q.text(ask, "Path to the table (Enter when there are no more):")
        if not path:
            return tables
        try:
            table, read = read_table(path, text=text)
        except (OSError, ValueError) as error:  # fallback: asked again, with what was wrong
            say(f"It cannot be read: {error}.")
            continue
        name = q.text(
            ask, "Its name, as the report shows it (for example DINOv2):", Path(path).stem
        )
        explainable = q.yes_no(ask, say, TAG_QUESTION.format(name=name), False)
        tag = EXPLAINABLE_TAG if explainable else NON_EXPLAINABLE_TAG
        trial = {**tagged(tables), name: (table, tag)}
        try:
            attached = attach_feature_tables(objects, fovs, trial)
        except (ValueError, TypeError) as error:  # fallback: asked again, with what was wrong
            say(f"It cannot be used: {error}.")
            continue
        tables[name] = (table, read, tag)
        columns = count(len(attached.columns[name]), "feature column")
        say(f"{name}: {columns}, {tag}, checked.")


def _sorted(table: pd.DataFrame, objects: pd.DataFrame) -> pd.DataFrame:
    """``table`` with its rows sorted by its identity columns (those it shares with the
    observation table, matched as ``attach_feature_tables`` matches them), so a table saved
    in another row order has the same checksum (owner, 2026-10-06)."""
    key = [c for c in table.columns if c in objects.columns]
    if not key:
        return table
    text = pd.DataFrame({c: [identity_text(v) for v in table[c].tolist()] for c in key})
    return table.iloc[text.sort_values(key, kind="stable").index.to_numpy()]


def entries(tables: Tables, objects: pd.DataFrame) -> list[dict[str, Any]]:
    """The tables as the saved answers record them: name, path, tag and checksum, of the rows
    sorted by their identity."""
    return [
        {
            "name": name,
            "path": path,
            "tag": tag,
            "checksum": table_checksum(_sorted(table, objects)),
        }
        for name, (table, path, tag) in tables.items()
    ]


def tag_of(entry: Mapping[str, Any]) -> str:
    """A saved table's tag; non-explainable when saved without one (before 2026-10-06)."""
    return read_tag(entry.get("tag")) or NON_EXPLAINABLE_TAG


def identity(dataset: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """The tables' names, checksums and tags, which must match for saved answers to be
    reused."""
    return [(e["name"], e["checksum"], tag_of(e)) for e in dataset.get("feature_tables") or []]


def changed(saved: Mapping[str, Any], dataset: Mapping[str, Any]) -> list[str]:
    """What differs between the tables the answers were saved for and these: ``the
    observation table``, ``the FOV table``, ``the feature table 'DINOv2'`` (changed, added or
    no longer given), so a refusal names it (owner, 2026-10-06)."""
    found = []
    if saved.get("checksum") != dataset.get("checksum"):
        found.append("the observation table")
    if saved.get("fovs_checksum", "missing") != dataset.get("fovs_checksum"):
        found.append("the FOV table")
    before = {name: rest for name, *rest in identity(saved)}
    now = {name: rest for name, *rest in identity(dataset)}
    for name in dict.fromkeys([*before, *now]):
        if name not in now:
            found.append(f"the feature table {name!r}, not given this time")
        elif name not in before:
            found.append(f"the feature table {name!r}, new")
        elif before[name] != now[name]:
            found.append(f"the feature table {name!r}")
    if saved.get("description") != dataset.get("description"):
        found.append("the experiment description")
    return found
