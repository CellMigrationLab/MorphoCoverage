"""Other feature tables for the same observations: validated, then attached as named blocks.

Feature tables come one per provenance (fiberfeatures, CellProfiler, DINOv2), each with a
name and **tagged** ``"explainable"`` or ``"non-explainable"`` (owner, 2026-10-06), any mix
allowed: ``{"fiberfeatures": (table, "explainable"), "DINOv2": (table, "non-explainable")}``.
A bare DataFrame is non-explainable, as before. The tag is read ignoring case, ``_`` or a
space for the hyphen (``"non_explainable"``); any other tag is refused.

- An **explainable** table's columns are explainable features, as the observation table's own
  numeric columns are (an implicit explainable table): declared in ``Setup.features``, each is
  tested one by one (the discovery, the heatmap, SuperPlots, "Did I image enough?").
- A **non-explainable** table, such as the deep-learning embeddings of a DINO model, is never
  tested feature by feature; with the explainable features it makes the maps, the
  populations, the copy checks and a fingerprint of its own, never novelty, which reads the
  explainable features only (owner, 2026-10-05 and 2026-10-06; ``workflows``,
  ``docs/common/data_format.md``).

A column name found in two tables is kept in the observation table and prefixed with its
table's name in every other table, ``"fiberfeatures: area"`` (``renamed``); a name found once
is kept (owner, 2026-10-06), so two embeddings with the same column names load together.

``attach_feature_tables`` validates every table against the observation table and returns
the observation table with every table's columns attached (``FeatureTables``). One row of a
table is one observation, identified as the observation table identifies it
(``observation_identity``): the FOV key columns the observation table holds (the analysis
groups and the field identifier, as ``validate_input_tables`` resolves them), then
``label_id``, ``patch_id`` (CellPatcher's patch, #404; read after the field key, never
alone) and the within-field coordinates ``z``, ``z0``, ``z1``, ``c``, ``t`` when the observation
table has them; a ``label_id`` or ``patch_id`` empty in every row is read as absent
(``_within_identity``). The FOV key is matched by its typed value (FOV ``1`` is not FOV
``"1"``, #420); the within-field columns as text, a whole number written as a decimal read as
that whole number, so ``1``, ``1.0`` and ``"1"`` are one label (owner, 2026-10-06: a CSV column
with one empty cell is read as decimals; ``_observation_keys``). A table must:

- hold every identity column, filled in every row (a ``label_id`` or ``patch_id`` empty in
  some rows is refused, #596), and match every observation exactly once: no observation
  missing, no row matching none, no observation twice;
- agree with the observation table on the identity metadata both hold (``patch_set``,
  ``object_set``, ``parent_id``: MorphoFeature's patch identity, #603), never features;
- hold numeric feature columns only (every column but the identity), none named like
  MorphoBricks metadata (``condition``, ``z``, ``label_id``, ...), and none without a value
  (``one_field=True``, a live session's next field, keeps such a column as missing);
- hold no infinite value; missing values are kept and counted (``missing``), never
  imputed, and each analysis that reads the table leaves out the observations missing one
  of its values, and says how many;
- have a non-empty name of its own (``"explainable"``, ``"combined"`` and ``"observation
  table"`` name the explainable features, the weighted combined space and the observation
  table's own features beside explainable tables).

Every problem is collected and raised at once (``ValueError``), naming the table. A column
with one value everywhere is accepted and listed (``constant``): no analysis can use it.

``mfa_weights`` gives the weight of each column in the weighted combined space (owner,
2026-10-06): every table, robustly standardised, is divided by its own first singular value
over ``sqrt(n - 1)``, as in multiple factor analysis (MFA), so that each table's first axis
has variance 1 and none outweighs another, whatever its number of columns, however
correlated they are and whatever the order of the tables (owner, 2026-10-06, audit 8; before,
the first table kept weight 1 and set the scale of the others). ``table_shares`` gives each
table's share of a principal axis of that space. With one table, or without other tables,
nothing is weighted and every analysis is as before.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ._checks import check_flag
from ._identity import identity_key, row_keys
from ._observation_keys import (
    IDENTITY_METADATA,
    WITHIN_COLUMNS,
    identity_text,
    match_problems,
    metadata_columns,
    metadata_problems,
    observation_identity,
    observed_keys,
)
from ._repeat_alias import refuse_repeat_alias
from ._repeat_groups import REPEAT_GROUP_COLUMN
from ._seeds import plain
from ._within_identity import (
    LABEL_COLUMN,
    PATCH_COLUMN,
    absent_identity_text,
    duplicate_identity_text,
    feature_candidates,
)
from ._wording import count, listing
from .metadata import (
    MORPHOBRICKS_FOV_CANDIDATES,
    MORPHOBRICKS_SHARED_COLUMNS,
    TARGET_COLUMN,
    WITHIN_FOV_METADATA_COLUMNS,
    empty_values,
)

# The names of the explainable features, of the weighted combined space, and of the
# observation table's own declared features beside explainable tables (owner, 2026-10-06).
EXPLAINABLE = "explainable"
COMBINED = "combined"
OBSERVATION_TABLE = "observation table"
RESERVED_NAMES = (EXPLAINABLE, COMBINED, OBSERVATION_TABLE)
# The two tags of a table (owner, 2026-10-06); a bare DataFrame is non-explainable.
EXPLAINABLE_TAG = "explainable"
NON_EXPLAINABLE_TAG = "non-explainable"
TAGS = (EXPLAINABLE_TAG, NON_EXPLAINABLE_TAG)
# Columns that describe a row rather than measure it: never a feature of another table.
_METADATA = {
    *MORPHOBRICKS_SHARED_COLUMNS,
    *MORPHOBRICKS_FOV_CANDIDATES,
    *WITHIN_FOV_METADATA_COLUMNS,
    TARGET_COLUMN,
    REPEAT_GROUP_COLUMN,
    LABEL_COLUMN,
    PATCH_COLUMN,
    *IDENTITY_METADATA,
}
# The observations named in a message, at most.
_SHOWN = 3


@dataclass(frozen=True)
class FeatureTables:
    """What ``attach_feature_tables`` checked and attached (see the module).

    - ``objects``: the observation table, its rows and index unchanged, with every table's
      feature columns attached in its row order;
    - ``columns``: each table's name and its feature columns (their final names), in the
      order given;
    - ``missing``: each table's missing values, and ``incomplete`` the observations holding
      at least one, which every analysis reading the table leaves out;
    - ``identity``: the columns that identify an observation;
    - ``constant``: each table's columns with one value everywhere, which no analysis uses;
    - ``tags``: each table's tag, ``"explainable"`` or ``"non-explainable"``;
    - ``renamed``: each table's columns prefixed with its name, original to final name.
    """

    objects: pd.DataFrame
    columns: dict[str, tuple[str, ...]]
    missing: dict[str, int]
    incomplete: dict[str, int]
    identity: tuple[str, ...]
    constant: dict[str, tuple[str, ...]] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    renamed: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def explainable(self) -> dict[str, tuple[str, ...]]:
        """The explainable tables and their columns, in the order given."""
        return {n: c for n, c in self.columns.items() if self.tags.get(n) == EXPLAINABLE_TAG}

    @property
    def other(self) -> dict[str, tuple[str, ...]]:
        """The non-explainable tables and their columns, in the order given."""
        return {n: c for n, c in self.columns.items() if self.tags.get(n) != EXPLAINABLE_TAG}

    def lines(self, tags: bool | None = None) -> list[str]:
        """One sentence per table: its columns, how it matched, the columns renamed, its
        missing values and what they remove, its constant columns. Each table's tag is said
        with ``tags``, by default when an explainable table is among them."""
        key = ", ".join(self.identity)
        tagged = bool(self.explainable) if tags is None else tags
        lines = []
        for name, columns in self.columns.items():
            missing, rows = self.missing[name], self.incomplete[name]
            gaps = (
                f"{count(missing, 'missing value')} in {count(rows, 'row')}, which every "
                f"analysis reading {name} leaves out, counted there"
                if missing
                else "no missing value"
            )
            empty = [c for c in columns if missing and self.objects[c].isna().all()]
            if empty:
                gaps += f"; no value at all in {listing(empty, _SHOWN)}"
            constant = self.constant.get(name, ())
            if constant:
                gaps += (
                    f"; {count(len(constant), 'column')} with one value everywhere "
                    f"({listing(list(constant), _SHOWN)}), which no analysis can use"
                )
            renamed = self.renamed.get(name, {})
            if renamed:  # said once, here (owner, 2026-10-06)
                also = "is also a column name" if len(renamed) == 1 else "are also column names"
                finals = [f'"{f}"' for f in renamed.values()]
                gaps += (
                    f"; {listing(list(renamed), _SHOWN)} {also} in another table, so named "
                    f"{listing(finals, _SHOWN)} here"
                )
            label = f"{name} ({self.tags.get(name, NON_EXPLAINABLE_TAG)})" if tagged else name
            lines.append(
                f"{label}: {count(len(columns), 'feature column')}, every observation matched "
                f"once by {key}; {gaps}."
            )
        return lines

    def summary(self) -> str:
        """The tables in sentences, one line each."""
        return "\n".join(self.lines())


def read_tag(tag: Any) -> str | None:
    """``tag`` as one of ``TAGS`` (case, ``_`` and spaces aside), or ``None`` when it is
    neither."""
    if not isinstance(tag, str):
        return None
    word = re.sub(r"[\s_]+", "-", tag.strip().casefold())
    return word if word in TAGS else None


def any_explainable(feature_tables: Mapping[str, Any] | None) -> bool:
    """Whether any of ``feature_tables`` is tagged explainable."""
    return any(_tagged(given)[1] == EXPLAINABLE_TAG for given in (feature_tables or {}).values())


def _tagged(given: Any) -> tuple[Any, str | None]:
    """A table and its tag from ``given``: a DataFrame (non-explainable) or ``(table, tag)``;
    the tag ``None`` when it is not one of ``TAGS``."""
    if isinstance(given, tuple) and len(given) == 2:
        return given[0], read_tag(given[1])
    return given, NON_EXPLAINABLE_TAG


def prefixed(table: str, column: Any) -> str:
    """A column's final name when another table or the observation table holds the same
    name: the table's name first, ``"fiberfeatures: area"``."""
    return f"{table}: {column}"


def shared_column_text(column: Any, first: str, second: str) -> str:
    """The refusal of one column name declared for two tables, with the names to use."""
    return (
        f"{column!r} is a column of both {first!r} and {second!r}: the tables are read with "
        f"such columns prefixed by their table's name, so declare {prefixed(first, column)!r} "
        f"for {first!r} and {prefixed(second, column)!r} for {second!r}"
    )


def _final_names(
    objects: pd.DataFrame, features: Mapping[str, list[Any]]
) -> dict[str, dict[Any, str]]:
    """Each table's final column names: a name found in the observation table or in another
    table prefixed with the table's name, ``"fiberfeatures: area"``; any other kept."""
    seen: dict[Any, int] = {}
    for columns in features.values():
        for column in dict.fromkeys(columns):
            seen[column] = seen.get(column, 0) + 1
    own = set(objects.columns)
    return {
        name: {c: prefixed(name, c) if c in own or seen[c] > 1 else c for c in columns}
        for name, columns in features.items()
    }


def _name_problems(name: object, seen: list[str]) -> list[str]:
    """Why ``name`` cannot name a table: empty, reserved, or another table's (any case)."""
    if not isinstance(name, str) or not name.strip():
        return [f"a table name must be a non-empty text, not {name!r}"]
    folded = name.strip().casefold()
    if folded in RESERVED_NAMES:
        reason = (
            f"{name!r} names the explainable features, the observation table or the combined "
            "space; "
            "give the table another name"
        )
        return [reason]
    if folded in seen:
        return [f"{name!r} names two tables (names are compared ignoring case)"]
    return []


def _column_problems(
    name: str,
    table: pd.DataFrame,
    columns: list[Any],
    final: Mapping[Any, str],
    objects: pd.DataFrame,
    taken: Mapping[str, str],
    one_field: bool,
) -> list[str]:
    """Whether the feature columns of ``table`` are numeric, finite, by their final names
    (``final``) its own, and, unless ``one_field``, hold a value."""
    problems = []
    if not columns:
        problems.append(f"{name!r} holds no feature column beside the identity columns")
    metadata = [c for c in columns if str(c) in _METADATA]
    if metadata:
        problems.append(
            f"{name!r} holds metadata columns {metadata}, which are never features; keep only "
            "the identity columns and the features"
        )
    clash = [final[c] for c in columns if final[c] in objects.columns]
    if clash:
        problems.append(
            f"{name!r} has columns named as columns of the observation table even with its "
            f"name before them: {listing(clash, _SHOWN)}; rename them, as each feature must "
            "have one name"
        )
    shared: dict[str, list[Any]] = {}
    for column in columns:
        if final[column] in taken:
            shared.setdefault(taken[final[column]], []).append(final[column])
    for other, both in shared.items():
        problems.append(
            f"{other!r} and {name!r} share columns {listing(both, _SHOWN)}; rename them, as "
            "each feature must have one name"
        )
    complex_, numeric, words = _column_kinds(table, columns)
    if complex_:
        problems.append(
            f"{name!r} has complex columns: {listing(complex_, _SHOWN)} (a feature holds real "
            "numbers)"
        )
    if words:
        problems.append(
            f"{name!r} has columns that are not numbers: {listing(words, _SHOWN)} (a feature "
            "holds real numbers; an identity column must be named as in the observation table)"
        )
    values = table[numeric].to_numpy(dtype=float) if numeric else np.empty((0, 0))
    infinite = int(np.isinf(values).sum())
    if infinite:
        problems.append(
            f"{name!r} holds {count(infinite, 'infinite value')}, which no feature may hold "
            "(a missing value is allowed)"
        )
    empty = [c for c, none in zip(numeric, np.isnan(values).all(axis=0), strict=True) if none]
    if empty and len(values) and not one_field:
        problems.append(
            f"{name!r} has columns without a single value: {listing(empty, _SHOWN)}; leave "
            "them out of the table"
        )
    return problems


def _column_kinds(
    table: pd.DataFrame, columns: list[Any]
) -> tuple[list[Any], list[Any], list[Any]]:
    """The ``columns`` of ``table`` that are complex, real numbers, and neither. Complex
    columns are told apart before any float cast, which would drop their imaginary part (an
    infinity in it unseen, a varying one read as constant; #485)."""
    complex_ = [c for c in columns if pd.api.types.is_complex_dtype(table[c])]
    numeric = [
        c
        for c in columns
        if pd.api.types.is_numeric_dtype(table[c])
        and not pd.api.types.is_bool_dtype(table[c])
        and c not in complex_
    ]
    words = [c for c in columns if c not in numeric and c not in complex_]
    return complex_, numeric, words


def _constant(block: pd.DataFrame) -> tuple[str, ...]:
    """The columns of ``block`` with one value everywhere (missing values aside)."""
    values = block.to_numpy(dtype=float)
    if not len(values):
        return ()
    # Infinities stand in for missing values, so a column without a value (one field) is quiet.
    low = np.where(np.isnan(values), np.inf, values).min(axis=0)
    high = np.where(np.isnan(values), -np.inf, values).max(axis=0)
    return tuple(c for c, s in zip(block.columns, high - low, strict=True) if s == 0)


def attach_feature_tables(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    feature_tables: Mapping[str, pd.DataFrame | tuple[pd.DataFrame, str]],
    *,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    one_field: bool = False,
) -> FeatureTables:
    """Validate ``feature_tables`` (a name for each table, its DataFrame or ``(DataFrame,
    tag)``) against the observation table and attach their columns to it (see the module).
    ``fov_col`` and ``group_cols`` are as for ``validate_input_tables``, which identify the
    fields. ``one_field=True`` is for a live session: the tables hold one field, in which a
    feature may have no value at all (it may have one in the next field), kept as missing."""
    if not isinstance(objects, pd.DataFrame):
        raise TypeError("objects must be a pandas DataFrame")
    if not isinstance(feature_tables, Mapping) or not feature_tables:
        raise TypeError(
            "feature_tables must map each table's name to its DataFrame, or to (DataFrame, "
            "'explainable' or 'non-explainable')"
        )
    problems: list[str] = []
    given = _given_tables(feature_tables, problems)
    refuse_repeat_alias(objects=objects, fovs=fovs)
    tables = {name: table for name, (table, _) in given.items()}
    for name, table in tables.items():
        refuse_repeat_alias(**{f"feature table {name!r}": table})
    if check_flag(one_field, "one_field"):
        _check_one_row(fovs)
    identity = observation_identity(objects, fovs, fov_col=fov_col, group_cols=group_cols)
    observed = observed_keys(objects, identity, duplicate_identity_text())
    if one_field:
        _check_one_field(objects, fovs, identity)
    usable = _usable_tables(tables, objects, identity, problems)
    finals = _final_names(objects, {name: features for name, (_, features) in usable.items()})
    found = _blocks(usable, finals, identity, observed, objects, problems, one_field)
    if problems:
        raise ValueError("the other feature tables cannot be used: " + "; ".join(problems))
    merged = pd.concat([objects, *found.blocks], axis=1)
    tags = {str(name): tag for name, (_, tag) in given.items()}
    columns = found.columns
    renamed = {name: {str(c): f for c, f in finals[name].items() if f != c} for name in columns}
    renamed = {name: pairs for name, pairs in renamed.items() if pairs}
    return FeatureTables(
        merged, columns, found.missing, found.incomplete, identity, found.constant, tags, renamed
    )


def _check_one_row(fovs: pd.DataFrame | None) -> None:
    """Refuse ``one_field=True`` for anything but a FOV table of one row."""
    if not isinstance(fovs, pd.DataFrame) or len(fovs) != 1:
        rows = "no table" if fovs is None else f"{len(fovs)} rows"
        raise ValueError(f"one_field=True needs fovs with the one row of that field, not {rows}")


def _check_one_field(objects: pd.DataFrame, fovs: pd.DataFrame, identity: Sequence[str]) -> None:
    """Refuse observations of another field than the one row of ``fovs``: its key (the groups and
    the field identifier) by typed values, never a plane, a stage height or a label."""
    key = [c for c in identity if c in fovs.columns and c not in WITHIN_COLUMNS]
    empty = [c for c in key if empty_values(fovs[c]).any()]
    if empty:
        raise ValueError(f"one_field=True, but the row of fovs has no {listing(empty, _SHOWN)}")
    ours, held = row_keys(fovs, key)[:1], row_keys(objects, key)  # both empty without a key
    other = {k for k in held if k not in ours}
    if other:
        first = objects[key].iloc[next(i for i, k in enumerate(held) if k in other)]
        differ = [c for c in key if identity_key(first[c]) != identity_key(fovs[c].iloc[0])]
        shown = [
            f"{c} {plain(first[c])!r}, where fovs has {plain(fovs[c].iloc[0])!r}" for c in differ
        ]
        more = f", and {count(len(other) - 1, 'more field')}" if len(other) > 1 else ""
        raise ValueError(
            "one_field=True, but the observation table holds another field: "
            f"{listing(shown, _SHOWN)}{more}"
        )


class _Blocks(NamedTuple):
    """The usable tables' columns as blocks of the observation table, and per table its
    final column names, missing values, incomplete rows and constant columns."""

    blocks: list[pd.DataFrame]
    columns: dict[str, tuple[str, ...]]
    missing: dict[str, int]
    incomplete: dict[str, int]
    constant: dict[str, tuple[str, ...]]


def _given_tables(
    feature_tables: Mapping[Any, Any], problems: list[str]
) -> dict[Any, tuple[Any, str]]:
    """Each table and its tag (non-explainable when none); an unknown tag added to
    ``problems``."""
    given: dict[Any, tuple[Any, str]] = {}
    for name, value in feature_tables.items():
        table, tag = _tagged(value)
        if tag is None:
            problems.append(
                f"the table {name!r} is tagged {value[1]!r}: tag it 'explainable' (each column "
                "read and tested one by one) or 'non-explainable' (an embedding such as DINO, "
                "read only as a whole)"
            )
        given[name] = (table, tag or NON_EXPLAINABLE_TAG)
    return given


def _usable_tables(
    tables: Mapping[Any, Any],
    objects: pd.DataFrame,
    identity: Sequence[str],
    problems: list[str],
) -> dict[str, tuple[pd.DataFrame, list[Any]]]:
    """The tables with a usable name, that are DataFrames holding the identity columns, and
    their feature columns (never the identity metadata the observation table holds, #603);
    the others' problems added to ``problems``."""
    seen: list[str] = []
    usable: dict[str, tuple[pd.DataFrame, list[Any]]] = {}
    for name, table in tables.items():
        named = _name_problems(name, seen)
        problems += named
        label = str(name)
        if not isinstance(table, pd.DataFrame):
            problems.append(f"the table {label!r} must be a pandas DataFrame")
            continue
        seen.append(label.strip().casefold())
        absent = [c for c in identity if c not in table.columns]
        if absent:
            problems.append(absent_identity_text(label, absent, identity))
            continue
        if not named:
            checked = metadata_columns(table, objects)
            features = feature_candidates(table, identity)
            usable[label] = (table, [c for c in features if c not in checked])
    return usable


def _blocks(
    usable: Mapping[str, tuple[pd.DataFrame, list[Any]]],
    finals: Mapping[str, Mapping[Any, str]],
    identity: Sequence[str],
    observed: pd.Series,
    objects: pd.DataFrame,
    problems: list[str],
    one_field: bool,
) -> _Blocks:
    """Each usable table matched to the observations and checked; its columns, by their
    final names, as a block in the observations' order. The problems added to ``problems``."""
    taken: dict[str, str] = {}
    found = _Blocks([], {}, {}, {}, {})
    for label, (table, features) in usable.items():
        final = finals[label]
        wrong, keys = match_problems(label, table, identity, observed)
        if keys is not None and not wrong:
            wrong += metadata_problems(label, table, keys, objects, observed)
        wrong += _column_problems(label, table, features, final, objects, taken, one_field)
        taken.update({final[c]: label for c in features})
        problems += wrong
        if wrong:
            continue
        values = table[features].set_axis(keys.to_numpy(), axis=0)
        block = values.reindex(observed.to_numpy()).set_axis(objects.index, axis=0)
        block = block.set_axis([final[c] for c in features], axis=1)
        found.blocks.append(block)
        found.columns[label] = tuple(block.columns)
        found.missing[label] = int(block.isna().to_numpy().sum())
        found.incomplete[label] = int(block.isna().any(axis=1).sum())
        found.constant[label] = _constant(block)
    return found


def mfa_weights(
    z: np.ndarray, features: Sequence[str], blocks: Mapping[str, Sequence[str]]
) -> np.ndarray:
    """Each column's weight in the weighted combined space (see the module): ``z`` holds the
    robustly standardised ``features``, ``blocks`` each table's columns. With two tables or
    more, a table is weighted ``sqrt(n - 1)`` over the first singular value of its columns
    centred on their means, so its first axis has variance 1 whatever the order of the
    tables (owner, 2026-10-06, audit 8); with one, nothing is weighted. A column of no block,
    or of a table without variance, keeps 1."""
    weights = np.ones(len(features))
    position = {f: i for i, f in enumerate(features)}
    tables = [[position[c] for c in columns if c in position] for columns in blocks.values()]
    tables = [index for index in tables if index]
    if len(tables) < 2:
        return weights
    for index in tables:
        part = z[:, index] - z[:, index].mean(axis=0)
        singular = float(np.linalg.svd(part, compute_uv=False)[0]) if len(z) else 0.0
        if singular > 0:
            weights[index] = np.sqrt(len(z) - 1) / singular
    return weights


def table_shares(
    loadings: np.ndarray, features: Sequence[str], blocks: Mapping[str, Sequence[str]]
) -> dict[str, list[float]]:
    """Each table's share of each principal axis: the sum of its columns' squared loadings
    (``loadings``: one row per feature, one column per axis, each axis of unit length)."""
    position = {f: i for i, f in enumerate(features)}
    shares = {}
    for name, columns in blocks.items():
        index = [position[c] for c in columns if c in position]
        shares[name] = [float(np.square(loadings[index, axis]).sum()) for axis in range(2)]
    return shares


__all__ = [
    "COMBINED",
    "EXPLAINABLE",
    "EXPLAINABLE_TAG",
    "LABEL_COLUMN",
    "NON_EXPLAINABLE_TAG",
    "OBSERVATION_TABLE",
    "TAGS",
    "FeatureTables",
    "any_explainable",
    "attach_feature_tables",
    "identity_text",
    "mfa_weights",
    "observation_identity",
    "prefixed",
    "read_tag",
    "shared_column_text",
    "table_shares",
]
