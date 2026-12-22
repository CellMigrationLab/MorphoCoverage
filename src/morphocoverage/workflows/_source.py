"""The identity of the acquisition a result was computed on (private).

``report`` and ``optimise`` record ``source_identity(objects, fovs)`` on their result;
``html_report`` and ``document`` check it, so one page or one document cannot mix conclusions
from one acquisition with figures, downloads or a plan from another (issue 359).

The identity is a SHA-256 digest of both tables, independent of the order of rows and columns
and type-preserving: integer ``1``
and text ``"1"`` give different digests, as do ``1`` and ``1.0`` held in different dtypes.
Object columns are hashed through their distinct values, so the cost is one Python pass over
the distinct values, not over the rows.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..feature_tables import _tagged

# What stands for a missing value in an object column (pandas codes it -1 when factorizing).
_MISSING = hashlib.sha256(b"missing").digest()
TABLES_KEY = "feature_tables_source"  # the setting that identifies a report's feature tables


def labelled_by_position(objects: pd.DataFrame) -> dict[str, bool]:
    """The setting that says ``_identity.one_label_each`` relabelled ``objects``, or none."""
    return {} if objects.index.is_unique else {"rows_by_position": True}


def _text_hash(text: str) -> np.uint64:
    return np.frombuffer(hashlib.sha256(text.encode()).digest()[:8], dtype=np.uint64)[0]


def _column_hash(values: pd.Series) -> np.ndarray:
    """One uint64 per row; equal values of equal type hash alike."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype(object)
    if values.dtype == object:
        if pd.api.types.infer_dtype(values, skipna=True) != "string":
            # factorize reads 1, 1.0 and True as one value: each value beside its type instead.
            missing = values.isna().to_numpy()
            pairs = [None if m else (type(v), v) for v, m in zip(values, missing, strict=True)]
            values = pd.Series(pd.Index(pairs, tupleize_cols=False), dtype=object)
        codes, uniques = pd.factorize(values, use_na_sentinel=True)
        typed = np.array(
            [_text_hash(f"{type(u).__module__}.{type(u).__name__}:{u!r}") for u in uniques]
            + [np.frombuffer(_MISSING[:8], dtype=np.uint64)[0]],
            dtype=np.uint64,
        )
        return typed[np.where(codes < 0, len(uniques), codes)]
    return pd.util.hash_array(values.to_numpy())


def _row_hashes(table: pd.DataFrame) -> np.ndarray:
    """One uint64 per row, whatever the order of the columns."""
    names = sorted(str(c) for c in table.columns)
    by_name = {str(c): table[c] for c in table.columns}
    rows = np.zeros(len(table), dtype=np.uint64)
    with np.errstate(over="ignore"):  # fallback: the hash wraps around on purpose
        for name in names:
            rows = rows * np.uint64(1000003) + _column_hash(by_name[name]) + _text_hash(name)
    return rows


def _table_digest(table: pd.DataFrame) -> bytes:
    names = sorted(str(c) for c in table.columns)
    return hashlib.sha256(repr(names).encode() + np.sort(_row_hashes(table)).tobytes()).digest()


def rows_identity(objects: pd.DataFrame) -> str:
    """The digest of which label (the index) names which row of ``objects``: a report keeps
    each observation's group under its row's label, or under its position when labels repeat
    (``_identity.one_label_each``). The order of rows whose labels move with them is ignored."""
    labels = objects.index if objects.index.is_unique else pd.RangeIndex(len(objects))
    named = _column_hash(pd.Series(labels.to_numpy()))
    with np.errstate(over="ignore"):  # fallback: the hash wraps around on purpose
        rows = _row_hashes(objects) * np.uint64(1000003) + named
    return hashlib.sha256(np.sort(rows).tobytes()).hexdigest()


def verify_rows(recorded: str | None, objects: pd.DataFrame) -> None:
    """Refuse (``ValueError``) the report's own table with its rows under other labels: the page
    would give the report's groups to other observations (issue 359)."""
    if recorded != rows_identity(objects):
        raise ValueError(
            "objects holds the values the report was run on, but its rows have other labels "
            "(another index: sorted, filtered or read again since), so the page would give the "
            "report's groups to other observations. Pass the very table given to report(), or "
            "run report() again on this one"
        )


def source_identity(objects: pd.DataFrame, fovs: pd.DataFrame) -> str:
    """The digest of the observation table and the FOV table (see the module)."""
    combined = hashlib.sha256()
    combined.update(_table_digest(objects))
    combined.update(_table_digest(fovs))
    return combined.hexdigest()


def tables_source(feature_tables: Mapping[str, Any] | None) -> dict[str, str]:
    """The setting that identifies the feature tables a report was given (their names, tags and
    contents, in any order), or none without them (issue 359)."""
    if feature_tables is None:
        return {}
    combined = hashlib.sha256()
    for name in sorted(feature_tables):
        table, tag = _tagged(feature_tables[name])
        combined.update(repr((name, tag)).encode() + _table_digest(table))
    return {TABLES_KEY: combined.hexdigest()}


def verify_tables(settings: Mapping[str, Any], feature_tables: Any) -> None:
    """Refuse (``ValueError``) feature tables other than those the report was run on, when it
    recorded them (``tables_source``)."""
    recorded = settings.get(TABLES_KEY)
    if recorded is not None and tables_source(feature_tables) != {TABLES_KEY: recorded}:
        raise ValueError(
            "feature_tables are not the tables the report was run on (their names, tags or "
            "contents differ); the page would mix the report's answers with maps and data from "
            "other tables. Pass the feature_tables given to report()"
        )


def same_source(first: str | None, other: str | None) -> bool:
    """Whether two recorded identities are the same acquisition; ``None`` (no identity
    recorded) is never the same as anything."""
    return first is not None and first == other


def verify_source(recorded: str | None, objects: pd.DataFrame, fovs: pd.DataFrame) -> None:
    """Refuse tables other than the ones a result was computed on (issue 359): ``ValueError``
    naming why, also when the result records no source."""
    if recorded is None:
        raise ValueError(
            "this report records no source tables, so the page cannot check that objects and "
            "fovs are the ones it was run on; build the page from the result report() returned"
        )
    if not same_source(recorded, source_identity(objects, fovs)):
        raise ValueError(
            "objects and fovs are not the tables the report was run on (their contents differ: "
            "a value, a row or a column changed); the page would mix the report's answers with "
            "figures and data from other tables. Pass the tables given to report()"
        )


__all__ = [
    "labelled_by_position",
    "rows_identity",
    "same_source",
    "source_identity",
    "tables_source",
    "verify_rows",
    "verify_source",
    "verify_tables",
]
