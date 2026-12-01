"""A feature brick's output, read by its tables' structure alone (MorphoBricks-Spec ADR 0007
"MorphoCoverage", owner decision of 19 November 2026).

MorphoCoverage reads feature tables, not run folders: the one path its entry takes is a feature
output, MorphoFeature's run folder holding its MorphoCoverage export, one folder per object set,
``coverage/<object set>/`` with ``coverage.json`` (schema 3), the observation table
(``objects``), the FOV table (``fovs``) and the feature tables ``coverage.json`` names, as CSV
or Parquet (its ``table_format``). Nothing of MorphoFeature is imported and no run folder, image
or run manifest is read: upstream validation is the feature brick's, done before.

The structure checks, each a ``DescriptionRefused`` with its code, before anything is computed:

- no ``coverage/<object set>/coverage.json`` at the path (a preprocessing run folder given in
  its place included), or a table ``coverage.json`` names that is not there: ``EXPORT_MISSING``;
- ``coverage.json`` as ``described.read_coverage`` reads it: another schema version, an
  unexported set, a malformed experiment block, a key given twice (its codes);
- an exported set's ``coverage.json`` without ``table_format``, ``identity_columns`` or
  ``tables`` as MorphoFeature writes them, or a table that cannot be read or lacks an identity
  column: ``EXPORT_MALFORMED``.

The digests of every file read are the input's identity in the run record; the feature output's
own ``morphobricks_entry.json`` identity, when it has one, is information.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .._described_shape import EXPORT_MALFORMED, EXPORT_MISSING, DescriptionRefused
from ..described import COVERAGE_FILE, CoverageRecord, read_coverage
from ._entry_record import ENTRY_FILENAME, file_sha256
from ._guided_tables import TEXT_IDENTITY, Tables, read_table

COVERAGE_DIR = "coverage"
FOV_KEY = ("condition", "biological_repeat", "technical_repeat", "position_id")
TABLE_FORMATS = ("csv", "parquet")
_TAGS = ("explainable", "non-explainable")


@dataclass(frozen=True)
class FeatureOutput:
    """A feature output: its ``path``, the object ``sets`` with a ``coverage.json``, and its
    own entry ``identity`` (None when it wrote no record, or one that cannot be read)."""

    path: Path
    sets: tuple[str, ...]
    identity: str | None


@dataclass(frozen=True)
class ExportedSet:
    """One exported object set: its ``coverage.json`` (``record`` as read, ``coverage``
    checked), its folder, and the feature columns and observation unit it declares."""

    output: FeatureOutput
    object_set: str
    folder: Path
    record: Mapping[str, Any]
    coverage: CoverageRecord

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Every feature column the set's tables hold, in ``coverage.json``'s order."""
        tables = self.record["tables"].values()
        return tuple(column for entry in tables for column in entry["units"])

    @property
    def observation_unit(self) -> str | None:
        """The unit the feature providers agree on, as ``coverage.json`` records it."""
        return self.record.get("observation_unit")


def _refused(code: str, message: str) -> DescriptionRefused:
    return DescriptionRefused(code, message)


def _entry_identity(path: Path) -> str | None:
    """The ``identity`` of the feature output's own record (information only)."""
    try:
        record = json.loads((path / ENTRY_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # fallback: information only; None records that it is unknown
        return None
    identity = record.get("identity") if isinstance(record, dict) else None
    return identity if isinstance(identity, str) else None


def open_feature_output(path: Path) -> FeatureOutput:
    """The feature output at ``path``, or ``EXPORT_MISSING`` when it holds no export."""
    folder = path / COVERAGE_DIR
    sets = (
        tuple(sorted(d.name for d in folder.iterdir() if (d / COVERAGE_FILE).is_file()))
        if folder.is_dir()
        else ()
    )
    if not sets:
        raise _refused(
            EXPORT_MISSING,
            f"{path} is not a feature output: it holds no {COVERAGE_DIR}/<object set>/"
            f"{COVERAGE_FILE}. Give the output of a feature brick (MorphoFeature's run folder "
            "with its MorphoCoverage export), not a preprocessing run folder or a table; "
            "MorphoCoverage reads feature tables only",
        )
    return FeatureOutput(path, sets, _entry_identity(path))


def _checked_record(record: Mapping[str, Any], source: Path) -> None:
    """Refuse (``EXPORT_MALFORMED``) an exported set's ``coverage.json`` without the keys the
    entry reads, of the shape MorphoFeature writes."""
    tables = record.get("tables")
    problems = [
        "table_format" * (record.get("table_format") not in TABLE_FORMATS),
        "identity_columns" * (not _strings(record.get("identity_columns"))),
        "tables" * (not isinstance(tables, Mapping) or not tables),
    ]
    for name, entry in (tables if isinstance(tables, Mapping) else {}).items():
        shaped = isinstance(entry, Mapping) and _inside(entry.get("file"))
        shaped = shaped and entry.get("tag") in _TAGS and isinstance(entry.get("units"), Mapping)
        problems.append(f"tables.{name}" * (not shaped))
    named = [p for p in problems if p]
    if named:
        raise _refused(
            EXPORT_MALFORMED,
            f"{source}: an exported set's coverage.json has no valid {', '.join(named)} (as "
            "MorphoFeature writes them, schema_version 3); re-export the set with MorphoFeature",
        )


def _inside(value: object) -> bool:
    """Whether ``value`` is a relative path that stays inside the set's folder."""
    if not isinstance(value, str) or not value:
        return False
    path = Path(value)
    return not path.is_absolute() and ".." not in path.parts


def _strings(value: object) -> bool:
    """Whether ``value`` is a non-empty list of strings."""
    return isinstance(value, list) and bool(value) and all(isinstance(v, str) for v in value)


def read_set(output: FeatureOutput, object_set: str) -> ExportedSet:
    """The exported ``object_set`` of ``output``, its ``coverage.json`` checked (see the
    module); no table is read yet."""
    if object_set not in output.sets:
        raise _refused(EXPORT_MISSING, f"{output.path} exports no object set {object_set!r}")
    folder = output.path / COVERAGE_DIR / object_set
    coverage = read_coverage(folder / COVERAGE_FILE)
    record = json.loads((folder / COVERAGE_FILE).read_text(encoding="utf-8"))
    _checked_record(record, folder / COVERAGE_FILE)
    return ExportedSet(output, object_set, folder, record, coverage)


@dataclass(frozen=True)
class ExportTables:
    """The tables of one exported set: the observation and FOV tables, the feature tables
    (``Tables``: name -> table, path, tag) and the SHA-256 of every file read, by its path
    relative to the feature output."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    tables: Tables
    digests: Mapping[str, str]


def _read(exported: ExportedSet, name: str, what: str, key: tuple[str, ...]) -> pd.DataFrame:
    """One table of the set, read (identity columns of a CSV as text), its key checked."""
    path = exported.folder / name
    if not path.is_file():
        raise _refused(EXPORT_MISSING, f"{path}: the {what} coverage.json names is not there")
    try:
        if exported.record["table_format"] == "parquet":
            table = pd.read_parquet(path)
        else:
            table = read_table(str(path), what, TEXT_IDENTITY)[0]
    except (OSError, ValueError, ImportError) as error:
        raise _refused(EXPORT_MALFORMED, f"{path}: the {what} cannot be read ({error})") from error
    missing = [c for c in key if c not in table.columns]
    if missing:
        message = f"{path}: the {what} has no identity column {missing} that coverage.json names"
        raise _refused(EXPORT_MALFORMED, message)
    return table


def read_tables(exported: ExportedSet) -> ExportTables:
    """Every table of the set, read and its identity columns checked (see the module)."""
    fmt = exported.record["table_format"]
    identity = tuple(exported.record["identity_columns"])
    names = {"objects": f"objects.{fmt}", "fovs": f"fovs.{fmt}"}
    objects = _read(exported, names["objects"], "observation table", identity)
    fovs = _read(exported, names["fovs"], "FOV table", FOV_KEY)
    tables: Tables = {}
    for name, entry in exported.record["tables"].items():
        table = _read(exported, entry["file"], f"feature table {name!r}", identity)
        tables[name] = (table, entry["file"], entry["tag"])
    files = [
        COVERAGE_FILE,
        *names.values(),
        *(e["file"] for e in exported.record["tables"].values()),
    ]
    base = f"{COVERAGE_DIR}/{exported.object_set}"
    digests = {f"{base}/{f}": file_sha256(exported.folder / f) for f in files}
    return ExportTables(objects, fovs, tables, dict(sorted(digests.items())))
