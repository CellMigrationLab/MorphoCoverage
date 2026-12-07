"""A feature brick's output, read by its tables' structure alone (MorphoBricks-Spec ADR 0007
"MorphoCoverage", owner decision of 19 November 2026).

MorphoCoverage reads feature tables, not run folders: the one path its entry takes is a feature
output, MorphoFeature's run folder holding its MorphoCoverage export, one folder per object set,
``coverage/<object set>/`` with ``coverage.json`` (schema 3), the observation table
(``objects``), the FOV table (``fovs``) and the feature tables ``coverage.json`` names, as CSV
or Parquet (its ``table_format``). Nothing of MorphoFeature is imported and no run folder or
image is read: upstream validation is the feature brick's, done before.

The export is verified first (owner decision of 2 December 2026, B7 Q7): every file the entry
reads (``coverage.json``, ``objects``, ``fovs`` and each feature table) must have the SHA-256
that MorphoFeature's ``run_manifest.json`` (at the feature output's root, its ``files``, keyed
by the path relative to the root) records for it. Each file is read once (``snapshot``), its
bytes hashed and compared before any of its values is parsed from those same bytes, and that
digest is the one recorded (Spec ADR 0007 T9; review bn B1); a changed byte, a file that
changed while it was read or a digest the manifest does not hold is ``EXPORT_MALFORMED``,
naming the file, and so is a feature output without a readable ``run_manifest.json`` with its
``files``.

The structure checks, each a ``DescriptionRefused`` with its code, before anything is computed:

- no ``coverage/<object set>/coverage.json`` at the path, or a table ``coverage.json`` names
  that is not there: ``EXPORT_MISSING`` (the entry refuses a path that is neither a feature
  output nor a file before, ``coverage_input_missing``, ``_entry_input``; ``open_feature_output``
  refuses it for ``morphocoverage settings --feature-output``);
- no readable ``run_manifest.json`` with ``files``, or a file read whose digest it does not
  record or records otherwise: ``EXPORT_MALFORMED`` (above);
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
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any, TypeVar

import pandas as pd

from .._described_shape import EXPORT_MALFORMED, EXPORT_MISSING, DescriptionRefused
from ..described import COVERAGE_FILE, CoverageRecord, coverage_from_text
from ._entry_record import ENTRY_FILENAME, ChangedWhileRead, snapshot
from ._guided_tables import TEXT_IDENTITY, Tables
from ._table_read import read_delimited

COVERAGE_DIR = "coverage"
MANIFEST_FILE = "run_manifest.json"
FOV_KEY = ("condition", "biological_repeat", "technical_repeat", "position_id")
TABLE_FORMATS = ("csv", "parquet")
_TAGS = ("explainable", "non-explainable")
_Parsed = TypeVar("_Parsed")


@dataclass(frozen=True)
class FeatureOutput:
    """A feature output: its ``path``, the object ``sets`` with a ``coverage.json``, its own
    entry ``identity`` (None when it wrote no record, or one that cannot be read) and the
    SHA-256 its ``run_manifest.json`` records for each file (``digests``, by the path relative
    to ``path``; a file without one is absent)."""

    path: Path
    sets: tuple[str, ...]
    identity: str | None
    digests: Mapping[str, str]


@dataclass(frozen=True)
class ExportedSet:
    """One exported object set: its ``coverage.json`` (``record`` as read, ``coverage``
    checked, ``coverage_sha256`` the SHA-256 of the bytes both were parsed from), its folder,
    and the feature columns and observation unit it declares."""

    output: FeatureOutput
    object_set: str
    folder: Path
    record: Mapping[str, Any]
    coverage: CoverageRecord
    coverage_sha256: str = ""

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


def exported_sets(path: Path) -> tuple[str, ...]:
    """The object sets with a ``coverage/<object set>/coverage.json`` at ``path`` (none: it is
    no feature output)."""
    folder = path / COVERAGE_DIR
    if not folder.is_dir():
        return ()
    return tuple(sorted(d.name for d in folder.iterdir() if (d / COVERAGE_FILE).is_file()))


def open_feature_output(path: Path) -> FeatureOutput:
    """The feature output at ``path``, or ``EXPORT_MISSING`` when it holds no export."""
    sets = exported_sets(path)
    if not sets:
        raise _refused(
            EXPORT_MISSING,
            f"{path} is not a feature output: it holds no {COVERAGE_DIR}/<object set>/"
            f"{COVERAGE_FILE}. Give the output of a feature brick (MorphoFeature's run folder "
            "with its MorphoCoverage export), not a preprocessing run folder. A feature table "
            "needs no --feature-output: morphocoverage settings -o FILE writes every setting, "
            "[table] included",
        )
    return FeatureOutput(path, sets, _entry_identity(path), _manifest_digests(path))


def _manifest_digests(path: Path) -> dict[str, str]:
    """The SHA-256 of each file MorphoFeature's ``run_manifest.json`` lists, by its path
    relative to the feature output; ``EXPORT_MALFORMED`` without a readable manifest."""
    manifest = path / MANIFEST_FILE
    try:
        found = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise _refused(
            EXPORT_MALFORMED,
            f"{manifest}: no readable {MANIFEST_FILE} ({error}); the export cannot be verified "
            "against the digests MorphoFeature recorded. Give the whole run folder MorphoFeature "
            "wrote, or write it again",
        ) from error
    files = found.get("files") if isinstance(found, dict) else None
    if not isinstance(files, Mapping):
        raise _refused(
            EXPORT_MALFORMED,
            f"{manifest}: no files with their SHA-256; the export cannot be verified. Write "
            "the run again with MorphoFeature",
        )
    return {
        str(name): entry["sha256"]
        for name, entry in files.items()
        if isinstance(entry, Mapping) and isinstance(entry.get("sha256"), str)
    }


def verified(output: FeatureOutput, path: Path, digest: str) -> None:
    """Refuse (``EXPORT_MALFORMED``, naming it) ``path``, a file of the feature output, unless
    ``digest``, the SHA-256 of its bytes as read, is the one ``run_manifest.json`` records
    (owner decision of 2 December 2026, B7 Q7); called before any value of the file is read."""
    name = PurePosixPath(*path.relative_to(output.path).parts).as_posix()
    recorded = output.digests.get(name)
    if recorded is None:
        raise _refused(
            EXPORT_MALFORMED,
            f"{path}: {MANIFEST_FILE} records no SHA-256 for {name}, so it cannot be verified; "
            "write the run again with MorphoFeature",
        )
    if digest != recorded:
        raise _refused(
            EXPORT_MALFORMED,
            f"{path}: its SHA-256 is not the one {MANIFEST_FILE} records for {name}: the file "
            "changed after MorphoFeature wrote it. Write the run again with MorphoFeature",
        )


def verified_read(
    output: FeatureOutput, path: Path, what: str, parse: Callable[[IO[bytes]], _Parsed]
) -> tuple[_Parsed, str]:
    """``parse`` of the bytes of ``path`` once ``verified``, and their SHA-256: the file is
    read once (``snapshot``), so the bytes verified, parsed and recorded are the same (Spec ADR
    0007 T9; review bn B1). A file not there is ``EXPORT_MISSING``; one that cannot be read,
    changed while read or cannot be parsed, ``EXPORT_MALFORMED``; ``parse``'s own refusals
    (``DescriptionRefused``) keep their codes."""
    try:
        with snapshot(path) as (digest, handle):
            verified(output, path, digest)
            return parse(handle), digest
    except DescriptionRefused:
        raise
    except FileNotFoundError as error:
        message = f"{path}: the {what} coverage.json names is not there"
        raise _refused(EXPORT_MISSING, message) from error
    except ChangedWhileRead as error:
        message = (
            f"{error}: the {what} cannot be verified. Read the feature output once it is complete"
        )
        raise _refused(EXPORT_MALFORMED, message) from error
    except (OSError, ValueError, ImportError) as error:
        raise _refused(EXPORT_MALFORMED, f"{path}: the {what} cannot be read ({error})") from error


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
    """The exported ``object_set`` of ``output``, its ``coverage.json`` verified and checked
    (see the module); no table is read yet."""
    if object_set not in output.sets:
        raise _refused(EXPORT_MISSING, f"{output.path} exports no object set {object_set!r}")
    folder = output.path / COVERAGE_DIR / object_set
    path = folder / COVERAGE_FILE
    text, digest = verified_read(output, path, COVERAGE_FILE, lambda h: h.read().decode("utf-8"))
    coverage = coverage_from_text(text, path)
    record = json.loads(text)
    _checked_record(record, path)
    return ExportedSet(output, object_set, folder, record, coverage, digest)


@dataclass(frozen=True)
class ExportTables:
    """The tables of one exported set: the observation and FOV tables, the feature tables
    (``Tables``: name -> table, path, tag) and the SHA-256 of every file read, by its path
    relative to the feature output."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    tables: Tables
    digests: Mapping[str, str]


def _read(
    exported: ExportedSet, name: str, what: str, key: tuple[str, ...]
) -> tuple[pd.DataFrame, str]:
    """One table of the set, verified and read from the same bytes (identity columns of a CSV
    as text), its key checked; and its SHA-256."""
    path = exported.folder / name
    if not path.is_file():
        raise _refused(EXPORT_MISSING, f"{path}: the {what} coverage.json names is not there")
    parquet = exported.record["table_format"] == "parquet"

    def parse(handle: IO[bytes]) -> pd.DataFrame:
        if parquet:
            return pd.read_parquet(handle)
        # the one reader of every entry route (decision 33): only an empty identity cell missing
        return read_delimited(handle, text=TEXT_IDENTITY, where=f"{path}: the {what}")

    table, digest = verified_read(exported.output, path, what, parse)
    missing = [c for c in key if c not in table.columns]
    if missing:
        message = f"{path}: the {what} has no identity column {missing} that coverage.json names"
        raise _refused(EXPORT_MALFORMED, message)
    return table, digest


def read_tables(exported: ExportedSet) -> ExportTables:
    """Every table of the set, read and its identity columns checked (see the module)."""
    fmt = exported.record["table_format"]
    identity = tuple(exported.record["identity_columns"])
    names = {"objects": f"objects.{fmt}", "fovs": f"fovs.{fmt}"}
    base = f"{COVERAGE_DIR}/{exported.object_set}"
    digests = {f"{base}/{COVERAGE_FILE}": exported.coverage_sha256}
    objects, digests[f"{base}/{names['objects']}"] = _read(
        exported, names["objects"], "observation table", identity
    )
    fovs, digests[f"{base}/{names['fovs']}"] = _read(exported, names["fovs"], "FOV table", FOV_KEY)
    tables: Tables = {}
    for name, entry in exported.record["tables"].items():
        table, digests[f"{base}/{entry['file']}"] = _read(
            exported, entry["file"], f"feature table {name!r}", identity
        )
        tables[name] = (table, entry["file"], entry["tag"])
    return ExportTables(objects, fovs, tables, dict(sorted(digests.items())))
