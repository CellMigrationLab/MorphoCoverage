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
- an ``applicability`` table the analysis cannot read, or counts of what was not measured in
  another shape: ``EXPORT_MALFORMED`` (``_entry_measured``; #603);
- an exported set's ``coverage.json`` without ``table_format``, ``identity_columns`` or
  ``tables`` as MorphoFeature writes them, or a table that cannot be read or lacks an identity
  column: ``EXPORT_MALFORMED``.

The digests of every file read are the input's identity in the run record; the feature output's
own ``morphobricks_entry.json`` identity, when it has one, is information (``source``). That
record is optional and has three states (``ProducerRecord``): absent (``source`` gives its
identity as None), valid (its identity) and invalid, unreadable or malformed (its identity None
and the reason in ``feature_output_record_invalid``). An invalid one is recorded, not refused:
it is information only, outside the identity, and the Spec requires no producer record; the
report says so first and a run or check warns of it (``FeatureOutput.notes``).

One generation (review bq B3): ``run_manifest.json`` and ``morphobricks_entry.json`` are read
from one snapshot each when the output is opened (``FeatureOutput.generation``), each set's
``coverage.json`` once (``FeatureOutput.exported``: the settings and the run read the same), and
once every table is read ``same_generation`` refuses (``EXPORT_MALFORMED``) an output whose
manifest, producer record or ``coverage.json`` are no longer those bytes. What is guaranteed is
that every digest is the digest of the bytes parsed; a change is detected on a best-effort
basis (``_entry_record.snapshot``): the files are read one by one, not as one atomic snapshot,
and not every transient change can be seen, so the feature output must be complete and must not
change while the entry runs. A file not there when it is opened is ``EXPORT_MISSING``; one
changed or removed once opened, ``EXPORT_MALFORMED``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import IO, Any, TypeVar

import pandas as pd
from morphobricks_preprocessing import ENTRY_FILENAME

from .._described_shape import EXPORT_MALFORMED, EXPORT_MISSING, DescriptionRefused
from .._wording import count
from ..applicability import measured_only
from ..described import COVERAGE_FILE, CoverageRecord, coverage_from_text
from ..feature_tables import EXPLAINABLE_TAG
from ._before_compare import NOT_PASSED_ON, Findings, findings_of
from ._entry_measured import (
    ROWS,
    checked_rows,
    failed_note,
    malformed_keys,
    observations_note,
    removed_features,
    specks_note,
    values_note,
    without_field,
)
from ._guided_tables import TEXT_IDENTITY, Tables
from ._no_measurement import left_out_words, no_biology
from ._snapshot import ChangedWhileRead, snapshot
from ._table_read import read_delimited

# preprocessing's findings, passed on in the feature output (``_before_compare``).
FINDINGS_FILE = "report_findings.json"
COVERAGE_DIR = "coverage"
MANIFEST_FILE = "run_manifest.json"
FOV_KEY = ("condition", "biological_repeat", "technical_repeat", "position_id")
TABLE_FORMATS = ("csv", "parquet")
_TAGS = ("explainable", "non-explainable")
_Parsed = TypeVar("_Parsed")


@dataclass(frozen=True)
class ProducerRecord:
    """The feature output's own ``morphobricks_entry.json``, optional and information only
    (Spec ADR 0007 A9), in one of three states: absent (``identity``, ``problem`` and
    ``sha256`` None), invalid (``problem`` the reason: it cannot be read, is not JSON, or has
    no ``identity``; ``sha256`` the digest of its bytes when they could be read) or valid
    (``identity`` and ``sha256``). ``run_folder`` is the preprocessing run it names, and
    ``outputs`` the digest it lists for each file of the output, by its path in it, that run's
    findings among them when they are passed on (``findings_sha256``). ``failed`` are the images
    that could not be measured, as it lists them (``execution.failed_images``, ADR 0007 A6:
    paths in the experiment folder)."""

    identity: str | None = None
    problem: str | None = None
    sha256: str | None = None
    run_folder: str | None = None
    outputs: Mapping[str, str] = field(default_factory=dict)
    failed: tuple[str, ...] = ()

    @property
    def findings_sha256(self) -> str | None:
        """The digest listed for preprocessing's findings (``_before_compare``), if any."""
        return self.outputs.get(FINDINGS_FILE)

    @property
    def observed(self) -> str:
        """What a generation check compares (``same_generation``): the digest of the bytes
        read, else ``"absent"`` or ``"unreadable"``, so a record that appears, disappears or
        becomes unreadable between two reads is a change, never ``None`` equal to ``None``.
        Two unreadable reads compare equal: nothing more about them can be known."""
        if self.sha256 is not None:
            return self.sha256
        return "unreadable" if self.problem is not None else "absent"


@dataclass(frozen=True)
class FeatureOutput:
    """A feature output: its ``path``, the object ``sets`` with a ``coverage.json``, its own
    entry ``identity`` (None when it wrote no record, or an invalid one: ``producer``) and the
    SHA-256 its ``run_manifest.json`` records for each file (``digests``, by the path relative
    to ``path``; a file without one is absent). ``generation`` is the SHA-256 of the bytes of
    ``run_manifest.json`` and of ``morphobricks_entry.json`` (None when absent or unreadable)
    as they were read, one snapshot each (review bq B3); ``same_generation`` checks them again
    once every table is read. ``exported`` keeps each set read (``read_set``), so its
    ``coverage.json`` is read once for the settings and the run (bq C1)."""

    path: Path
    sets: tuple[str, ...]
    identity: str | None
    digests: Mapping[str, str]
    generation: tuple[str, str] = ("", "absent")
    producer: ProducerRecord = ProducerRecord()
    exported: dict[str, ExportedSet] = field(default_factory=dict, compare=False, repr=False)

    @property
    def source(self) -> dict[str, str | None]:
        """The run record's ``source`` (information only, Spec ADR 0007 A9): the producer
        record's ``identity``, None when there is none; when one is there but invalid,
        ``feature_output_record_invalid`` gives the reason, so an absent record (the identity
        None alone) is told from a broken one."""
        found: dict[str, str | None] = {"feature_output_identity": self.identity}
        if self.producer.problem is not None:
            found["feature_output_record_invalid"] = self.producer.problem
        return found

    @property
    def notes(self) -> tuple[str, ...]:
        """What the report says first and a run or check warns of: an invalid producer record
        (owner, 2026-12-23), without the paths its reason may hold (the run record keeps the
        whole reason); nothing when it is absent or valid."""
        if self.producer.problem is None:
            return ()
        why = self.producer.problem.split(" (", 1)[0]
        note = (
            f"The features' own run record ({ENTRY_FILENAME}) cannot be used: {why}. The analysis "
            "does not read it, so no result changes; the link to the run that made the features "
            "is missing, and it is unknown whether any image failed when they were measured."
        )
        return (note,)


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
    def units(self) -> dict[str, str]:
        """Each feature column's unit, as ``coverage.json`` records it (``um^2``)."""
        tables = self.record["tables"].values()
        return {column: str(unit) for entry in tables for column, unit in entry["units"].items()}

    @property
    def models(self) -> dict[str, str]:
        """The model of each table that is a version of one (``model`` in ``coverage.json``: a run
        that measured one model with several settings)."""
        tables = self.record["tables"].items()
        return {name: str(entry["model"]) for name, entry in tables if entry.get("model")}

    @property
    def explainable_columns(self) -> tuple[str, ...]:
        """The feature columns ``entry.features`` can name: those of the explainable tables."""
        tables = [t for t in self.record["tables"].values() if t["tag"] == EXPLAINABLE_TAG]
        return tuple(column for entry in tables for column in entry["units"])

    @property
    def measurements(self) -> tuple[str, ...]:
        """What ``entry.features = "all"`` names: the explainable columns but the positions and
        identifiers (``no_biology``; owner, 2026-12-25)."""
        return tuple(c for c in self.explainable_columns if not no_biology(c))

    def every_feature(self, readout: object) -> list[str]:
        """The names ``entry.features = "all"`` stands for: the ``measurements``, and the readout
        the user names, a position too."""
        chosen = {*self.measurements, *([readout] if isinstance(readout, str) else [])}
        return [c for c in self.explainable_columns if c in chosen]

    def taken_whole(self, features: Sequence[str], dropped: Sequence[str]) -> tuple[str, ...]:
        """``features`` when they hold every one of the ``measurements`` but the ``dropped``
        ones, by ``"all"`` or typed; else none: the user named them one by one."""
        every = set(self.measurements) - set(dropped)
        return tuple(features) if every <= set(features) else ()

    def failed_note(self, fovs: pd.DataFrame) -> tuple[str, ...]:
        """What the report says of the images that failed and are no field of ``fovs``, the set's
        own FOV table (``_entry_measured``)."""
        images = without_field(self.output.producer.failed, fovs)
        return failed_note(images, self.coverage.experiment)

    def not_tested_note(self, whole: Sequence[str], dropped: Sequence[str]) -> tuple[str, ...]:
        """What the report says of the columns left out of the features taken ``whole``."""
        left = [c for c in self.explainable_columns if c not in {*whole, *dropped}]
        if not whole or not left:
            return ()
        are = "are" if len(left) > 1 else "is"
        note = (
            f"{count(len(left), 'column')} of the feature output {are} not tested, "
            f"{left_out_words(left)}. To test one, give features as a list that names it."
        )
        return (note,)

    @property
    def observation_unit(self) -> str | None:
        """The unit the feature providers agree on, as ``coverage.json`` records it."""
        return self.record.get("observation_unit")


def _refused(code: str, message: str) -> DescriptionRefused:
    return DescriptionRefused(code, message)


def _snapshot_text(path: Path) -> tuple[str, str]:
    """The text of ``path`` and the SHA-256 of its bytes, from one ``snapshot``."""
    with snapshot(path) as (digest, handle):
        return handle.read().decode("utf-8"), digest


def _producer_record(path: Path) -> ProducerRecord:
    """The feature output's own record (``ProducerRecord``), read from one ``snapshot``. It is
    information only, so an unreadable or malformed one is not refused: it is told from an
    absent one, and its reason recorded (``source.feature_output_record_invalid``), with the
    digest of its bytes whenever they were read (text that is not UTF-8 too). A record that
    changed while it was read is no invalid record: it is refused as another generation of
    the output (``EXPORT_MALFORMED``), as ``same_generation`` refuses one."""
    record_path = path / ENTRY_FILENAME
    try:
        with snapshot(record_path) as (digest, handle):
            data = handle.read()
    except FileNotFoundError:  # fallback: an optional record; absent is stated as absent
        return ProducerRecord()
    except ChangedWhileRead as error:
        raise _changed(path, [ENTRY_FILENAME]) from error
    except OSError as error:  # fallback: information only; invalid, with why
        return ProducerRecord(problem=f"it cannot be read ({error})")
    try:
        record = json.loads(data.decode("utf-8"))
    except ValueError as error:  # fallback: information only; invalid, with why
        return ProducerRecord(problem=f"it is not valid JSON ({error})", sha256=digest)
    identity = record.get("identity") if isinstance(record, dict) else None
    if not isinstance(identity, str):
        return ProducerRecord(problem="it has no identity (text)", sha256=digest)
    source, outputs = (record.get(key) for key in ("run_folder", "outputs"))
    folder = source.get("path") if isinstance(source, dict) else None
    listed = outputs if isinstance(outputs, dict) else {}
    execution = record.get("execution")
    failed = execution.get("failed_images") if isinstance(execution, dict) else None
    images = tuple(map(str, failed)) if isinstance(failed, list) else ()
    return ProducerRecord(identity, None, digest, folder, listed, images)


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
            "a feature table's included",
        )
    digests, manifest = _manifest_digests(path)
    record = _producer_record(path)
    if record.findings_sha256 is not None:  # beside the tables, listed by the record alone
        digests[FINDINGS_FILE] = record.findings_sha256
    return FeatureOutput(path, sets, record.identity, digests, (manifest, record.observed), record)


def _manifest_digests(path: Path) -> tuple[dict[str, str], str]:
    """The SHA-256 of each file MorphoFeature's ``run_manifest.json`` lists, by its path
    relative to the feature output, and the SHA-256 of the manifest's bytes read (one
    ``snapshot``); ``EXPORT_MALFORMED`` without a readable manifest, or one that changed while
    it was read."""
    manifest = path / MANIFEST_FILE
    try:
        text, digest = _snapshot_text(manifest)
        found = json.loads(text)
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
    }, digest


def same_generation(exported: ExportedSet) -> None:
    """Refuse (``EXPORT_MALFORMED``) a feature output whose ``run_manifest.json``,
    ``morphobricks_entry.json`` or the set's ``coverage.json`` are not the bytes read when it
    was opened (review bq B3): every table was verified against that one manifest, so a
    manifest or producer record rewritten meanwhile is another generation of the output."""
    output = exported.output
    manifest = _manifest_digests(output.path)[1]
    record = _producer_record(output.path).observed
    coverage = _snapshot_digest(exported.folder / COVERAGE_FILE)
    changed = [
        name
        for name, now, then in (
            (MANIFEST_FILE, manifest, output.generation[0]),
            (ENTRY_FILENAME, record, output.generation[1]),
            (COVERAGE_FILE, coverage, exported.coverage_sha256),
        )
        if now != then
    ]
    if changed:
        raise _changed(output.path, changed)


def _changed(path: Path, names: list[str]) -> DescriptionRefused:
    """``EXPORT_MALFORMED``: the files ``names`` of the feature output at ``path`` changed
    while it was read (another generation of the output)."""
    return _refused(
        EXPORT_MALFORMED,
        f"{path}: {', '.join(names)} changed while the feature output was read; "
        "read it once MorphoFeature has finished writing it",
    )


def _snapshot_digest(path: Path) -> str | None:
    """The SHA-256 of ``path``'s bytes (one ``snapshot``), None when it cannot be read."""
    try:
        return _snapshot_text(path)[1]
    except (OSError, ValueError):  # fallback: a file gone or changed is not the one read
        return None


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


def read_findings(output: FeatureOutput) -> tuple[Findings, dict[str, str]]:
    """preprocessing's findings the output passes on, and the digest of the file read, by its
    name (``NOT_PASSED_ON`` when its record lists none). A file that is not the one recorded, or
    not as preprocessing writes it, is refused as every file of the output is
    (``verified_read``)."""
    if FINDINGS_FILE not in output.digests:
        return NOT_PASSED_ON, {}
    from morphobricks_preprocessing import parse_findings  # from the next preprocessing on

    path, what = output.path / FINDINGS_FILE, "findings of preprocessing"
    (_, found), digest = verified_read(output, path, what, lambda h: parse_findings(h.read()))
    return findings_of(found, output.producer.run_folder), {FINDINGS_FILE: digest}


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
    problems += malformed_keys(record)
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
    if object_set in output.exported:  # read once: for the settings, then for the run
        return output.exported[object_set]
    folder = output.path / COVERAGE_DIR / object_set
    path = folder / COVERAGE_FILE
    text, digest = verified_read(output, path, COVERAGE_FILE, lambda h: h.read().decode("utf-8"))
    coverage = coverage_from_text(text, path)
    record = json.loads(text)
    _checked_record(record, path)
    exported = ExportedSet(output, object_set, folder, record, coverage, digest)
    output.exported[object_set] = exported
    return exported


@dataclass(frozen=True)
class ExportTables:
    """The tables of one exported set: the observation and FOV tables, the feature tables
    (``Tables``: name -> table, path, tag), measured values alone, and the SHA-256 of every
    file read, by its path relative to the feature output; the ``notes`` the report says first
    on what was not measured, and the feature columns ``dropped`` for having no value left
    (``_entry_measured``, #603)."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    tables: Tables
    digests: Mapping[str, str]
    notes: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()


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
    rows, name = None, f"applicability.{fmt}"
    if exported.record.get(ROWS) or (exported.folder / name).is_file():
        given, digest = _read(exported, name, "applicability table", ())
        if len(checked_rows(given, exported.record)):  # none: no other identity
            rows, digests[f"{base}/{name}"] = given, digest
    same_generation(exported)  # the manifest, the producer's record and coverage.json unchanged
    found = ExportTables(objects, fovs, tables, dict(sorted(digests.items())))
    return _measured(found, rows, exported.record)


def _measured(
    found: ExportTables, rows: pd.DataFrame | None, record: Mapping[str, Any]
) -> ExportTables:
    """``found`` with the measured values alone, and what the report says of the others."""
    notes = [observations_note(record)]
    plain = {name: table for name, (table, _, _) in found.tables.items()}
    identity = [str(c) for c in record["identity_columns"]]
    unit = record.get("observation_unit")
    specks = specks_note(plain, str(record["object_set"]), identity, unit)
    if rows is not None:
        try:
            measured = measured_only(
                found.objects,
                plain,
                rows,
                fovs=found.fovs,
                removed=removed_features(record),
            )
        except ValueError as error:
            raise _refused(EXPORT_MALFORMED, str(error)) from error
        notes.insert(0, values_note(measured, unit))
        tables = {name: (table, *found.tables[name][1:]) for name, table in measured.tables.items()}
        found = replace(found, objects=measured.objects, tables=tables, dropped=measured.dropped)
    return replace(found, notes=tuple(note for note in (specks, *notes) if note))
