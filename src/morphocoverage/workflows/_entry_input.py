"""The entry's two inputs (MorphoBricks-Spec ADR 0007, amendment of 5 December 2026, T1, T9,
T10): a feature output or a feature table, decided by what the path is.

A folder holding ``coverage/<object set>/coverage.json`` is a **feature output** (read by
``_entry_export``, unchanged); a file is a **feature table** (read by ``table_input``). No file's
content is read to decide, and anything else is ``coverage_input_missing``, naming both kinds.
Each input refuses the settings of the other (``ENTRY_SETTING_INVALID``): the table's keys with a
feature output, whose tables are read as exported; ``entry.object_set`` with a table, which is
one object set.

A feature table's part of the run record (T9): its identity is the SHA-256 of each file read
(``run_folder.tables``, by role), with the table's settings among the recorded settings;
``plane_histograms`` is empty, and ``input_kind`` is ``"feature_table"``. A table has no
producer manifest, so no digest is verified against one; its path and files are information
(``source``). The report says what the table could not give (T5, T7): fields without
observations, when the FOV table was rebuilt, and the feature columns with no value.

A table that lies in the output of a program that measured images, as that output's own record
lists it, brings what preprocessing found (``table_findings``): the same file, reader and box as
a feature output's (``_before_compare``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from morphobricks_preprocessing import ENTRY_FILENAME

from .._described_shape import INPUT_MISSING, DescriptionRefused
from .._observation_units import unit_words
from .._single_values import rows_are_units, single_values
from .._wording import listing
from ..settings import ENTRY
from ._before_compare import NOT_PASSED_ON, Findings, findings_of
from ._entry_export import (
    COVERAGE_DIR,
    FINDINGS_FILE,
    FeatureOutput,
    _producer_record,
    exported_sets,
    open_feature_output,
)
from ._snapshot import snapshot
from .answers import limits
from .answers.words import Words
from .table_input import OBSERVATIONS, SHOWN_COLUMNS, TABLE_ABSENT, LoadedTable

FEATURE_TABLE = "feature_table"
# The settings of a feature table, refused with a feature output (T1).
OUTPUT_ABSENT = MappingProxyType(
    {
        f"{ENTRY}.{key}": (
            "a feature table's setting; a feature output's tables are read as exported"
        )
        for key in ("format", "fovs", "columns", "group_cols", "select")
    }
)
TABLE_ABSENT_SETTINGS = MappingProxyType(TABLE_ABSENT)
REBUILT_NOTE = (
    "The FOV table was rebuilt from the observations (no entry.fovs was given): fields without "
    "observations cannot be counted, so the effort is undercounted and every sampling answer "
    "is optimistic. Name the acquisition's FOV table with entry.fovs."
)


@dataclass(frozen=True)
class FeatureTable:
    """A feature table given to the entry: its file's ``path``."""

    path: Path


def open_input(path: Path) -> FeatureOutput | FeatureTable:
    """The input at ``path`` by what it is (see the module), or ``coverage_input_missing``."""
    if path.is_dir() and exported_sets(path):
        return open_feature_output(path)
    if path.is_file():
        return FeatureTable(path.resolve())
    what = "a folder without an export" if path.is_dir() else "not there"
    raise DescriptionRefused(
        INPUT_MISSING,
        f"{path} is neither a feature output nor a feature table ({what}). Give a feature "
        f"output, a folder holding {COVERAGE_DIR}/<object set>/coverage.json (MorphoFeature's "
        "run folder with its MorphoCoverage export), or a feature table, one file of "
        "observations (.csv, .tsv, .tab or .parquet); a preprocessing run folder is neither",
    )


def table_parts(table: FeatureTable, loaded: LoadedTable) -> tuple[dict, dict, Findings]:
    """The record's ``run_folder`` and ``source`` parts of a feature table (see the module), and
    its ``table_findings``, whose file is among those read."""
    findings, digest = table_findings(table, loaded)
    run_folder = {
        "path": str(table.path),
        "input_kind": FEATURE_TABLE,
        "tables": dict(sorted((loaded.digests | digest).items())),
        "fovs_from_observations": loaded.fovs_from_observations,
        "dropped_feature_columns": list(loaded.dropped),
        "plane_histograms": {},
    }
    source = {
        "input_kind": FEATURE_TABLE,
        "path": str(table.path),
        "files": dict(sorted(loaded.files.items())),
        "provenance": "the user's: a feature table has no producer manifest to verify against",
    }
    return run_folder, source, findings


def table_findings(table: FeatureTable, loaded: LoadedTable) -> tuple[Findings, dict[str, str]]:
    """What preprocessing found in the images of ``table``, and the digest of the file read, by
    its name. The file counts when the record beside the table, or one folder above (tables kept
    in a folder of their own), lists both, with these digests; else the findings are not known,
    with why, and nothing is refused (a table needs no producer)."""
    near = table.path.parents[:2]
    folder = next((place for place in near if (place / ENTRY_FILENAME).is_file()), near[0])
    record = _producer_record(folder)
    name = table.path.relative_to(folder).as_posix()
    own = record.outputs.get(name) == loaded.digests[OBSERVATIONS]
    if record.findings_sha256 is None or not own:
        return NOT_PASSED_ON, {}
    from morphobricks_preprocessing import parse_findings

    try:
        with snapshot(folder / FINDINGS_FILE) as (digest, handle):
            _, found = parse_findings(handle.read())
        why = "" if digest == record.findings_sha256 else "is not the one its record lists"
    except FileNotFoundError:  # fallback: said as not known
        why = "is no longer there"
    except (OSError, ValueError) as error:  # fallback: said as not known, never as nothing found
        reason = getattr(error, "strerror", None) or str(error)  # its name, never the whole path
        why = f"cannot be read ({reason.replace(str(folder / FINDINGS_FILE), FINDINGS_FILE)})"
    if why:
        said = f"the {FINDINGS_FILE} of the table's output {why}"
        return Findings((), (), unknown=said), {}
    return findings_of(found, record.run_folder), {FINDINGS_FILE: digest}


def table_notes(loaded: LoadedTable, unit: str | None) -> tuple[str, ...]:
    """What the report says the table could not give (T5, T7), first; ``unit``: what one row
    is."""
    notes = []
    if loaded.fovs_from_observations:
        rows = rows_are_units(loaded.objects)
        notes.append(Words(*unit_words(unit))(limits.TEXT.input["rows"]) if rows else REBUILT_NOTE)
        if rows and not single_values(loaded.objects, unit):  # no blot
            notes[0] += f" {limits.TEXT.input['name fields']}"
    if loaded.dropped:
        notes.append(
            "Feature columns that hold no value in any row were dropped: "
            f"{', '.join(loaded.dropped)}."
        )
    if loaded.unused:
        notes.append(
            limits.TEXT.input["unused"].format(names=listing(loaded.unused, SHOWN_COLUMNS))
        )
    return tuple(notes)
