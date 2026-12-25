"""The live folder's files: ``write_fov`` writes a field, ``ManifestReader`` reads the manifest.

Private to ``workflows.live``, which re-exports ``write_fov`` and the names
below; the folder layout is described there.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .._wording import count

MANIFEST = "fovs.csv"
OBJECTS_DIR = "objects"
OBJECTS_FILE = "objects_file"


def write_fov(
    folder: str | Path,
    objects: pd.DataFrame,
    fov_metadata: Mapping[str, Any],
    *,
    name: str | None = None,
    suffix: str = ".csv",
) -> Path:
    """Add one completed field to a live folder: its object file, then its manifest line.

    ``name`` is the object file's stem (default: the field's position in the
    manifest, ``fov_000001``). The manifest's columns are fixed by its first
    line; a later field with other metadata keys raises, and so does a manifest with a cut
    record (a write that was stopped), before any file is written. Returns the object
    file's path (written even when ``objects`` is empty: with its header, or as
    an empty file when it has no columns either).
    """
    folder = Path(folder)
    (folder / OBJECTS_DIR).mkdir(parents=True, exist_ok=True)
    manifest = folder / MANIFEST
    metadata = {str(k): v for k, v in fov_metadata.items()}
    if OBJECTS_FILE in metadata:
        raise ValueError(f"{OBJECTS_FILE!r} is written by write_fov; do not pass it")
    records = _sound_records(manifest)
    header = records[0] if records else None
    stem = name if name is not None else f"fov_{max(len(records), 1):06d}"
    relative = f"{OBJECTS_DIR}/{stem}{suffix}"
    target = folder / relative
    row = {**metadata, OBJECTS_FILE: relative}
    new_manifest = header is None  # absent, or an empty file: the header comes first
    if header is None:
        header = list(row)
    elif set(header) != set(row):
        # Checked before the object file is written, so a corrected retry finds no orphan.
        raise ValueError(f"manifest columns are {header}; this field has {list(row)}")
    if target.exists():
        raise FileExistsError(f"{target} exists; every field needs its own object file")
    temporary = target.with_name(f".{target.name}.tmp")
    if objects.shape[1] == 0:
        temporary.write_bytes(b"")  # a field without objects: an empty file, read as zero rows
    elif suffix in (".csv", ".csv.gz"):
        objects.to_csv(
            temporary,
            index=False,
            compression="gzip" if suffix.endswith(".gz") else None,
            lineterminator="\n",
        )
    elif suffix == ".parquet":
        objects.to_parquet(temporary, index=False)
    else:
        raise ValueError("suffix must be .csv, .csv.gz or .parquet")
    os.replace(temporary, target)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=header, lineterminator="\n")
    if new_manifest:
        writer.writeheader()
    writer.writerow(row)
    with open(manifest, "a", newline="", encoding="utf-8") as handle:  # as the reader reads it
        handle.write(buffer.getvalue())
        handle.flush()
        os.fsync(handle.fileno())
    return target


def _records(data: bytes, *, say_open: bool = True) -> list[tuple[list[str], bytes]]:
    """The complete records of a manifest (or of its unread end), each with its raw bytes.

    A quoted value may hold a line break, as ``write_fov`` writes a note of two lines, so a
    record may take several lines (#466). A record still being written waits: its last line is
    not terminated, or its quoted value is not closed yet (said in a warning, since a quote
    left open for good would hold back every field after it; not with ``say_open=False``, for
    ``write_fov``, which refuses it with what to do)."""
    lines = [line + b"\n" for line in data.split(b"\n")[:-1]]
    # The empty line at the end is read as a record of its own, or into the one left open.
    reader = csv.reader([*(line.decode("utf-8") for line in lines), "\n"])
    records, start = [], 0
    for fields in reader:
        if reader.line_num > len(lines):
            break
        records.append((fields, b"".join(lines[start : reader.line_num])))
        start = reader.line_num
    if start < len(lines) and say_open:
        warnings.warn(
            f"{MANIFEST}: a quoted value is not closed in {lines[start].decode('utf-8')!r}; this "
            "field and every line after it wait until it is",
            UserWarning,
            stacklevel=2,
        )
    return records


def _sound_records(manifest: Path) -> list[list[str]]:
    """The fields of each record, its header first (none without a file); a ``ValueError`` when
    one was cut, so that a new field is never written after it."""
    records, unfinished = _written(manifest)
    if not records and unfinished:
        raise ValueError(f"{manifest} has no complete header line; fix or remove it")
    if unfinished:
        raise ValueError(
            f"{manifest} ends in a record that is not complete, {unfinished!r}: a new field "
            "written after it would be read as part of it and lost. Complete that line (a value "
            "for every column of the header, its quote closed, a line break at the end) or "
            "remove it, then write the field again; nothing was written"
        )
    for fields in records[1:]:
        _refuse_uneven(manifest, records[0], fields)
    return records


def _refuse_uneven(manifest: Path, header: Sequence[str], fields: Sequence[str]) -> None:
    """Refuse (``ValueError``) a record with another number of values than the header (a write
    that was stopped, its line then ended); a blank line is no record."""
    if fields and len(fields) != len(header):
        raise ValueError(
            f"{manifest} has a record of {count(len(fields), 'value')}, {list(fields)}, under a "
            f"header of {count(len(header), 'column')}, {list(header)}: a write was probably "
            "stopped there. Complete that line or remove it; no field is read from it, nor "
            "written after it, until then"
        )


def _written(manifest: Path) -> tuple[list[list[str]], str]:
    """The fields of each complete record in the file, its header first, and the text after
    them (a record cut short; empty for a sound file); nothing without a file."""
    data = manifest.read_bytes() if manifest.exists() else b""
    records = _records(data, say_open=False)
    end = sum(len(raw) for _, raw in records)
    return [fields for fields, _ in records], data[end:].decode("utf-8", errors="replace")


def fields_listed(folder: Path) -> int:
    """How many fields the manifest of ``folder`` lists now, read by a session or not."""
    records, _ = _written(folder / MANIFEST)
    return len({tuple(fields) for fields in records[1:] if fields})


def value_kind(values: pd.Series) -> str:
    """``number``, ``text`` or ``other``: what the non-missing values of a key column are."""
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind in ("integer", "floating", "mixed-integer-float", "decimal"):
        return "number"
    return "text" if kind == "string" else "other"


def read_coordinates(typed: Mapping[str, Any], stage_cols: Sequence[str]) -> dict[str, float]:
    """The stage columns the manifest holds as text, read once as numbers (the analyses refuse
    text coordinates, so the folder converts the declared ones here); a ``ValueError`` names
    the column and the text that is not a number."""
    found: dict[str, float] = {}
    for column in stage_cols:
        text = typed.get(column)
        if not isinstance(text, str):
            continue
        try:
            found[column] = float(text)
        except ValueError:
            raise ValueError(
                f"{MANIFEST}: stage column {column!r} holds {text!r}, which is not a number"
            ) from None
    return found


def object_file(folder: Path, entry: str, line: int, *, outside: bool = False) -> Path:
    """The object file a manifest line names, refused before it is read when it is not inside
    ``folder`` (#360): the contract is a path relative to the watched folder, so an absolute
    path, a ``..`` that leaves it or a symbolic link resolving outside it would feed another
    run's field into this acquisition. ``outside=True`` (``LiveFolder(outside_files=True)``)
    is the explicit opt-in of an acquisition that writes such paths on purpose. A file that
    does not exist raises too (an empty field has an empty entry or an empty file)."""
    path = folder / entry
    inside = folder.resolve()
    target = path.resolve()
    if not outside and (Path(entry).is_absolute() or not target.is_relative_to(inside)):
        raise ValueError(
            f"{MANIFEST} line {line} names the object file {entry!r}, which is not inside the "
            f"watched folder {folder} (it resolves to {target}); the manifest's objects_file is "
            "a path relative to that folder (write_fov writes them so). Move the file into the "
            "folder, or pass LiveFolder(..., outside_files=True) if the acquisition writes "
            "such paths on purpose"
        )
    if not path.exists():
        raise FileNotFoundError(
            f"the manifest names {path}, which does not exist; an empty field has an "
            f"empty {OBJECTS_FILE!r} entry or an empty file"
        )
    return path


def manifest_text(
    objects: pd.DataFrame, metadata: Mapping[str, Any], row: Mapping[str, str]
) -> pd.DataFrame:
    """``objects`` with each metadata column the manifest gives as text (``metadata``, its
    typed values; ``row``, its manifest line) and the object file repeats, as text, to compare
    with the manifest's. A missing cell there is refused (``ValueError``): an empty identity is
    neither the manifest's value nor the name "nan" or "None" (review bu B2; before,
    ``astype(str)`` made it "nan")."""
    for key, value in metadata.items():
        if key not in objects.columns or not isinstance(value, str):
            continue
        missing = int(objects[key].isna().sum())
        if missing:
            raise ValueError(
                f"the object file {row.get(OBJECTS_FILE)!r} leaves {key!r} empty in {missing} "
                f"of its {len(objects)} rows, which {MANIFEST} gives as {row.get(key)!r}; fill "
                "the column or leave it out (the manifest's value is then used): "
                "MorphoCoverage never reads an empty identity as a name"
            )
        objects[key] = objects[key].map(str).astype(object)
    return objects


class ManifestReader:
    """The lines of a live folder's manifest, each read once, in order.

    ``new_rows`` reads the whole manifest and checks that its first bytes are
    the ones already read (their hash is kept): a manifest that shrank, or was
    rewritten or replaced (an acquisition restarted in the same folder), raises
    instead of silently skipping fields or parsing the middle of a line. A line
    counts as read only once ``accept`` or ``skip`` moves past it, so a field
    that raises is read again on the next call.
    """

    def __init__(self, folder: Path) -> None:
        self.path = folder / MANIFEST
        self.offset = 0
        self.lines = 0  # lines read so far, the header included
        self._header: list[str] | None = None
        self._read_hash = hashlib.sha256()
        self._accepted: dict[tuple[str, ...], int] = {}  # each accepted line: its number
        self._by_metadata: dict[tuple[str, ...], int] = {}  # the same, without the file

    def new_rows(self) -> list[tuple[dict[str, str], bytes]]:
        """The complete records after the part read, with their raw bytes (a blank line: ``{}``)."""
        if not self.path.exists():
            if self.offset:
                raise ValueError(self._changed("was removed"))
            return []
        with open(self.path, "rb") as handle:
            data = handle.read()
        if len(data) < self.offset:
            raise ValueError(self._changed("is shorter than the part already read"))
        if hashlib.sha256(data[: self.offset]).digest() != self._read_hash.digest():
            raise ValueError(self._changed("no longer starts with the lines already read"))
        rows = []
        for fields, raw in _records(data[self.offset :]):
            if self._header is None:
                if OBJECTS_FILE not in fields:
                    raise ValueError(f"{self.path} has no {OBJECTS_FILE!r} column")
                self._header = fields
                self.skip(raw)
                continue
            _refuse_uneven(self.path, self._header, fields)
            rows.append((dict(zip(self._header, fields, strict=True)) if fields else {}, raw))
        return rows

    def repeat_of(self, row: Mapping[str, str]) -> int | None:
        """The accepted line that ``row`` repeats exactly, if any."""
        return self._accepted.get(tuple(row.values()))

    def same_field_as(self, row: Mapping[str, str]) -> int | None:
        """The accepted line with the same metadata as ``row`` (another object file), if any."""
        return self._by_metadata.get(_metadata_text(row))

    def accept(self, row: Mapping[str, str], raw: bytes) -> None:
        """Move past a line whose field the session accepted."""
        line = self.lines + 1  # the first of the lines it takes
        self.skip(raw)
        self._accepted[tuple(row.values())] = line
        self._by_metadata[_metadata_text(row)] = line

    def skip(self, raw: bytes) -> None:
        """Move past a line without adding a field (the header, a blank or repeated line)."""
        self.offset += len(raw)
        self._read_hash.update(raw)
        self.lines += raw.count(b"\n")

    def _changed(self, how: str) -> str:
        fields = count(len(self._accepted), "field")
        return (
            f"{self.path} {how}: it was rewritten, truncated or replaced after {fields} were "
            f"read from it (its first {self.offset} bytes). The fields read stay in the "
            "session, and no field of the new manifest is added. If the acquisition restarted, "
            "write it to a new folder, or start a new session and LiveFolder on this one."
        )


def _metadata_text(row: Mapping[str, str]) -> tuple[str, ...]:
    """A manifest line's metadata as written, without its object file."""
    return tuple(value for key, value in row.items() if key != OBJECTS_FILE)
