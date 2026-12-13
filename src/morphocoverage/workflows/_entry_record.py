"""The run record of an entry output and its reuse-or-refuse rule (MorphoBricks-Spec ADR 0007).

MorphoCoverage writes the record schema every brick writes, ``morphobricks_entry.json``, with
its own code, since preprocessing's writer is not available to it (ADR 0007 "MorphoCoverage");
``tests/test_entry_conformance.py`` checks a written record with preprocessing's checker when
preprocessing is installed in the test environment. The record (canonical JSON, sorted keys,
UTF-8, LF; written last, so its presence marks a complete output) holds exactly the keys of
``RECORD_KEYS``:

- ``entry_version`` (1); ``brick``: the code identity (``_entry_identity``);
- ``run_folder``: the feature output read: its path (information), the object set, the SHA-256
  of its ``coverage.json`` and of every table read (the identity of the input), and
  ``plane_histograms`` empty (MorphoCoverage reads no histogram table; the key is kept because
  the shared identity rule reads it);
- ``source``: the feature output's own entry identity (information; None when it wrote no
  record); ``resolver``: empty (MorphoCoverage calls no resolver);
- ``settings``: every setting with its value, source and ``affects_values``;
- ``execution`` (worker processes, threads), ``locations`` (empty), ``outputs`` (every file
  written, with its SHA-256), ``identity`` and ``written_at`` (the one volatile field).

The ``identity`` is the SHA-256 of the canonical JSON of ``entry_version``, ``brick`` without
``uncertain``, ``run_folder`` without ``path`` and the histogram table's file digest,
``resolver`` and the settings with ``affects_values`` true: the rule of preprocessing's
``entry_record.identity_digest``, so the two checkers agree. A moved feature output with the
same tables keeps its identity.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import IO, TYPE_CHECKING

from ._entry_errors import (
    UNCERTAIN_CODE,
    UNCERTAIN_RECORD,
    entry_identity_uncertain,
    entry_output_exists,
    entry_output_incomplete,
)

if TYPE_CHECKING:
    from ..data_check import DataCheck

ENTRY_FILENAME = "morphobricks_entry.json"
ENTRY_VERSION = 1
RECORD_KEYS = (
    "brick",
    "entry_version",
    "execution",
    "identity",
    "locations",
    "outputs",
    "resolver",
    "run_folder",
    "settings",
    "source",
    "written_at",
)
_SHAPES = {
    "brick": dict,
    "run_folder": dict,
    "source": dict,
    "resolver": dict,
    "settings": dict,
    "execution": dict,
    "locations": dict,
    "outputs": dict,
    "identity": str,
    "written_at": str,
}


class EntryRecordError(ValueError):
    """A ``morphobricks_entry.json`` that is not a record of ``ENTRY_VERSION`` (the reason)."""


@dataclass(frozen=True)
class EntryResult:
    """What the entry returns (ADR 0007 "The entry contract"): the ``output`` folder, whether
    an equal output was ``reused`` (nothing computed or written), and its ``record``,
    read-only. The check of a feature table (Spec ADR 0007 T8) is ``check_table``'s
    ``DataCheck`` in ``check``, with no record (no run is planned before every setting is
    given); every other result has ``check`` None."""

    output: Path
    reused: bool
    record: Mapping[str, object]
    check: DataCheck | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "record", _frozen(self.record))


def _frozen(value: object) -> object:
    """``value`` with every mapping read-only and every list a tuple."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _frozen(v) for k, v in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_frozen(v) for v in value)
    return value


def plain(value: object) -> object:
    """``value`` as JSON data: mappings as dicts, tuples as lists."""
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    return value


def canonical_json(value: object) -> str:
    """``value`` as canonical JSON: sorted keys, UTF-8 text, compact."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _identity_data(record: Mapping) -> dict[str, object]:
    """What the identity is the digest of (the shared rule, see the module)."""
    input_part = {
        k: v for k, v in record["run_folder"].items() if k not in ("path", "plane_histograms")
    }
    input_part["plane_histograms"] = {
        k: v for k, v in record["run_folder"]["plane_histograms"].items() if k != "file_sha256"
    }
    settings = {
        key: entry["value"] for key, entry in record["settings"].items() if entry["affects_values"]
    }
    return {
        "entry_version": record["entry_version"],
        "brick": {k: v for k, v in record["brick"].items() if k != "uncertain"},
        "run_folder": input_part,
        "resolver": record["resolver"],
        "settings": settings,
    }


def identity_digest(record: Mapping) -> str:
    """The SHA-256 of the canonical JSON of the record's identity fields."""
    return hashlib.sha256(canonical_json(plain(_identity_data(record))).encode()).hexdigest()


def build_record(
    *,
    brick: Mapping[str, object],
    feature_output: Mapping[str, object],
    source: Mapping[str, object],
    settings: Mapping[str, object],
    outputs: Mapping[str, str],
    execution: Mapping[str, object],
) -> dict[str, object]:
    """A complete record, its ``identity`` computed (``outputs`` empty before computing)."""
    record = plain(
        {
            "entry_version": ENTRY_VERSION,
            "brick": brick,
            "run_folder": feature_output,
            "source": source,
            "resolver": {},
            "settings": settings,
            "execution": execution,
            "locations": {},
            "outputs": dict(sorted(outputs.items())),
            "written_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        }
    )
    record["identity"] = identity_digest(record)
    return record


def _is_sha(value: object) -> bool:
    """Whether ``value`` is a SHA-256 in lower-case hex."""
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _safe_relative(name: str) -> bool:
    """Whether ``name`` is a relative path with ``/`` that stays inside its folder."""
    parts = name.split("/")
    return bool(name) and not name.startswith("/") and "\\" not in name and ".." not in parts


def _setting_ok(entry: object) -> bool:
    """Whether a recorded setting has a value, a source and ``affects_values``."""
    return (
        isinstance(entry, dict)
        and {"value", "source", "affects_values"} <= set(entry)
        and isinstance(entry["affects_values"], bool)
    )


def _checked(data: object) -> dict:
    """``data`` as a record of ``ENTRY_VERSION``, or refused with the reason."""
    if not isinstance(data, dict):
        raise EntryRecordError("it is not a JSON object")
    if data.get("entry_version") != ENTRY_VERSION:
        raise EntryRecordError(
            f"entry version {data.get('entry_version')!r} is not {ENTRY_VERSION}"
        )
    if tuple(sorted(data)) != RECORD_KEYS:
        raise EntryRecordError(f"its keys are not {list(RECORD_KEYS)}")
    for key, kind in _SHAPES.items():
        if not isinstance(data[key], kind):
            raise EntryRecordError(f"its {key!r} is not a {kind.__name__}")
    for name, sha in data["outputs"].items():
        if not _is_sha(sha) or not _safe_relative(name):
            raise EntryRecordError(f"its output {name!r} is not a relative path with a SHA-256")
    if name := next((k for k, v in data["settings"].items() if not _setting_ok(v)), None):
        raise EntryRecordError(f"its setting {name!r} has no value, source and affects_values")
    try:
        expected = identity_digest(data)
    except (KeyError, TypeError, AttributeError) as error:
        raise EntryRecordError(f"its identity fields are incomplete ({error})") from error
    if data["identity"] != expected:
        raise EntryRecordError("its identity is not the digest of its fields")
    return data


def write_entry_record(folder: Path, record: Mapping) -> Path:
    """Write ``record`` as ``morphobricks_entry.json`` in ``folder`` (canonical, UTF-8, LF),
    checked first; never replaces an existing record. Call it last."""
    data = _checked(plain(record))
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, indent=1) + "\n"
    path = folder / ENTRY_FILENAME
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict:
    """One JSON object, a key given twice refused."""
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise EntryRecordError("a key is given twice")
    return dict(pairs)


def _no_constant(name: str) -> object:
    """``NaN`` and ``Infinity`` refused: they are not JSON."""
    raise EntryRecordError(f"it holds {name}, which is not JSON")


def check_entry_record(path: str | os.PathLike) -> dict[str, object]:
    """Read and check a ``morphobricks_entry.json``: strict JSON, every key, its identity
    (``EntryRecordError``; ``OSError`` when it cannot be read)."""
    raw = Path(path).read_bytes()
    try:
        data = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_constant=_no_constant
        )
    except UnicodeDecodeError as error:
        raise EntryRecordError("it is not UTF-8 text") from error
    except json.JSONDecodeError as error:
        raise EntryRecordError(f"it is not valid JSON ({error.msg})") from error
    return _checked(data)


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# A snapshot larger than this is kept in a temporary file (removed after), not in memory.
SPOOL_BYTES = 64 << 20


class ChangedWhileRead(OSError):
    """A file was replaced, edited or removed while ``snapshot`` read it."""


def _stamp(status: os.stat_result) -> tuple[int, ...]:
    """What tells a file's state: its device, inode, size, modification and change times. On
    POSIX the change time moves with any write or ``utime``, so a restored modification time
    is seen; on Windows ``st_ctime`` is the creation time and does not move, and a network or
    layered file system (NFS, SMB, an old overlayfs) may give the path and the open file
    different stamps, or cache them: a best-effort check, never a guarantee."""
    return (
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


def _regular(status: os.stat_result, path: Path) -> None:
    """Refuse (``OSError``) anything but a regular file: a folder, a pipe, a device."""
    if not stat.S_ISREG(status.st_mode):
        raise OSError(f"{path} is not a regular file")


def regular_file(path: Path) -> os.stat_result:
    """The state of ``path``, a regular file: anything else (a folder, a named pipe, a device,
    whose size says nothing of its content) is ``OSError``, before it is opened; ``snapshot``
    and a live folder's object files (review bu B3) check it alike."""
    status = os.stat(path)
    _regular(status, path)
    return status


# On POSIX a file is opened without waiting: a named pipe swapped in for the file between the
# ``stat`` and the ``open`` is then opened at once, and refused, instead of waiting for a
# writer. Windows has no such flag (and no named pipe in a folder): it opens as before.
_NO_WAIT = getattr(os, "O_NONBLOCK", 0)


def open_regular(path: Path) -> IO[bytes]:
    """``path`` opened for reading, the open descriptor checked a regular file (``OSError``
    otherwise) before a byte is read; everything after reads that descriptor, never the path
    again. On POSIX it is opened with ``O_NONBLOCK`` (``_NO_WAIT``), so a path replaced by a
    named pipe after its ``stat`` is refused, never left waiting; the descriptor is made
    blocking again once it is known to be a regular file."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | _NO_WAIT)
    try:
        _regular(os.fstat(descriptor), path)
        if _NO_WAIT:
            os.set_blocking(descriptor, True)
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


@contextmanager
def snapshot(path: Path) -> Iterator[tuple[str, IO[bytes]]]:
    """The bytes of ``path``, read once: their SHA-256 and a handle on those very bytes (in
    memory, or a temporary file past ``SPOOL_BYTES``, removed on exit), so that what is
    parsed is what is hashed (Spec ADR 0007 T9; review bn B1).

    What is guaranteed: the digest is the digest of the bytes parsed, always, and only a
    regular file is read: the path is checked before it is opened, and the open descriptor
    (``open_regular``: on POSIX opened without waiting, so a named pipe swapped in meanwhile is
    refused, not waited on) before a byte is read. A path that is not a regular file is
    ``OSError``; one not there when it is opened is ``FileNotFoundError`` (not there, not
    changed).

    What is detected, best effort only (review bq B3): a change while the file is read. The
    file's state (device, inode, size, modification and change times, ``_stamp``) is taken from
    the path before it is opened, from the open descriptor before and after its bytes are
    read, and from the path again after; any difference, or a byte count other than its size,
    is ``ChangedWhileRead``, and so is a file removed while it was read. On POSIX the change
    time catches a same-length edit whose modification time was restored (not on Windows,
    where ``st_ctime`` is the creation time), and the inode a file replaced while it was read,
    as long as the replacement is still in place when a stamp is taken. Not every transient
    change is seen: a file replaced and put back between two stamps (the same pathname and
    descriptor identity when each stamp is taken), or a change that leaves every stamp equal
    (a write within one tick of a file system that keeps coarse times) cannot be seen by any
    stamp. On NFS, SMB or an old overlayfs, ``stat`` and ``fstat`` may differ or be cached, so
    a change can be missed there, or a file seen as changed and read again.

    Each file is one snapshot: there is no atomic snapshot of several files, so the files of
    one input are each read as they were when it was read. The inputs must be complete and
    must not change while the entry runs."""
    before = regular_file(path)
    digest = hashlib.sha256()
    size = 0
    with tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES) as spool:
        with open_regular(path) as source:
            opened = os.fstat(source.fileno())
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
                spool.write(block)
                size += len(block)
            read = os.fstat(source.fileno())  # on the open descriptor, before it is closed
        try:
            after = os.stat(path)
        except FileNotFoundError as error:
            raise ChangedWhileRead(f"{path} was removed while it was read") from error
        stamps = {_stamp(before), _stamp(opened), _stamp(read), _stamp(after)}
        if len(stamps) > 1 or size != before.st_size:
            raise ChangedWhileRead(f"{path} changed while it was read")
        spool.seek(0)
        yield digest.hexdigest(), spool


def output_files(folder: Path) -> dict[str, str]:
    """Every file of an output folder but the record (relative path with ``/``) and its
    SHA-256; a link or anything but a regular file or folder refused (``EntryRecordError``)."""
    found: dict[str, str] = {}
    for current, folders, names in os.walk(folder, followlinks=False):
        for name in sorted(folders):
            if (Path(current) / name).is_symlink():
                raise EntryRecordError(f"it holds the link {name}")
        for name in sorted(names):
            path = Path(current) / name
            relative = path.relative_to(folder).as_posix()
            if path.is_symlink() or not path.is_file():
                raise EntryRecordError(f"it holds {relative}, which is not a regular file")
            if relative != ENTRY_FILENAME:
                found[relative] = file_sha256(path)
    return dict(sorted(found.items()))


def _differences(old: object, new: object, where: str) -> list[str]:
    """The dotted paths of the identity fields that differ, leaf by leaf."""
    if isinstance(old, dict) and isinstance(new, dict):
        found: list[str] = []
        for key in sorted(set(old) | set(new)):
            here = f"{where}.{key}" if where else str(key)
            if key not in old or key not in new:
                found.append(here)
            else:
                found += _differences(old[key], new[key], here)
        return found
    return [] if old == new else [where]


def _complete_record(folder: Path, brick: str) -> dict[str, object]:
    """The existing output's record, its every file verified, or ``ENTRY_OUTPUT_INCOMPLETE``
    (``ENTRY_IDENTITY_UNCERTAIN`` for a record of another entry version)."""
    path = folder / ENTRY_FILENAME
    if not path.is_file() or path.is_symlink():
        raise entry_output_incomplete(folder, brick, "it holds no record")
    try:
        found = check_entry_record(path)
    except EntryRecordError as error:
        if str(error).startswith("entry version"):
            raise entry_identity_uncertain(folder, str(error), UNCERTAIN_RECORD) from error
        reason = f"its record cannot be read: {error}"
        raise entry_output_incomplete(folder, brick, reason) from error
    except OSError as error:
        reason = f"its record cannot be read: {error}"
        raise entry_output_incomplete(folder, brick, reason) from error
    try:
        files = output_files(folder)
    except EntryRecordError as error:
        raise entry_output_incomplete(folder, brick, str(error)) from error
    if files != found["outputs"]:
        changed = sorted(set(files) ^ set(found["outputs"])) or sorted(
            name for name in files if files[name] != found["outputs"][name]
        )
        reason = f"{changed[0]} is not as its record lists it"
        raise entry_output_incomplete(folder, brick, reason)
    return found


def reuse_or_refuse(output: Path, record: Mapping[str, object]) -> EntryResult | None:
    """What the entry does with its output folder (RE10); never writes or deletes.

    None when the output does not exist (compute it); a reused ``EntryResult`` when it holds a
    complete output of an equal, certain identity whose every file is verified; else
    ``ENTRY_OUTPUT_INCOMPLETE``, ``ENTRY_IDENTITY_UNCERTAIN`` or ``ENTRY_OUTPUT_EXISTS``
    (each differing identity field named). ``record`` is the one this run would write.
    """
    brick = str(record["brick"]["brick_id"])
    if not output.exists():
        return None
    if record["brick"].get("uncertain"):
        reason = str(record["brick"]["uncertain"])
        raise entry_identity_uncertain(output, reason, UNCERTAIN_CODE, brick)
    found = _complete_record(output, brick)
    if found["brick"].get("uncertain"):
        reason = f"it was computed under an uncertain identity: {found['brick']['uncertain']}"
        raise entry_identity_uncertain(output, reason, UNCERTAIN_RECORD)
    if found["identity"] != identity_digest(plain(record)):
        differences = _differences(
            plain(_identity_data(found)), plain(_identity_data(plain(record))), ""
        )
        raise entry_output_exists(output, brick, differences or ["identity"])
    return EntryResult(output, True, found)


def recorded_settings(record: Mapping) -> dict[str, object]:
    """An earlier output's settings (``<section>.<key>`` -> value)."""
    return {key: entry["value"] for key, entry in record["settings"].items()}
