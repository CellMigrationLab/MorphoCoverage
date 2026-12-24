"""One file read once: its SHA-256 and a handle on those very bytes (Spec ADR 0007 T9).

What the entry reads (a feature output's ``coverage.json`` and tables, a feature table), what the
guided session checksums and what a live folder's object files hold are each read through
``snapshot``, so that what is parsed is what is hashed, and only a regular file is read. Moved
here from ``_entry_record`` when the record itself came from preprocessing (owner decision D5 of
21 December 2026): this is MorphoCoverage's own reader, with no preprocessing equivalent.
"""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

# A snapshot larger than this is kept in a temporary file (removed after), not in memory.
SPOOL_BYTES = 64 << 20


class ChangedWhileRead(OSError):
    """A file was replaced, edited or removed while ``snapshot`` read it."""


# On Windows ``st_ctime`` is documented as the creation time, which proves nothing about a change,
# and a recent Python (seen with 3.13 and 3.14) gives different ones for the path (``os.stat``) and
# for the same file, unchanged, once open (``os.fstat``): it is left out of the stamp there.
_WINDOWS = os.name == "nt"


def _stamp(status: os.stat_result) -> tuple[int, ...]:
    """What tells a file's state: its device, inode, size and modification time, and, except on
    Windows (``_WINDOWS``), its change time. That one moves with any write or ``utime``, so a
    restored modification time is seen. A network or layered file system (NFS, SMB, an old
    overlayfs) may give the path and the open file different stamps, or cache them: a
    best-effort check, never a guarantee."""
    seen = (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns)
    return seen if _WINDOWS else (*seen, status.st_ctime_ns)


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
    file's state (device, inode, size, modification time and, except on Windows, change time:
    ``_stamp``) is taken from the path before it is opened, from the open descriptor before and
    after its bytes are read, and from the path again after; any difference, or a byte count
    other than its size, is ``ChangedWhileRead``, and so is a file removed while it was read. A
    descriptor that is not the file first seen is refused before a byte of it is read, and a
    file that grows as soon as it holds more bytes than its size (#729). On POSIX the change
    time catches a same-length edit whose modification time was restored (not on Windows, where
    it is not compared), and the inode a file replaced while it was read, as long as the
    replacement is still in place when a stamp is taken. Not every transient change is seen: a
    file replaced and put back between two stamps (the same pathname and descriptor identity
    when each stamp is taken), or a change that leaves every stamp equal (a write within one
    tick of a file system that keeps coarse times) cannot be seen by any stamp. On NFS, SMB or
    an old overlayfs, ``stat`` and ``fstat`` may differ or be cached, so a change can be missed
    there, or a file seen as changed and read again.

    Each file is one snapshot: there is no atomic snapshot of several files, so the files of
    one input are each read as they were when it was read. The inputs must be complete and
    must not change while the entry runs."""
    before = regular_file(path)
    digest = hashlib.sha256()
    size = 0
    with tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES) as spool:
        with open_regular(path) as source:
            opened = os.fstat(source.fileno())
            if _stamp(opened) != _stamp(before):  # another file by now: not read (#729)
                raise ChangedWhileRead(f"{path} changed while it was read")
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
                spool.write(block)
                size += len(block)
                if size > before.st_size:  # it grows: not read to an end it may never reach
                    raise ChangedWhileRead(f"{path} changed while it was read")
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
