"""Where an entry output goes and how it is published (MorphoBricks-Spec ADR 0007 RE9,
"Publication"), as preprocessing's ``entry_publish`` does for the bricks that pin it.

The output is ``<parent>/<feature output name>__morphocoverage`` by default (RE9 applied to
MorphoCoverage's input, ADR 0007 "MorphoCoverage"; a feature table's ``<table stem>``, T10),
never a file, nor inside the feature output
or another entry output (``ENTRY_OUTPUT_PLACE``). It is computed into a staging folder in its
parent, its record written last, then moved onto its path in one rename that fails when the path
exists (``renameat2`` with ``RENAME_NOREPLACE`` on Linux; elsewhere an exclusive ``mkdir`` of the
output as a lock, then each file moved in, the record last): of concurrent runs for one output
exactly one publishes, and nothing is ever overwritten.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import tempfile
from pathlib import Path

from ._entry_errors import entry_output_place
from ._entry_record import ENTRY_FILENAME

_RENAME_NOREPLACE = 1


def default_output(feature_output: Path, brick_id: str) -> Path:
    """``<parent>/<feature output name>__<brick_id>``, a feature table's
    ``<parent>/<table stem>__<brick_id>`` (RE9)."""
    source = feature_output.resolve()
    return source.parent / f"{source.stem if source.is_file() else source.name}__{brick_id}"


def _inside(path: Path, folder: Path) -> bool:
    """Whether ``path`` is ``folder`` or inside it."""
    return path == folder or folder in path.parents


def check_output_place(output: Path, feature_output: Path) -> Path:
    """The output folder resolved, or ``ENTRY_OUTPUT_PLACE``: a file, the feature output or a
    folder inside it, or a folder inside another entry output (one holding the record)."""
    path = output.resolve()
    if path.is_file():
        raise entry_output_place(path, "a file", path)
    source = feature_output.resolve()
    if _inside(path, source):
        raise entry_output_place(path, "the feature output", source)
    for parent in path.parents:
        if (parent / ENTRY_FILENAME).is_file():
            raise entry_output_place(path, "another entry output", parent)
    return path


def staging_folder(output: Path) -> Path:
    """A new staging folder next to ``output`` (in its parent)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))


def _rename_noreplace(source: Path, target: Path) -> bool | None:
    """Rename ``source`` onto ``target`` unless it exists; None when the platform cannot."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):  # fallback: the exclusive mkdir below is used instead
        return None
    at_fdcwd = -100
    result = renameat2(
        at_fdcwd, os.fsencode(source), at_fdcwd, os.fsencode(target), _RENAME_NOREPLACE
    )
    if result == 0:
        return True
    error = ctypes.get_errno()
    if error == 17:  # EEXIST: another run published first
        return False
    if error in (22, 38, 95):  # EINVAL, ENOSYS, EOPNOTSUPP: not on this file system
        return None
    raise OSError(error, os.strerror(error), str(target))


def publish(staging: Path, output: Path) -> bool:
    """Move a complete staging folder onto ``output``, exclusively; never overwrite.

    True when this call published; False when another run published first (the staging folder
    is then removed, and the caller decides again against the published output).
    """
    if not (staging / ENTRY_FILENAME).is_file():
        raise ValueError(f"{staging} holds no {ENTRY_FILENAME}: write the record last")
    renamed = _rename_noreplace(staging, output)
    if renamed is None:
        try:
            output.mkdir()
        except FileExistsError:  # fallback: another run published first, decided again
            renamed = False
        else:
            for item in sorted(staging.iterdir(), key=lambda p: p.name == ENTRY_FILENAME):
                shutil.move(str(item), str(output / item.name))
            staging.rmdir()
            return True
    if not renamed:
        shutil.rmtree(staging)
    return bool(renamed)
