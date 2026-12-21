"""The run record of an entry output, through morphobricks-preprocessing (Spec ADR 0007).

MorphoCoverage writes ``morphobricks_entry.json`` with preprocessing's public record code
(owner decision D5 of 21 December 2026): ``build_record``, ``write_entry_record``,
``check_entry_record``, ``reuse_or_refuse``, ``brick_identity``, ``check_output_place``,
``default_output``, ``staging_folder`` and ``publish`` are imported, never copied. What this
module adds is MorphoCoverage's own:

- ``EntryResult``: preprocessing's, with the ``check`` of a feature table (Spec ADR 0007 T8);
- ``reuse_or_refuse``: preprocessing's rule with no resolver (MorphoCoverage calls none, so its
  records' ``resolver`` is empty and the recorded resolver version is None), its result as an
  ``EntryResult`` of this module;
- ``default_output``: preprocessing's ``<parent>/<name>__<brick_id>``, a feature table's
  ``<parent>/<table stem>__<brick_id>`` (T10);
- ``output_files``: a shim, preprocessing's not being in its ``__all__`` (TODO(GR1): import
  ``morphobricks_preprocessing.output_files`` once it is public, and delete this one).

The record (canonical JSON, sorted keys, UTF-8, LF; written last, so its presence marks a
complete output): ``run_folder`` is the feature output read (its path as information, the object
set, the SHA-256 of its ``coverage.json`` and of every table read, ``plane_histograms`` empty:
MorphoCoverage reads no histogram table); ``source`` the feature output's own entry identity
(information); ``resolver`` empty; ``settings`` every setting with its value, source and
``affects_values``; ``execution`` the worker processes. The identity is preprocessing's
``identity_digest``; the thread setting is in ``brick.threads``, recorded, not identity.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from morphobricks_preprocessing import ENTRY_FILENAME, file_sha256
from morphobricks_preprocessing import EntryResult as _RecordResult
from morphobricks_preprocessing import default_output as _default_output
from morphobricks_preprocessing import reuse_or_refuse as _reuse_or_refuse

if TYPE_CHECKING:
    from ..data_check import DataCheck

NO_RESOLVER = (None,)
"""The resolver versions a reused output may record: none, as MorphoCoverage calls no resolver."""


@dataclass(frozen=True)
class EntryResult(_RecordResult):
    """What the entry returns (ADR 0007 "The entry contract"): the ``output`` folder, whether
    an equal output was ``reused`` (nothing computed or written), and its ``record``,
    read-only. The check of a feature table (Spec ADR 0007 T8) is ``check_table``'s
    ``DataCheck`` in ``check``, with no record (no run is planned before every setting is
    given); every other result has ``check`` None."""

    check: DataCheck | None = None


def reuse_or_refuse(output: Path, record: Mapping[str, object]) -> EntryResult | None:
    """What the entry does with its output folder (RE10), by preprocessing's rule; never writes
    or deletes. None when the output does not exist (compute it); a reused ``EntryResult``
    when it holds a complete output of an equal, certain identity whose every file is verified;
    else ``ENTRY_OUTPUT_INCOMPLETE``, ``ENTRY_IDENTITY_UNCERTAIN`` or ``ENTRY_OUTPUT_EXISTS``
    (each differing identity field named). ``record`` is the one this run would write."""
    found = _reuse_or_refuse(output, record, supported_resolver_versions=NO_RESOLVER)
    return None if found is None else EntryResult(found.output, found.reused, found.record)


def default_output(source: Path, brick_id: str) -> Path:
    """``<parent>/<feature output name>__<brick_id>``, a feature table's
    ``<parent>/<table stem>__<brick_id>`` (RE9, T10)."""
    path = source.resolve()
    return _default_output(path.with_name(path.stem) if path.is_file() else path, brick_id)


def output_files(folder: Path) -> dict[str, str]:
    """Every file of an output folder but the record (relative path with ``/``) and its
    SHA-256; a link or anything but a regular file or folder refused (``ValueError``).

    TODO(GR1): preprocessing's ``entry_record.output_files``, once in its ``__all__``."""
    found: dict[str, str] = {}
    for current, folders, names in os.walk(folder, followlinks=False):
        for name in sorted(folders):
            if (Path(current) / name).is_symlink():
                raise ValueError(f"it holds the link {name}")
        for name in sorted(names):
            path = Path(current) / name
            relative = path.relative_to(folder).as_posix()
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"it holds {relative}, which is not a regular file")
            if relative != ENTRY_FILENAME:
                found[relative] = file_sha256(path)
    return dict(sorted(found.items()))


def recorded_settings(record: Mapping) -> dict[str, object]:
    """An earlier output's settings (``<section>.<key>`` -> value)."""
    return {key: entry["value"] for key, entry in record["settings"].items()}
