"""The run record of an entry output, through morphobricks-preprocessing (Spec ADR 0007).

MorphoCoverage writes ``morphobricks_entry.json`` with preprocessing's public record code
(owner decision D5 of 21 December 2026): ``build_record``, ``write_entry_record``,
``check_entry_record``, ``reuse_or_refuse``, ``brick_identity``, ``check_output_place``,
``default_output``, ``staging_folder``, ``output_files`` and ``publish`` are imported, never
copied. What this module adds is MorphoCoverage's own:

- ``EntryResult``: preprocessing's, with the ``check`` of a feature table (Spec ADR 0007 T8);
- ``reuse_or_refuse``: preprocessing's rule with no resolver (MorphoCoverage calls none, so its
  records' ``resolver`` is empty and the recorded resolver version is None), its result as an
  ``EntryResult`` of this module;
- ``write_used``: ``settings_used.toml``, for the entry and the plan of a next experiment;
- ``default_output``: preprocessing's ``<parent>/<name>__<brick_id>``, a feature table's
  ``<parent>/<table stem>__<brick_id>`` (T10).

The record (canonical JSON, sorted keys, UTF-8, LF; written last, so its presence marks a
complete output): ``run_folder`` is the feature output read (its path as information, the object
set, the SHA-256 of its ``coverage.json`` and of every table read, ``plane_histograms`` empty:
MorphoCoverage reads no histogram table); ``source`` the feature output's own entry identity
(information); ``resolver`` empty; ``settings`` every setting with its value, source and
``affects_values``; ``execution`` the worker processes. The identity is preprocessing's
``identity_digest``; the thread setting is in ``brick.threads``, recorded, not identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from morphobricks_preprocessing import EntryResult as _RecordResult
from morphobricks_preprocessing import default_output as _default_output
from morphobricks_preprocessing import reuse_or_refuse as _reuse_or_refuse
from morphobricks_preprocessing import settings_used_text

if TYPE_CHECKING:
    from ..data_check import DataCheck

SETTINGS_USED = "settings_used.toml"
NO_RESOLVER = (None,)
"""The resolver versions a reused output may record: none, as MorphoCoverage calls no resolver."""


@dataclass(frozen=True)
class EntryResult(_RecordResult):
    """What the entry returns (ADR 0007 "The entry contract"): the ``output`` folder, whether
    an equal output was ``reused`` (nothing computed or written), and its ``record``,
    read-only. The check of a feature table (Spec ADR 0007 T8) is ``check_table``'s
    ``DataCheck`` in ``check``, with no record (no run is planned before every setting is
    given); every other result has ``check`` None. ``notes``: what
    the check of a feature output says before the run (the columns not tested, too few fields
    for "Did I sample enough?")."""

    check: DataCheck | None = None
    notes: tuple[str, ...] = ()


def write_used(folder: Path, settings: Mapping[str, object]) -> None:
    """Write ``SETTINGS_USED`` into ``folder``: the record's ``settings``, defaults marked."""
    text = settings_used_text(settings)
    (folder / SETTINGS_USED).write_text(text, encoding="utf-8", newline="\n")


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
