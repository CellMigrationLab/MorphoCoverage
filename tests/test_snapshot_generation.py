"""What ``snapshot`` guarantees and what it detects (ChatGPT review bq B3, L45), and one
generation of a feature output: its manifest, its producer's record and each set's
``coverage.json`` are the bytes read when it was opened, until every table is read.

Guaranteed: the digest is the digest of the bytes parsed. Detected, best effort: a change
while a file is read, by the file's stamps (device, inode, size, modification and change
times) from the path before, the open descriptor before and after reading, and the path after.

Regressions: before, the stamp had no change time and no state was taken on the descriptor
after reading, so a same-length edit whose modification time was restored went unseen; the
manifest and the producer's record were read with ``read_text`` (no snapshot) and never
checked again; ``coverage.json`` was read twice (settings, then the run).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from _helpers_entry import SET, SETTINGS, certain_identity, feature_output

from morphocoverage import described
from morphocoverage.workflows import _entry_export, _entry_record, entry
from morphocoverage.workflows._entry_record import ChangedWhileRead, snapshot

DATA = b"condition,x\nctrl,1.0\nctrl,2.0\n" * 50


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _settled(path: Path, data: bytes = DATA) -> Path:
    """``path`` written, then left past one tick of the file system's clock."""
    path.write_bytes(data)
    time.sleep(0.05)
    return path


def _during_read(monkeypatch, target: Path, change) -> None:
    """``change()`` runs once ``snapshot`` has opened ``target`` and read its first block."""
    real = open

    class Reading:
        def __init__(self, handle):
            self.handle, self.done = handle, False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def fileno(self):
            return self.handle.fileno()

        def read(self, size=-1):
            block = self.handle.read(size)
            if not self.done:
                self.done = True
                change()
            return block

    def opening(path, *args, **kwargs):
        handle = real(path, *args, **kwargs)
        return Reading(handle) if Path(path) == target else handle

    monkeypatch.setattr(_entry_record, "open", opening, raising=False)


def _read(path: Path) -> str:
    with snapshot(path) as (digest, handle):
        handle.read()
        return digest


def _same_length_edit(path: Path, restore_mtime: bool) -> None:
    status = os.stat(path)
    with open(path, "r+b") as handle:  # in place: same inode, same size
        handle.write(b"drug")
    if restore_mtime:
        os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))


@pytest.mark.parametrize("restore_mtime", [False, True])
def test_a_same_length_edit_while_read_is_seen(tmp_path, monkeypatch, restore_mtime) -> None:
    path = _settled(tmp_path / "t.csv")
    before = os.stat(path)
    _during_read(monkeypatch, path, lambda: _same_length_edit(path, restore_mtime))
    with pytest.raises(ChangedWhileRead, match="changed while it was read"):
        _read(path)
    after = os.stat(path)
    old_stamp = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if restore_mtime:  # what the stamp without the change time saw: nothing
        assert old_stamp == (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        assert after.st_ctime_ns != before.st_ctime_ns


def test_a_file_replaced_and_replaced_back_while_read_is_seen(tmp_path, monkeypatch) -> None:
    path = _settled(tmp_path / "t.csv")

    def replace_and_restore() -> None:
        other = tmp_path / "other.csv"
        other.write_bytes(DATA.replace(b"ctrl", b"drug"))
        os.replace(other, path)
        back = tmp_path / "back.csv"
        back.write_bytes(DATA)  # the same bytes again, in another file
        os.replace(back, path)

    _during_read(monkeypatch, path, replace_and_restore)
    with pytest.raises(ChangedWhileRead):
        _read(path)


def test_a_file_removed_while_read_is_changed_and_one_removed_before_is_not_there(
    tmp_path, monkeypatch
) -> None:
    path = _settled(tmp_path / "t.csv")
    _during_read(monkeypatch, path, path.unlink)
    with pytest.raises(ChangedWhileRead, match="removed while it was read"):
        _read(path)
    monkeypatch.undo()
    _settled(path)
    real = open

    def removed_first(name, *args, **kwargs):  # between the stat and the open
        if Path(name) == path:
            path.unlink()
        return real(name, *args, **kwargs)

    monkeypatch.setattr(_entry_record, "open", removed_first, raising=False)
    with pytest.raises(FileNotFoundError) as caught:
        _read(path)
    assert not isinstance(caught.value, ChangedWhileRead)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on this system")
def test_not_a_regular_file_is_refused_before_it_is_opened(tmp_path) -> None:
    pipe = tmp_path / "t.csv"
    os.mkfifo(pipe)  # opening it would wait for a writer
    with pytest.raises(OSError, match="not a regular file"):
        _read(pipe)
    with pytest.raises(OSError, match="not a regular file"):
        _read(tmp_path)


def test_an_unchanged_file_reads_with_its_digest(tmp_path) -> None:
    import hashlib

    path = _settled(tmp_path / "t.csv")
    assert _read(path) == hashlib.sha256(DATA).hexdigest()


# --- one generation of a feature output --------------------------------------------------------


def _prepare(source: Path):
    opened = entry.open_input(source)
    return entry.prepare(opened, entry.resolve_settings(opened, SETTINGS))


def _while_tables_are_read(monkeypatch, change) -> None:
    """``change()`` once the observation table is verified, before the other tables are."""
    original = _entry_export.verified

    def verify_then_change(output, path, digest):
        original(output, path, digest)
        if path.name == "objects.csv":
            change()

    monkeypatch.setattr(_entry_export, "verified", verify_then_change)


@pytest.mark.parametrize("which", ["run_manifest.json", "morphobricks_entry.json"])
def test_a_manifest_or_producer_record_rewritten_while_read_is_refused(
    tmp_path, monkeypatch, which
) -> None:
    source = feature_output(tmp_path)
    _prepare(source)  # readable as it is
    target = source / which

    def rewrite() -> None:
        if which == "run_manifest.json":  # the same digests, other bytes
            target.write_text(json.dumps(json.loads(target.read_text()), indent=4))
        else:
            target.write_text(json.dumps({"identity": "another run"}))

    _while_tables_are_read(monkeypatch, rewrite)
    with pytest.raises(described.DescriptionRefused) as caught:
        _prepare(source)
    assert caught.value.code == described.EXPORT_MALFORMED
    assert f"{which} changed while the feature output was read" in str(caught.value)


def test_coverage_json_is_read_once_and_a_change_after_the_settings_is_refused(
    tmp_path, monkeypatch
) -> None:
    source = feature_output(tmp_path)
    parsed = []
    original = _entry_export.coverage_from_text

    def counting(text, path):
        parsed.append(path)
        return original(text, path)

    monkeypatch.setattr(_entry_export, "coverage_from_text", counting)
    opened = entry.open_input(source)
    values = entry.resolve_settings(opened, SETTINGS)
    entry.prepare(opened, values)
    assert len(parsed) == 1  # for the settings and the run alike
    coverage = source / "coverage" / SET / "coverage.json"
    opened = entry.open_input(source)
    values = entry.resolve_settings(opened, SETTINGS)
    coverage.write_text(coverage.read_text() + "\n")  # after the settings, before the run
    with pytest.raises(described.DescriptionRefused) as caught:
        entry.prepare(opened, values)
    assert caught.value.code == described.EXPORT_MALFORMED
    assert "coverage.json changed while the feature output was read" in str(caught.value)
