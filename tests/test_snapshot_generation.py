"""What ``snapshot`` guarantees and what it detects (ChatGPT review bq B3, L45), and one
generation of a feature output: its manifest, its producer's record and each set's
``coverage.json`` are the bytes read when it was opened, until every table is read.

Guaranteed: the digest is the digest of the bytes parsed. Detected, best effort: a change
while a file is read, by the file's stamps (device, inode, size, modification and, except on
Windows, change times) from the path before, the open descriptor before and after reading, and
the path after.

Some expectations hold on POSIX only and are skipped elsewhere (``POSIX_ONLY``): a restored
modification time is seen by the change time, which on Windows is the creation time, and a file
can be replaced or removed while it is open; on Windows an open file can be neither.

Regressions: before, the stamp had no change time and no state was taken on the descriptor
after reading, so a same-length edit whose modification time was restored went unseen; the
manifest and the producer's record were read with ``read_text`` (no snapshot) and never
checked again; ``coverage.json`` was read twice (settings, then the run).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from _helpers_entry import SET, SETTINGS, certain_identity, feature_output

from morphocoverage import described
from morphocoverage.workflows import _entry_export, _snapshot, entry
from morphocoverage.workflows._snapshot import ChangedWhileRead, snapshot

DATA = b"condition,x\nctrl,1.0\nctrl,2.0\n" * 50
POSIX_ONLY = pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX only: on Windows st_ctime is the creation time (a restored modification time "
    "is not seen), and a file open for reading can be neither replaced nor removed",
)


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
    real = _snapshot.open_regular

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

    monkeypatch.setattr(_snapshot, "open_regular", opening)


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


@pytest.mark.parametrize("restore_mtime", [False, pytest.param(True, marks=POSIX_ONLY)])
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


@POSIX_ONLY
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


@POSIX_ONLY
def test_a_file_removed_while_read_is_changed(tmp_path, monkeypatch) -> None:
    path = _settled(tmp_path / "t.csv")
    _during_read(monkeypatch, path, path.unlink)
    with pytest.raises(ChangedWhileRead, match="removed while it was read"):
        _read(path)


def test_a_file_removed_before_it_is_opened_is_not_there(tmp_path, monkeypatch) -> None:
    path = _settled(tmp_path / "t.csv")
    real = _snapshot.open_regular

    def removed_first(name, *args, **kwargs):  # between the stat and the open
        if Path(name) == path:
            path.unlink()
        return real(name, *args, **kwargs)

    monkeypatch.setattr(_snapshot, "open_regular", removed_first)
    with pytest.raises(FileNotFoundError) as caught:
        _read(path)
    assert not isinstance(caught.value, ChangedWhileRead)


class _Counted:
    """An open file that counts its reads and may do something at each."""

    def __init__(self, handle, at_read=lambda: None) -> None:
        self.handle, self.at_read, self.reads = handle, at_read, 0

    def read(self, size: int = -1) -> bytes:
        self.reads += 1
        self.at_read()
        return self.handle.read(size)

    def fileno(self) -> int:
        return self.handle.fileno()

    def __enter__(self):
        return self

    def __exit__(self, *error) -> None:
        self.handle.close()


def _counted(monkeypatch, at_open=lambda: None, at_read=lambda: None) -> list[_Counted]:
    """Every file ``snapshot`` opens, counted; ``at_open`` runs just before each open."""
    real, opened = _snapshot.open_regular, []

    def open_counted(name):
        at_open()
        opened.append(_Counted(real(name), at_read))
        return opened[-1]

    monkeypatch.setattr(_snapshot, "open_regular", open_counted)
    return opened


@POSIX_ONLY
def test_another_file_swapped_in_before_the_open_is_refused_unread(tmp_path, monkeypatch) -> None:
    """The file opened is not the file first seen: refused before a byte is read, however
    large it is (#729)."""
    path = _settled(tmp_path / "t.csv")
    other = tmp_path / "other.csv"
    other.write_bytes(DATA * 1000)
    opened = _counted(monkeypatch, at_open=lambda: os.replace(other, path))
    with pytest.raises(ChangedWhileRead, match="changed while it was read"):
        _read(path)
    assert [handle.reads for handle in opened] == [0]


def test_a_file_that_keeps_growing_is_refused_once_past_its_size(tmp_path, monkeypatch) -> None:
    """A file another process appends to faster than it is read has no end to wait for: it is
    refused at the first block past the size it had (#729)."""
    path = _settled(tmp_path / "t.csv")

    def grow() -> None:
        if opened[0].reads > 5:
            pytest.fail("snapshot kept reading a file past its size")
        with open(path, "ab") as handle:
            handle.write(DATA)

    opened = _counted(monkeypatch, at_read=grow)
    with pytest.raises(ChangedWhileRead, match="changed while it was read"):
        _read(path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on this system")
def test_not_a_regular_file_is_refused_before_it_is_opened(tmp_path) -> None:
    pipe = tmp_path / "t.csv"
    os.mkfifo(pipe)  # opening it would wait for a writer
    with pytest.raises(OSError, match="not a regular file"):
        _read(pipe)
    with pytest.raises(OSError, match="not a regular file"):
        _read(tmp_path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are POSIX")
def test_a_named_pipe_swapped_in_after_the_stat_is_refused_not_waited_on(
    tmp_path, monkeypatch
) -> None:
    """Guards against the stat/open race: the path is a regular file when it is checked, then
    a named pipe when it is opened. Opened without ``O_NONBLOCK`` it would wait for a writer
    forever; it is opened at once and its descriptor refused before a byte is read."""
    path = _settled(tmp_path / "t.csv")
    checked = _snapshot.regular_file

    def checked_then_swapped(name):
        status = checked(name)
        path.unlink()
        os.mkfifo(path)
        return status

    monkeypatch.setattr(_snapshot, "regular_file", checked_then_swapped)
    caught: list[OSError] = []

    def read() -> None:
        try:
            _read(path)
        except OSError as error:  # handed to the test thread
            caught.append(error)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout=10)
    if reader.is_alive():  # it waits for a writer: release it, then fail
        try:  # without waiting itself: a reader gone meanwhile is ENXIO, not a hang (#729)
            os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:  # fallback: no reader is left to release
            pass
        reader.join(timeout=10)
        pytest.fail("snapshot waited on a named pipe swapped in after the stat")
    assert len(caught) == 1 and isinstance(caught[0], OSError)
    assert "is not a regular file" in str(caught[0])
    assert not isinstance(caught[0], ChangedWhileRead)


def test_an_unchanged_file_reads_with_its_digest(tmp_path) -> None:
    path = _settled(tmp_path / "t.csv")
    assert _read(path) == hashlib.sha256(DATA).hexdigest()


STAMP = ("st_mode", "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")


def _open_file_has_another_ctime(monkeypatch, windows: bool) -> None:
    """``os.fstat`` gives another ``st_ctime`` than ``os.stat`` for the same file, as Python
    3.13 and 3.14 do on Windows, on the system named."""
    real = os.fstat

    def fstat(descriptor):
        status = {name: getattr(real(descriptor), name) for name in STAMP}
        return SimpleNamespace(**{**status, "st_ctime_ns": status["st_ctime_ns"] + 1_203_900})

    monkeypatch.setattr(_snapshot.os, "fstat", fstat)
    monkeypatch.setattr(_snapshot, "_WINDOWS", windows)


def test_on_windows_an_unchanged_file_is_read_whatever_its_ctime(tmp_path, monkeypatch) -> None:
    """Regression: every unchanged table was refused as "changed while it was read"."""
    path = _settled(tmp_path / "t.csv")
    _open_file_has_another_ctime(monkeypatch, windows=True)
    assert _read(path) == hashlib.sha256(DATA).hexdigest()


def test_elsewhere_another_change_time_is_still_a_change(tmp_path, monkeypatch) -> None:
    path = _settled(tmp_path / "t.csv")
    _open_file_has_another_ctime(monkeypatch, windows=False)
    with pytest.raises(ChangedWhileRead, match="changed while it was read"):
        _read(path)


@pytest.mark.parametrize("change", ["same length", "longer", "shorter"])
def test_on_windows_a_file_that_changes_is_still_refused(tmp_path, monkeypatch, change) -> None:
    path = _settled(tmp_path / "t.csv")
    edits = {
        "same length": lambda: _same_length_edit(path, restore_mtime=False),
        "longer": lambda: path.write_bytes(DATA + b"drug,3.0\n"),
        "shorter": lambda: path.write_bytes(DATA[:-9]),
    }
    _open_file_has_another_ctime(monkeypatch, windows=True)
    _during_read(monkeypatch, path, edits[change])
    with pytest.raises(ChangedWhileRead, match="changed while it was read"):
        _read(path)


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


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        (None, {"feature_output_identity": None}),
        ('{"identity": "abc"}', {"feature_output_identity": "abc"}),
        ("{not json", "it is not valid JSON"),
        ('{"identity": 7}', "it has no identity"),
        ('["identity"]', "it has no identity"),
        ("folder", "it cannot be read"),
    ],
    ids=["absent", "valid", "malformed", "identity not text", "not an object", "unreadable"],
)
def test_the_producer_record_is_absent_valid_or_invalid_with_its_reason(
    tmp_path, written, expected
) -> None:
    """Guards against an unreadable or malformed producer record folded into "no record": it
    is information only (never refused), and the run record's ``source`` tells the three
    states apart; absent and valid read as before (the identity, None when absent)."""
    source = feature_output(tmp_path)
    record = source / "morphobricks_entry.json"
    if written == "folder":
        record.mkdir()
    elif written is not None:
        record.write_text(written)
    found = _prepare(source).source
    if isinstance(expected, dict):
        assert found == expected
    else:
        assert set(found) == {"feature_output_identity", "feature_output_record_invalid"}
        assert found["feature_output_identity"] is None
        assert found["feature_output_record_invalid"].startswith(expected)


def test_an_invalid_producer_record_is_said_on_every_run_and_in_the_report(tmp_path) -> None:
    """It was visible in a results file only (#730). A reused output keeps the ``source`` it was
    made with, and the warning is about the record there now."""
    source = feature_output(tmp_path)
    record = source / "morphobricks_entry.json"
    record.write_text("{not json")
    said = r"\(morphobricks_entry.json\) cannot be used: it is not valid JSON\. The analysis"
    with pytest.warns(entry.ProducerRecordWarning, match=said):
        entry.run_folder(source, settings=SETTINGS, check=True)
    with pytest.warns(entry.ProducerRecordWarning, match=said):
        made = entry.run_folder(source, settings=SETTINGS)
    for name in ("report_short.txt", "report_full.txt", "report.html"):
        text = " ".join((made.output / name).read_text(encoding="utf-8").split())
        assert "cannot be used: it is not valid JSON. The analysis does not read it" in text
    record.write_text('{"identity": "abc"}')  # mended: reused, with the source it was made with
    with warnings.catch_warnings():
        warnings.simplefilter("error", entry.ProducerRecordWarning)
        again = entry.run_folder(source, settings=SETTINGS)
    assert again.reused and "feature_output_record_invalid" in again.record["source"]


def test_the_warning_of_an_unreadable_producer_record_holds_no_path(tmp_path) -> None:
    source = feature_output(tmp_path)
    (source / "morphobricks_entry.json").mkdir()
    (note,) = _prepare(source).notes
    assert "cannot be used: it cannot be read. The analysis" in note
    assert "it is unknown whether any image failed when they were measured." in note
    assert str(tmp_path) not in note


NOT_UTF8 = b'{"identity": "\xff\xfe"}'


def test_a_producer_record_not_in_utf8_keeps_the_digest_of_its_bytes(tmp_path) -> None:
    """Guards against the digest of a readable record lost when its bytes are not UTF-8: the
    record is invalid (information only, never refused) and still carries the SHA-256 of the
    bytes the snapshot read, so a rewrite of it is seen."""
    source = feature_output(tmp_path)
    (source / "morphobricks_entry.json").write_bytes(NOT_UTF8)
    record = _entry_export.open_feature_output(source).producer
    assert record.identity is None and record.problem.startswith("it is not valid JSON")
    assert record.sha256 == hashlib.sha256(NOT_UTF8).hexdigest()
    assert _prepare(source).source["feature_output_record_invalid"] == record.problem


def _write(record: Path, state: str | bytes | None) -> None:
    """``record`` made absent (None), a folder (unreadable) or holding ``state``'s bytes."""
    if record.is_dir():
        record.rmdir()
    elif record.exists():
        record.unlink()
    if state == "folder":
        record.mkdir()
    elif state is not None:
        record.write_bytes(state if isinstance(state, bytes) else state.encode())


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (None, "folder"),
        ("folder", None),
        ("{not json", "{not json either"),
        (NOT_UTF8, NOT_UTF8 + b" "),
    ],
    ids=["absent to unreadable", "unreadable to absent", "malformed rewritten", "not utf-8"],
)
def test_a_producer_record_changing_state_while_read_is_refused(
    tmp_path, monkeypatch, before, after
) -> None:
    """Guards against a producer record that appears, disappears or is rewritten while the
    tables are read passing the generation check because both reads gave no digest
    (``None == None``): the check compares what was observed (the digest, absent or
    unreadable), so any of these is another generation of the output."""
    source = feature_output(tmp_path)
    record = source / "morphobricks_entry.json"
    _write(record, before)
    _prepare(source)  # a stable record, whatever its state, is accepted
    _while_tables_are_read(monkeypatch, lambda: _write(record, after))
    with pytest.raises(described.DescriptionRefused) as caught:
        _prepare(source)
    assert caught.value.code == described.EXPORT_MALFORMED
    assert "morphobricks_entry.json changed while the feature output was read" in str(caught.value)


@POSIX_ONLY
@pytest.mark.parametrize("when", ["opened", "checked again"])
def test_a_producer_record_changed_while_snapshot_reads_it_is_refused(
    tmp_path, monkeypatch, when
) -> None:
    """Guards against ``ChangedWhileRead`` on the producer record (an ``OSError``) taken for
    an unreadable record: at the first read, or at the generation check after a record
    appeared, it is refused as a change of generation, never accepted as "invalid"."""
    source = feature_output(tmp_path)
    record = source / "morphobricks_entry.json"

    def edit() -> None:
        record.write_text('{"identity": "edited while read"}')

    if when == "opened":
        _settled(record, b'{"identity": "abc"}')
        _during_read(monkeypatch, record, edit)
        with pytest.raises(described.DescriptionRefused) as caught:
            _entry_export.open_feature_output(source)
    else:  # absent when opened; written, then edited while the final check reads it

        def appear() -> None:
            _settled(record, b'{"identity": "abc"}')
            _during_read(monkeypatch, record, edit)

        _while_tables_are_read(monkeypatch, appear)
        with pytest.raises(described.DescriptionRefused) as caught:
            _prepare(source)
    assert caught.value.code == described.EXPORT_MALFORMED
    assert "morphobricks_entry.json changed while the feature output was read" in str(caught.value)
