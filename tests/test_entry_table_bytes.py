"""The bytes a feature table's (and an export's) identity names are the bytes parsed (Spec ADR
0007 T9; review bn B1), and the table's reading refuses what it cannot read unambiguously
(T2, T4, T8, T11; review bn B2): a structured refusal, on Python and the command line, before
anything is written.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from _helpers_entry import SETTINGS as OUTPUT_SETTINGS
from _helpers_entry import certain_identity, feature_output
from _helpers_table import TABLE_SETTINGS, fiber_table

from morphocoverage import _brick_settings as brick
from morphocoverage import described
from morphocoverage.workflows import _entry_export, _entry_record, entry, table_input
from morphocoverage.workflows._entry_errors import EntryError
from morphocoverage.workflows._table_read import IDENTITY_MISSING, NUMERIC_MISSING
from morphocoverage.workflows.cli import main
from morphocoverage.workflows.table_input import check_table, load_table

REFUSALS = (EntryError, described.DescriptionRefused)


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    """The installed code's identity, certain (the suite runs from the source tree)."""
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _refused(code: str, run, *args, **kwargs) -> Exception:
    with pytest.raises(REFUSALS) as caught:
        run(*args, **kwargs)
    assert caught.value.code == code, str(caught.value)
    return caught.value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cli_refuses(capsys, table: Path, settings: dict, code: str) -> None:
    """``run`` and ``check`` on the command line refuse with ``code`` and write nothing."""
    path = brick.save_settings(settings, table.parent.parent / f"{table.parent.name}.toml")
    before = sorted(p.name for p in table.parent.iterdir())
    for command in ("run", "check"):
        assert main([command, str(table), "--settings", str(path)]) == 1
        assert json.loads(capsys.readouterr().err)["code"] == code
    assert sorted(p.name for p in table.parent.iterdir()) == before


# --- T9: one snapshot of each file: hashed, parsed and recorded --------------------------------


def _other_bytes(table: Path) -> bytes:
    """The same table with one value changed: another valid table."""
    features = pd.read_csv(table)
    features.loc[0, "nematic_order"] = 9.0
    buffer = io.StringIO()
    features.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def test_a_file_swapped_after_its_bytes_are_read_keeps_the_digest_of_what_was_parsed(
    tmp_path, monkeypatch
) -> None:
    """Regression (bn B1): the old loader parsed the file, then reopened it to hash it, so a
    swap in between gave the data of A the digest of B. Now both come from one read."""
    table = fiber_table(tmp_path)
    first, second = table.read_bytes(), _other_bytes(table)
    original = table_input._parsed

    def parse_then_swap(handle, *args):
        parsed = original(handle, *args)
        table.write_bytes(second)  # between the parse and any hash
        return parsed

    monkeypatch.setattr(table_input, "_parsed", parse_then_swap)
    loaded = load_table(table, TABLE_SETTINGS)
    assert loaded.digests["observations"] == _sha256(first) != _sha256(second)
    assert loaded.objects["nematic_order"].iloc[0] != 9.0  # the data of A, with A's digest


def _change_once_opened(monkeypatch, target: Path, how: str) -> None:
    """``snapshot`` opens ``target``, then, before its bytes are read, ``target`` is edited
    (another valid table of another size) or removed."""
    opened = _entry_record.open_regular

    def opening(path, *args, **kwargs):
        handle = opened(path, *args, **kwargs)
        if Path(path) == target:
            if how == "edited":
                target.write_bytes(target.read_bytes() + b"\n")
            else:
                target.unlink()
        return handle

    monkeypatch.setattr(_entry_record, "open_regular", opening)


@pytest.mark.parametrize("how", ["edited", "removed"])
def test_a_table_changed_while_it_is_read_is_unreadable(tmp_path, monkeypatch, how) -> None:
    table = fiber_table(tmp_path)
    data = table.read_bytes()
    _change_once_opened(monkeypatch, table, how)
    error = _refused(described.TABLE_UNREADABLE, load_table, table, TABLE_SETTINGS)
    assert "while it was read" in str(error)
    table.write_bytes(data)
    error = _refused(described.TABLE_UNREADABLE, entry.run_folder, table, settings=TABLE_SETTINGS)
    assert "while it was read" in str(error)
    assert not list(tmp_path.glob("*__morphocoverage"))


def test_a_table_that_cannot_be_read_when_hashed_is_unreadable(tmp_path, monkeypatch, capsys):
    """An ``OSError`` while the bytes are read (hashed) is ``coverage_table_unreadable``."""
    table = fiber_table(tmp_path / "t")

    def refused(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(_entry_record, "open_regular", refused)
    error = _refused(described.TABLE_UNREADABLE, check_table, table, TABLE_SETTINGS)
    assert "Permission denied" in str(error)
    _cli_refuses(capsys, table, TABLE_SETTINGS, described.TABLE_UNREADABLE)


def test_an_export_swapped_after_it_is_verified_is_read_as_verified(tmp_path, monkeypatch):
    """The export path (``_entry_export``): the bytes verified against run_manifest.json are
    the bytes parsed and recorded, even when the file changes after its verification."""
    source = feature_output(tmp_path)
    manifest = json.loads((source / "run_manifest.json").read_text(encoding="utf-8"))
    original = _entry_export.verified

    def verify_then_swap(output, path, digest):
        original(output, path, digest)
        if path.name == "objects.csv":  # after the check, before the parse (read once)
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n", 1))

    monkeypatch.setattr(_entry_export, "verified", verify_then_swap)
    values = entry.resolve_settings(entry.open_input(source), OUTPUT_SETTINGS)
    prepared = entry.prepare(entry.open_input(source), values)
    recorded = {k: v["sha256"] for k, v in manifest["files"].items()}
    assert dict(prepared.run_folder["tables"]) == {
        k: recorded[k] for k in prepared.run_folder["tables"]
    }
    assert "coverage/Cells/objects.csv" in prepared.run_folder["tables"]


@pytest.mark.parametrize("how", ["edited", "removed"])
def test_an_export_changed_while_it_is_read_is_refused(tmp_path, monkeypatch, how) -> None:
    source = feature_output(tmp_path)
    objects = source / "coverage" / "Cells" / "objects.csv"
    entry.run_folder(source, settings=OUTPUT_SETTINGS, check=True)  # readable as it is
    _change_once_opened(monkeypatch, objects, how)
    error = _refused(described.EXPORT_MALFORMED, entry.run_folder, source, settings=OUTPUT_SETTINGS)
    assert "objects.csv" in str(error) and "while it was read" in str(error)
    assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]


def test_a_snapshot_larger_than_memory_is_spooled_and_identical(tmp_path, monkeypatch) -> None:
    table = fiber_table(tmp_path)
    in_memory = load_table(table, TABLE_SETTINGS)
    monkeypatch.setattr(_entry_record, "SPOOL_BYTES", 16)  # a temporary file past 16 bytes
    spooled = load_table(table, TABLE_SETTINGS)
    assert spooled.digests == in_memory.digests
    pd.testing.assert_frame_equal(spooled.objects, in_memory.objects)
    assert spooled.digests["observations"] == _sha256(table.read_bytes())


# --- T2: identity text kept, the missing tokens, Parquet that cannot be imported ---------------


def test_identity_text_such_as_na_is_kept_and_numeric_tokens_are_missing(tmp_path) -> None:
    table = tmp_path / "t.csv"
    rows = [
        "condition,biological_repeat,position_id,label_id,x",
        "NA,null,NaN,1,1.5",
        "NA,null,None,2,NA",
        "ctrl,null,NaN,3,null",
        "ctrl,null,None,4,",
        "NA,r2,NaN,5,2.0",
        "ctrl,r2,NaN,6,1.0",
    ]
    table.write_text("\n".join(rows) + "\n", encoding="utf-8")
    settings = {"common": {"features": ["x"], "observation_unit": "cell"}}
    with pytest.warns(UserWarning, match="FOV table"):
        loaded = load_table(table, settings)
    objects = loaded.objects
    assert objects["condition"].tolist() == ["NA", "NA", "ctrl", "ctrl", "NA", "ctrl"]
    assert set(objects["biological_repeat"]) == {"null", "r2"}
    assert set(objects["position_id"]) == {"NaN", "None"}
    assert objects["x"].isna().tolist() == [False, True, True, True, False, False]
    assert {"condition", "biological_repeat", "position_id"} <= set(
        loaded.fovs.columns
    ) and loaded.fovs["condition"].notna().all()
    assert IDENTITY_MISSING == ("",)


def test_the_numeric_missing_tokens_are_pandas_defaults() -> None:
    """The one reader of every route (``_table_read``) reads a numeric column with pandas'
    defaults, listed, not left to the pandas version."""
    from pandas._libs.parsers import STR_NA_VALUES

    assert set(NUMERIC_MISSING) == set(STR_NA_VALUES)


def test_an_empty_identity_cell_is_still_missing(tmp_path) -> None:
    table = tmp_path / "t.csv"
    table.write_text("condition,position_id,x\nctrl,,1\nctrl,p2,2\n", encoding="utf-8")
    found = check_table(table, {"common": {"features": ["x"], "observation_unit": "cell"}})
    assert not found.ok and any("position_id" in p.where for p in found.errors)


def test_a_parquet_header_twice_is_unreadable(tmp_path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    path = tmp_path / "t.parquet"
    table = pa.table([pa.array([1.0, 2.0]), pa.array([3.0, 4.0])], names=["x", "x"])
    pq.write_table(table, path)
    error = _refused(described.TABLE_UNREADABLE, check_table, path, {"common": {"features": ["x"]}})
    assert "names a column twice: ['x']" in str(error)


def test_parquet_whose_pyarrow_cannot_be_imported_is_unreadable(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pyarrow")
    folder = tmp_path / "p"
    folder.mkdir()
    table = folder / "features.parquet"
    pd.read_csv(fiber_table(tmp_path / "csv")).to_parquet(table)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)  # installed, not importable
    error = _refused(described.TABLE_UNREADABLE, load_table, table, TABLE_SETTINGS)
    assert "pyarrow cannot be imported" in str(error)
    settings = {**TABLE_SETTINGS, "table": {"select": {"channel": "collagen"}}}
    _cli_refuses(capsys, table, settings, described.TABLE_UNREADABLE)


# --- T4: a mapping onto a column the table has, refused before any column is read --------------


def test_a_mapped_collision_in_the_fov_table_is_refused(tmp_path) -> None:
    table = fiber_table(tmp_path)
    fovs = pd.read_csv(tmp_path / "fovs.csv")
    fovs["Treatment"] = fovs["condition"]
    fovs.to_csv(tmp_path / "fovs.csv", index=False)
    settings = {**TABLE_SETTINGS, "table": {**TABLE_SETTINGS["table"]}}
    settings["table"]["columns"] = {"condition": "Treatment"}
    error = _refused("ENTRY_SETTING_INVALID", check_table, table, settings)
    assert "FOV table" in str(error) and "'condition'" in str(error)
