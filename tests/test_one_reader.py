"""One reader of a CSV or TSV on every entry route (owner decision 33 of 7 December 2026;
ChatGPT review bq B4): the feature-table entry, a feature output's export, the guided session
(its notebook and ``guide``) and a live folder's object files read a table by one rule
(``_table_read.read_delimited``). A non-empty identity cell, ``NA`` included, is a name; only
an empty one is missing; a header given twice or a row of another width is refused.

Regression: before, the export, the guided session and the live folder read with pandas'
missing words, so a CSV with a group ``NA`` was refused on one route and analysed as a group
"NA" on another, and a row with one field too many was read shifted under an implicit index.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import hashlib
import io
import lzma
import tarfile
import warnings
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from _helpers_entry import SET, feature_output, write_manifest

from morphocoverage import described
from morphocoverage.workflows import _entry_export
from morphocoverage.workflows._guided_tables import TEXT_IDENTITY, read_table, text_identity
from morphocoverage.workflows._manifest import write_fov
from morphocoverage.workflows._snapshot import snapshot
from morphocoverage.workflows._table_read import MalformedTable, read_delimited
from morphocoverage.workflows.live import LiveFolder, live_session
from morphocoverage.workflows.setup import Setup
from morphocoverage.workflows.table_input import load_table

HEADER = "condition,biological_repeat,position_id,x\n"
# A group "NA" written by R, a numeric NA, and the other missing words as names.
ROWS = "NA,r1,p1,1.0\nNA,r1,p2,NA\nctrl,null,None,2.0\nctrl,nan,p4,3.0\n"
NAMES = {
    "condition": ["NA", "NA", "ctrl", "ctrl"],
    "biological_repeat": ["r1", "r1", "null", "nan"],
    "position_id": ["p1", "p2", "None", "p4"],
}
MALFORMED = {
    "one field more in the first row": HEADER + "NA,r1,p1,1.0,9\nctrl,r1,p2,2.0\n",
    "one field more in a later row": HEADER + "NA,r1,p1,1.0\nctrl,r1,p2,2.0,9\n",
    "one field fewer": HEADER + "NA,r1,p1,1.0\nctrl,r1,p2\n",
    "a column named twice": "condition,x,x\nNA,1,2\n",
}


def _names_kept(table: pd.DataFrame) -> None:
    for column, values in NAMES.items():
        assert table[column].tolist() == values, column
    assert table["x"].isna().tolist() == [False, True, False, False]


# --- the reader ----------------------------------------------------------------------------


def test_the_reader_keeps_identity_names_and_reads_numeric_missing() -> None:
    table = read_delimited((HEADER + ROWS).encode(), text=list(NAMES), where="t")
    _names_kept(table)
    assert pd.api.types.is_float_dtype(table["x"])


def test_an_empty_identity_cell_is_missing() -> None:
    table = read_delimited(b"condition,x\n,1\nNA,2\n", text=["condition"], where="t")
    assert pd.isna(table["condition"].iloc[0]) and table["condition"].iloc[1] == "NA"


def test_quoted_fields_and_blank_lines_are_read_as_pandas_reads_them() -> None:
    data = b'condition,note,x\n"a,b","two\nlines",1\n\nNA,plain,2\n'
    table = read_delimited(data, text=["condition"], where="t")
    assert table["condition"].tolist() == ["a,b", "NA"]
    assert table["note"].tolist() == ["two\nlines", "plain"]
    assert table["x"].tolist() == [1, 2]


def test_a_tsv_is_read_by_the_same_rule() -> None:
    data = (HEADER + ROWS).replace(",", "\t").encode()
    _names_kept(read_delimited(data, sep="\t", text=list(NAMES), where="t"))


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_a_malformed_table_is_refused(case) -> None:
    with pytest.raises(MalformedTable):
        read_delimited(MALFORMED[case].encode(), text=list(NAMES), where="t")


def test_a_table_with_semicolons_says_how_to_save_it() -> None:
    """Excel with a decimal comma: "2 fields, more than its header's 1" helped no one."""
    text = "condition;biological_repeat;band\ncontrol;rep1;1,00\n"
    with pytest.raises(MalformedTable, match="uses ';' between its columns: save it as CSV"):
        read_delimited(io.BytesIO(text.encode()), sep=",", text=(), where="t.csv")


def test_a_row_with_one_field_more_was_read_shifted_before() -> None:
    """What the old readers did with ``MALFORMED``'s first case: pandas took the first column
    as an implicit index and shifted every value one column left, silently."""
    shifted = pd.read_csv(io.StringIO(MALFORMED["one field more in the first row"]))
    assert shifted["condition"].iloc[0] == "r1"  # the repeat read as the condition
    with pytest.raises(MalformedTable, match="5 fields, more than its header's 4"):
        read_delimited(MALFORMED["one field more in the first row"].encode(), where="t")


# --- every route: the same names kept, the same tables refused -------------------------------


def _table_entry(tmp_path, text: str) -> pd.DataFrame:
    path = tmp_path / "features.csv"
    path.write_text(text, encoding="utf-8")
    settings = {"entry": {"features": ["x"], "observation_unit": "cell"}}
    with warnings.catch_warnings():  # the FOV table rebuilt from the observations
        warnings.simplefilter("ignore", UserWarning)
        return load_table(path, settings).objects


def _guided(tmp_path, text: str) -> pd.DataFrame:
    path = tmp_path / "objects.csv"
    path.write_text(text, encoding="utf-8")
    return read_table(path, "observation table")[0]


def _export(tmp_path, text: str) -> pd.DataFrame:
    folder = feature_output(tmp_path)
    objects = folder / "coverage" / SET / "objects.csv"
    objects.write_text(text, encoding="utf-8")
    write_manifest(folder)  # the producer's digests of the new bytes
    output = _entry_export.open_feature_output(folder)
    exported = _entry_export.read_set(output, SET)
    return _entry_export._read(exported, "objects.csv", "observation table", ())[0]


def _live(tmp_path, text: str) -> pd.DataFrame:
    folder = LiveFolder(tmp_path, live_session(Setup(readout="x")))
    path = tmp_path / "objects.csv"
    path.write_text(text, encoding="utf-8")
    return folder._read(path, {"objects_file": "objects.csv"})


ROUTES = {"table entry": _table_entry, "guided": _guided, "export": _export, "live": _live}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_group_named_na_is_a_name_on_every_route(tmp_path, route) -> None:
    _names_kept(ROUTES[route](tmp_path, HEADER + ROWS))


REFUSED = {
    "table entry": described.DescriptionRefused,
    "guided": MalformedTable,
    "export": described.DescriptionRefused,
    "live": MalformedTable,
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_malformed_table_is_refused_on_every_route(tmp_path, route, case) -> None:
    with pytest.raises(REFUSED[route]) as caught:
        ROUTES[route](tmp_path, MALFORMED[case])
    code = getattr(caught.value, "code", None)
    expected = {"table entry": described.TABLE_UNREADABLE, "export": described.EXPORT_MALFORMED}
    assert code == expected.get(route)


def test_a_live_field_with_a_group_na_matches_its_manifest(tmp_path) -> None:
    """Live: the manifest (read as text) and the object file agree on a group "NA"; before,
    the object file's "NA" was read missing, then compared as "nan", and the field raised."""
    objects = pd.DataFrame({"condition": ["NA"] * 3, "x": [1.0, 2.0, 3.0]})
    write_fov(
        tmp_path, objects, {"condition": "NA", "biological_repeat": "r1", "position_id": "p1"}
    )
    update = LiveFolder(tmp_path, live_session(Setup(readout="x"))).poll()[0]
    assert update.n_objects == 3 and update.fov_metadata["condition"] == "NA"


# --- a group column the person declares (#680 review round 2) --------------------------------

DECLARED = "condition,biological_repeat,well,position_id,x\nctrl,r1,NA,p1,1.0\nctrl,r1,B2,p2,NA\n"


def _declared_table_entry(tmp_path, text: str) -> pd.DataFrame:
    path = tmp_path / "features.csv"
    path.write_text(text, encoding="utf-8")
    settings = {
        "entry": {"features": ["x"], "observation_unit": "cell", "group_cols": ["well"]},
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return load_table(path, settings).objects


def _declared_guided(tmp_path, text: str) -> pd.DataFrame:
    path = tmp_path / "objects.csv"
    path.write_text(text, encoding="utf-8")
    return read_table(path, "observation table", text_identity({"group_cols": ["well"]}))[0]


def _declared_live(tmp_path, text: str) -> pd.DataFrame:
    folder = LiveFolder(tmp_path, live_session(Setup(readout="x", group_cols=("well",))))
    path = tmp_path / "objects.csv"
    path.write_text(text, encoding="utf-8")
    return folder._read(path, {"objects_file": "objects.csv"})


# The export declares no group column: its groups are the FOV key's condition and repeats.
DECLARING = {
    "table entry": _declared_table_entry,
    "guided": _declared_guided,
    "live": _declared_live,
}


@pytest.mark.parametrize("route", sorted(DECLARING))
def test_a_declared_group_named_na_is_a_name_on_every_route(tmp_path, route) -> None:
    """A group column of the person's own (``well``) is an identity column on every route that
    declares one: its ``NA`` is a well named "NA", the numeric ``NA`` still missing."""
    table = DECLARING[route](tmp_path, DECLARED)
    assert table["well"].tolist() == ["NA", "B2"]
    assert table["x"].isna().tolist() == [False, True]


# --- compressed tables, as pandas inferred them from the name (#680 review round 2) ----------


def _compressed(path: Path, data: bytes) -> Path:
    """``data`` written at ``path``, compressed as its suffix says."""
    name = path.name
    if name.endswith((".zip",)):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("objects.csv", data)
    elif ".tar" in name:
        mode = {".tar": "w", ".gz": "w:gz", ".bz2": "w:bz2", ".xz": "w:xz"}[path.suffix]
        with tarfile.open(path, mode) as archive:
            member = tarfile.TarInfo("objects.csv")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    else:
        packers = {".gz": gzip.compress, ".bz2": bz2.compress, ".xz": lzma.compress}
        path.write_bytes(packers[path.suffix.lower()](data))
    return path


COMPRESSED = [
    "objects.csv.gz",
    "objects.csv.bz2",
    "objects.csv.xz",
    "objects.csv.zip",
    "objects.tar",
    "objects.tar.gz",
    "objects.CSV.GZ",
]


@pytest.mark.parametrize("name", COMPRESSED)
def test_a_compressed_table_is_read_as_pandas_read_it(tmp_path, name) -> None:
    """Regression: the snapshot handed pandas a byte handle, so the compression its name said
    was no longer inferred, and a ``.csv.gz`` (the repository's own tables) failed with a
    ``UnicodeDecodeError``."""
    path = _compressed(tmp_path / name, (HEADER + ROWS).encode())
    if name != "objects.CSV.GZ":  # pandas' inference is lowercase-only
        assert (
            pd.read_csv(path, dtype=dict.fromkeys(NAMES, str), keep_default_na=False)[
                "condition"
            ].tolist()
            == NAMES["condition"]
        )
    _names_kept(read_table(path, "observation table")[0])
    _names_kept(read_delimited(path.read_bytes(), text=list(NAMES), where="t", name=path))


def test_a_live_object_file_may_be_compressed(tmp_path) -> None:
    folder = LiveFolder(tmp_path, live_session(Setup(readout="x")))
    path = _compressed(tmp_path / "objects.csv.gz", (HEADER + ROWS).encode())
    _names_kept(folder._read(path, {"objects_file": path.name}))


def test_the_repository_s_notebook_tables_are_read_compressed() -> None:
    tables = Path(__file__).resolve().parent / "notebook_tables"
    for name in ("objects.csv.gz", "fovs.csv.gz"):
        found = read_table(tables / name, name)[0]
        before = pd.read_csv(tables / name, dtype=dict.fromkeys(TEXT_IDENTITY, str))
        pd.testing.assert_frame_equal(found, before, check_exact=True)


def test_an_archive_of_two_files_or_a_damaged_one_is_refused(tmp_path) -> None:
    two = tmp_path / "two.csv.zip"
    with zipfile.ZipFile(two, "w") as archive:
        archive.writestr("a.csv", HEADER)
        archive.writestr("b.csv", HEADER)
    with pytest.raises(MalformedTable, match="holds 2 files"):
        read_table(two, "observation table")
    damaged = tmp_path / "damaged.csv.gz"
    damaged.write_bytes(gzip.compress((HEADER + ROWS).encode())[:-12])
    with pytest.raises(MalformedTable, match="cannot be decompressed"):
        read_table(damaged, "observation table")


def test_an_archive_is_read_by_its_files_not_its_folders(tmp_path) -> None:
    """An empty archive and one of folders only hold no table (#686); a table inside a folder
    of its archive is that archive's one file."""
    empty, folder = tmp_path / "empty.zip", tmp_path / "folder.zip"
    with zipfile.ZipFile(empty, "w"):
        pass
    with zipfile.ZipFile(folder, "w") as archive:
        archive.writestr("run/", "")
    packed = tmp_path / "folder.tar.gz"
    with tarfile.open(packed, "w:gz") as archive:
        member = tarfile.TarInfo("run")
        member.type = tarfile.DIRTYPE
        archive.addfile(member)
    for path in (empty, folder, packed):
        with pytest.raises(MalformedTable, match="holds 0 files"):
            read_table(path, "observation table")
    data = (HEADER + ROWS).encode()
    with zipfile.ZipFile(folder, "w") as archive:
        archive.writestr("run/", "")
        archive.writestr("run/objects.csv", data)
    with tarfile.open(packed, "w:gz") as archive:
        member = tarfile.TarInfo("run/objects.csv")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    for path in (folder, packed):
        _names_kept(read_table(path, "observation table")[0])


def test_a_live_folder_s_own_reader_and_types_replace_the_rule(tmp_path) -> None:
    """The two ways out of the text rule, as the data-format page says (#686)."""
    path = tmp_path / "objects.csv"
    path.write_text("position_id,well,x\np1,07,1.0\n")
    row = {"objects_file": path.name, "well": "07"}
    session = live_session(Setup(readout="x"))
    assert LiveFolder(tmp_path, session)._read(path, row)["well"].tolist() == ["07"]
    typed = LiveFolder(tmp_path, session, metadata_dtypes={"well": int})
    assert typed._read(path, row)["well"].tolist() == [7]
    own = LiveFolder(tmp_path, session, reader=lambda p: pd.read_csv(p, usecols=["x"]))
    assert list(own._read(path, row)) == ["x"]


def test_the_digest_is_of_the_bytes_on_disk(tmp_path) -> None:
    """What is hashed is the file (its compressed bytes); what is parsed, the text within."""
    path = _compressed(tmp_path / "objects.csv.gz", (HEADER + ROWS).encode())
    with snapshot(path) as (digest, handle):
        _names_kept(read_delimited(handle, text=list(NAMES), where="t", name=path))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


# --- lines and fields pandas read (#680 review round 2) -------------------------------------


def test_a_line_of_spaces_is_skipped_as_pandas_skips_it() -> None:
    """Regression: the width check counted a line of spaces as a row of one field and refused
    the table; pandas skipped it."""
    data = HEADER + "NA,r1,p1,1.0\n   \n\t\nctrl,r1,p2,2.0\n"
    before = pd.read_csv(io.StringIO(data), dtype=str, keep_default_na=False)
    table = read_delimited(data.encode(), text=list(NAMES), where="t")
    assert table["condition"].tolist() == before["condition"].tolist() == ["NA", "ctrl"]


def test_a_tsv_row_of_empty_fields_is_a_row_as_pandas_reads_it() -> None:
    """Regression (review of #684): a TSV line of tabs only was taken for a blank line and the
    table refused; pandas reads it as a row of missing values, as a CSV line of commas."""
    data = "condition\tx\tposition_id\n\t\t\nctrl\t1\tp1\n"
    before = pd.read_csv(io.StringIO(data), sep="\t", dtype=str)
    table = read_delimited(data.encode(), sep="\t", text=["condition", "position_id"], where="t")
    assert len(table) == len(before) == 2
    assert table["condition"].isna().tolist() == [True, False]


def test_a_field_longer_than_the_csv_module_s_default_limit_is_read() -> None:
    """Regression: the width check's ``csv`` reader refused a field over 131072 characters
    (``field larger than field limit``); pandas read it."""
    long = "y" * (200 * 1024)
    data = f'condition,note,x\nNA,"{long}",1\n'.encode()
    table = read_delimited(data, text=["condition"], where="t")
    assert table["note"].iloc[0] == long and table["condition"].iloc[0] == "NA"
    assert csv.field_size_limit() == 131072  # restored for everyone else


@pytest.mark.parametrize("header", [",,x", "x,,", ",x,"])
def test_two_columns_without_a_name_are_refused_as_such(header) -> None:
    """Two empty header names are refused for what they are, not as a name given twice
    (``['']``)."""
    with pytest.raises(MalformedTable, match="2 columns without a name") as caught:
        read_delimited(f"{header}\n1,2,3\n".encode(), where="t")
    assert "twice" not in str(caught.value)


def test_one_column_without_a_name_is_unnamed_as_pandas_names_it() -> None:
    table = read_delimited(b",x\n1,2\n", where="t")
    assert list(table.columns) == ["Unnamed: 0", "x"]


def test_a_header_ending_in_a_delimiter_its_rows_lack_is_refused() -> None:
    """Newly refused (CHANGELOG): pandas read an empty third column."""
    assert list(pd.read_csv(io.StringIO("a,b,\n1,2\n")).columns) == ["a", "b", "Unnamed: 2"]
    with pytest.raises(MalformedTable, match="2 fields, fewer than its header's 3"):
        read_delimited(b"a,b,\n1,2\n", where="t")


# --- records the width check and pandas must read alike --------------------------------------

# A quoted record is data, never a blank line: pandas read each of these as a row whose
# missing cells it filled, which the width check skipped as a blank line.
QUOTED_SHORT = {
    "a quoted space": b'condition,x\n" "\nctrl,1\n',
    "a quoted empty field": b'condition,x\n""\nctrl,1\n',
    "a quoted space in a TSV": b'condition\tx\n" "\nctrl\t1\n',
}


@pytest.mark.parametrize("case", sorted(QUOTED_SHORT))
def test_a_quoted_blank_record_of_a_wider_table_is_a_short_row_refused(case) -> None:
    """Guards against a short row padded silently: pandas reads the quoted record as a row
    whose missing cells it fills, so it must not be skipped as a blank line."""
    data = QUOTED_SHORT[case]
    sep = "\t" if b"\t" in data else ","
    padded = pd.read_csv(io.BytesIO(data), sep=sep, index_col=False)
    assert len(padded) == 2  # pandas reads the quoted record as a padded row
    with pytest.raises(MalformedTable, match="1 fields, fewer than its header's 2"):
        read_delimited(data, sep=sep, text=["condition"], where="t")


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_quoted_blank_record_is_refused_on_every_route(tmp_path, route) -> None:
    text = HEADER + 'NA,r1,p1,1.0\n" "\nctrl,r1,p2,2.0\n'
    with pytest.raises(REFUSED[route]):
        ROUTES[route](tmp_path, text)


def test_a_quoted_blank_record_of_a_one_column_table_is_a_row() -> None:
    """One column: a quoted space is that column's value and a quoted empty field a missing
    one, both rows as pandas reads them; an unquoted blank line is still skipped."""
    data = b'condition\n" "\n""\n   \nctrl\n'
    table = read_delimited(data, text=["condition"], where="t")
    assert table["condition"].iloc[0] == " " and pd.isna(table["condition"].iloc[1])
    assert table["condition"].iloc[2] == "ctrl" and len(table) == 3


def test_a_nul_byte_is_refused_never_a_value_cut_short() -> None:
    """Guards against two names merged: pandas cuts a field at a NUL byte, so "A\\0B" and "A"
    were one group."""
    data = b"condition,x\nA\x00B,1\nA,2\n"
    cut = pd.read_csv(io.BytesIO(data), dtype=str)
    assert cut["condition"].nunique() < 2 or "\x00" in cut["condition"].iloc[0]
    with pytest.raises(MalformedTable, match="NUL byte"):
        read_delimited(data, text=["condition"], where="t")
    with pytest.raises(MalformedTable, match="NUL byte"):
        read_delimited(b"condi\x00tion,x\nA,1\n", where="t")


def test_quoted_identities_and_multiline_fields_agree_with_pandas() -> None:
    """Valid quoting (spaces, delimiters, line breaks, quotes doubled, leading blank lines) is
    read the same by both passes, so it is never refused."""
    data = b'\n\ncondition,x\n" a ",1\n"b,c",2\n"d\ne",3\n"f""g",4\n'
    table = read_delimited(data, text=["condition"], where="t")
    assert table["condition"].tolist() == [" a ", "b,c", "d\ne", 'f"g']
