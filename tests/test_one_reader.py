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

import warnings

import pandas as pd
import pytest
from _helpers_entry import SET, feature_output, write_manifest

from morphocoverage import described
from morphocoverage.workflows import _entry_export
from morphocoverage.workflows._guided_tables import read_table
from morphocoverage.workflows._manifest import write_fov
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


def test_a_row_with_one_field_more_was_read_shifted_before() -> None:
    """What the old readers did with ``MALFORMED``'s first case: pandas took the first column
    as an implicit index and shifted every value one column left, silently."""
    import io

    shifted = pd.read_csv(io.StringIO(MALFORMED["one field more in the first row"]))
    assert shifted["condition"].iloc[0] == "r1"  # the repeat read as the condition
    with pytest.raises(MalformedTable, match="5 fields, more than its header's 4"):
        read_delimited(MALFORMED["one field more in the first row"].encode(), where="t")


# --- every route: the same names kept, the same tables refused -------------------------------


def _table_entry(tmp_path, text: str) -> pd.DataFrame:
    path = tmp_path / "features.csv"
    path.write_text(text, encoding="utf-8")
    settings = {"common": {"features": ["x"], "observation_unit": "cell"}}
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
