"""Only measured values count (owner, 2026-11-03; #603): ``measured_only``, and the entry reading
a feature output's ``applicability`` table and its counts of observations left out."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers_entry import SET, SETTINGS, coverage_record, feature_output, write_manifest
from _helpers_entry import write_record as write_coverage

from morphocoverage import run_folder
from morphocoverage._described_shape import EXPORT_MALFORMED, EXPORT_MISSING, DescriptionRefused
from morphocoverage.applicability import measured_only
from morphocoverage.workflows._entry_export import open_feature_output, read_set, read_tables
from morphocoverage.workflows._entry_measured import observations_note

KEY = ["condition", "biological_repeat", "image_file", "label_id"]


def _tables(n: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    objects = pd.DataFrame(
        {
            "condition": "CTRL",
            "biological_repeat": "r1",
            "image_file": [f"f{i // 3}" for i in range(n)],
            "label_id": [str(i % 3 + 1) for i in range(n)],
        }
    )
    table = objects.assign(area=np.arange(n) + 0.1, angle=np.arange(n) * 2.0)
    table.loc[1, "angle"] = np.nan
    return objects, table


def _rows(objects: pd.DataFrame, at: list[int], feature: str = "area", **more) -> pd.DataFrame:
    given = {"feature": feature, "state": "border_truncated", "detail": "", "provider_id": "fibres"}
    return objects.iloc[at][KEY].assign(**{**given, **more}).reset_index(drop=True)


def test_a_value_with_a_row_is_missing_and_every_other_is_the_same_to_the_last_bit() -> None:
    objects, table = _tables()
    before = table.copy()
    rows = pd.concat(
        [_rows(objects, [4, 0]), _rows(objects, [1], "angle", state="undefined", detail="alone")]
    )
    found = measured_only(objects, {"fibres": table}, rows)
    expected = table.copy()
    expected.loc[[0, 4], "area"] = np.nan
    pd.testing.assert_frame_equal(found.tables["fibres"], expected, check_exact=True)
    pd.testing.assert_frame_equal(table, before)  # the caller's table is not touched
    pd.testing.assert_frame_equal(found.objects, objects)
    assert not found.unexplained and not found.dropped
    counted = found.reasons.set_index("state")
    assert counted.loc["border_truncated", ["values", "numbers", "features"]].tolist() == [2, 2, 1]
    assert counted.loc["undefined", ["values", "numbers"]].tolist() == [1, 0]
    assert counted.loc["undefined", "detail"] == "alone"


def test_rows_are_matched_by_identity_whatever_their_order_or_the_labels_type() -> None:
    objects, table = _tables()
    rows = _rows(objects, [5])
    rows["label_id"] = rows["label_id"].astype(float)  # 3.0 is label 3
    found = measured_only(objects, {"fibres": table.iloc[::-1]}, rows).tables["fibres"]
    left_out = found[found["area"].isna()]
    assert left_out[["image_file", "label_id"]].to_numpy().tolist() == [["f1", "3"]]


def test_a_feature_of_the_observation_table_is_read_the_same_way() -> None:
    _, table = _tables()
    found = measured_only(table, {}, _rows(table, [2]))
    assert found.objects["area"].isna().tolist() == [False, False, True, False, False, False]
    assert found.unexplained == 1  # the angle missing without a row


def test_a_column_without_a_measured_value_is_dropped_and_named() -> None:
    objects, table = _tables()
    both = {"fibres": table, "alone": table[[*KEY, "angle"]].rename(columns={"angle": "tilt"})}
    rows = pd.concat([_rows(objects, list(range(6))), _rows(objects, list(range(6)), "tilt")])
    found = measured_only(objects, both, rows)
    assert found.dropped == ("area", "tilt")
    assert list(found.tables) == ["fibres"] and "area" not in found.tables["fibres"]


def test_a_feature_the_brick_removed_is_counted_and_not_refused() -> None:
    objects, table = _tables()
    rows = _rows(objects, [0], "gone", state="undefined")
    found = measured_only(objects, {"fibres": table}, rows, removed={"gone"})
    assert found.reasons["values"].tolist() == [1] and found.unexplained == 1


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda r: r.assign(label_id="9"), "matching no observation"),
        (lambda r: pd.concat([r, r]), "given more than once"),
        (lambda r: r.assign(state=""), "without a state"),
        (lambda r: r.assign(feature="volume"), "no table holds the feature 'volume'"),
        (lambda r: r.drop(columns="state"), "no column state"),
        (lambda r: r.drop(columns="label_id"), "needs the column label_id"),
        (lambda r: r.drop(columns=KEY), "none of the columns that name an observation"),
    ],
)
def test_a_table_that_cannot_be_read_is_refused_with_why(change, says) -> None:
    objects, table = _tables()
    with pytest.raises(ValueError, match="applicability table cannot be read") as refused:
        measured_only(objects, {"fibres": table}, change(_rows(objects, [0])))
    assert says in str(refused.value)


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda t: t.iloc[1:], "1 observation"),
        (lambda t: t.assign(label_id=["", *t["label_id"][1:]]), "label_id"),
        (lambda t: pd.concat([t, t.iloc[:1]]), "more than once"),
        (lambda t: t.drop(columns="label_id"), "label_id"),
    ],
)
def test_a_marked_table_that_does_not_hold_each_observation_once_is_refused(change, says) -> None:
    objects, table = _tables()
    with pytest.raises(ValueError, match="feature tables cannot be used: 'fibres'") as refused:
        measured_only(objects, {"fibres": change(table)}, _rows(objects, [0]))
    assert says in str(refused.value)


def test_an_empty_column_that_is_no_feature_is_not_counted_as_missing_values() -> None:
    objects, table = _tables()
    objects = objects.assign(mask_file=np.nan)
    found = measured_only(objects, {"fibres": table.assign(note="x")}, _rows(objects, [0]))
    assert found.unexplained == 1  # the angle missing without a row


def test_a_feature_two_tables_hold_is_refused() -> None:
    objects, table = _tables()
    with pytest.raises(ValueError, match="'area' is a column of"):
        measured_only(objects, {"one": table, "two": table}, _rows(objects, [0]))


# --- The entry on a feature output -----------------------------------------------------------


def _marked(folder: Path, feature: str = "x", n: int = 3, **record) -> pd.DataFrame:
    """Give the first ``n`` observations of the output a row for ``feature``; its rows."""
    export = folder / "coverage" / SET
    objects = pd.read_csv(export / "objects.csv", dtype=str)
    rows = objects.iloc[:n].assign(
        object_set=SET, unit="object", feature=feature, state="border_truncated"
    )
    rows = rows.assign(detail="cut", provider_id="shape", run_value=1.0)
    rows.to_csv(export / "applicability.csv", index=False)
    write_coverage(export, {**coverage_record(folder), "applicability_rows": len(rows), **record})
    write_manifest(folder)
    return rows


def _read(folder: Path):
    return read_tables(read_set(open_feature_output(folder), SET))


def test_the_entry_reads_a_marked_value_as_missing_and_says_why(tmp_path: Path) -> None:
    folder = feature_output(tmp_path)
    plain = _read(folder).tables["shape"][0]
    _marked(folder)
    found = _read(folder)
    assert found.tables["shape"][0]["x"].isna().sum() == 3
    kept = found.tables["shape"][0]["x"].iloc[3:]
    pd.testing.assert_series_equal(kept, plain["x"].iloc[3:], check_exact=True)
    assert f"coverage/{SET}/applicability.csv" in found.digests
    (note,) = found.notes
    assert "3 values" in note and "3 border_truncated (shape: cut)" in note
    assert "3 of them hold a number" in note


def test_an_output_that_marks_nothing_is_read_as_before(tmp_path: Path) -> None:
    found = _read(feature_output(tmp_path))
    assert found.notes == () and f"coverage/{SET}/applicability.csv" not in found.digests


def test_masked_by_the_brick_or_by_the_entry_the_values_are_the_same(tmp_path: Path) -> None:
    here, there = feature_output(tmp_path / "a"), feature_output(tmp_path / "b")
    _marked(here)
    path = there / "coverage" / SET / "tables" / "shape.csv"
    masked = pd.read_csv(path)
    masked.loc[:2, "x"] = np.nan
    masked.to_csv(path, index=False)
    _marked(there)
    one, two = (_read(folder).tables["shape"][0] for folder in (here, there))
    pd.testing.assert_frame_equal(one, two, check_exact=True)


def test_observations_left_out_before_are_said_and_a_field_that_lost_all_is_not_empty(
    tmp_path: Path,
) -> None:
    folder = feature_output(tmp_path)
    record = coverage_record(folder)
    fields = record["observations_per_fov"]
    fields[0].update(dropped=5, dropped_by={"morphofeature": {"border": 5}})
    lost = {**fields[1], "position_id": "img99", "kept": 0, "dropped": 4}
    more = {
        "observations_per_fov": fields,
        "dropped_by": {"morphofeature": {"border": 5}},
        "left_out_fovs": [lost],
    }
    write_coverage(folder / "coverage" / SET, {**record, **more})
    write_manifest(folder)
    (note,) = _read(folder).notes
    total = sum(f["kept"] + f["dropped"] for f in fields)
    assert note.startswith(f"5 of {total} ") and "were left out: 5 cut by the image border." in note
    assert "1 more field held" in note and "not counted as empty" in note


def test_the_observations_left_out_are_said_by_reason_the_most_first():
    """One line per object size hid the largest reason behind "and N more"."""
    sizes = {f"smaller than 40 ({n})": 2 for n in range(30, 40)}
    record = {
        "observations_per_fov": [{"kept": 60, "dropped": 60}],
        "dropped_by": {"brick_a": sizes, "brick_b": {"border": 38, "too long (over 3)": 2}},
    }
    note = observations_note(record)
    assert note.startswith("60 of 120 cells were left out: 38 cut by the image border, ")
    assert "20 smaller than 40 and 2 too long (over 3). Large cells touch" in note


def test_a_malformed_or_missing_table_is_refused(tmp_path: Path) -> None:
    folder = feature_output(tmp_path)
    _marked(folder, applicability_rows=7)
    with pytest.raises(DescriptionRefused, match="records 7") as refused:
        _read(folder)
    assert refused.value.code == EXPORT_MALFORMED
    _marked(folder, applicability_rows="three")
    with pytest.raises(DescriptionRefused, match="applicability_rows") as refused:
        _read(folder)
    assert refused.value.code == EXPORT_MALFORMED
    for record in ({"applicability_rows": 0}, {"applicability_rows": None}):
        _marked(folder, **record)
        if record["applicability_rows"] is None:  # no number recorded at all
            path = folder / "coverage" / SET
            known = {k: v for k, v in coverage_record(folder).items() if k != "applicability_rows"}
            write_coverage(path, known)
            write_manifest(folder)
        with pytest.raises(DescriptionRefused, match="has 3 rows, and .* records 0") as refused:
            _read(folder)
        assert refused.value.code == EXPORT_MALFORMED
    _marked(folder, feature="volume")
    with pytest.raises(DescriptionRefused, match="volume") as refused:
        _read(folder)
    assert refused.value.code == EXPORT_MALFORMED
    _marked(folder)
    (folder / "coverage" / SET / "applicability.csv").unlink()
    with pytest.raises(DescriptionRefused) as refused:
        _read(folder)
    assert refused.value.code == EXPORT_MISSING


def test_the_report_opens_with_what_was_not_measured(tmp_path: Path) -> None:
    folder = feature_output(tmp_path)
    _marked(folder)
    result = run_folder(folder, tmp_path / "out", settings=SETTINGS)
    said = "Only measured values count: 3 values"
    for name in ("report_short.txt", "report_full.txt", "report.html"):
        text = (Path(result.output) / name).read_text(encoding="utf-8")
        assert said in " ".join(text.split()), name


def test_a_readout_without_a_measured_value_is_refused(tmp_path: Path) -> None:
    folder = feature_output(tmp_path)
    everything = len(pd.read_csv(folder / "coverage" / SET / "objects.csv"))
    _marked(folder, n=everything)
    with pytest.raises(Exception, match="holds no value in any row"):
        run_folder(folder, tmp_path / "out", check=True, settings=json.loads(json.dumps(SETTINGS)))
