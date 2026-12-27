"""The box "Check first" and the line on the cells per field (owner, 25 December 2026).

preprocessing's findings reach the report through the feature output: listed in a box, and no
green answer on the conditions they name. They wait for a preprocessing that writes them, so the
tests that read the file are skipped with an older one. The line on the cells per field needs no
file.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest
from _helpers_entry import SETTINGS, certain_identity, feature_output
from morphobricks_preprocessing import ENTRY_FILENAME, EntryError

from morphocoverage._style import Status
from morphocoverage.described import DescriptionRefused
from morphocoverage.workflows import Setup, _entry_input, entry, html_report, report
from morphocoverage.workflows._before_compare import (
    NOT_KNOWN,
    NOT_PASSED_ON,
    OUTLINES,
    Checks,
    Findings,
    Listed,
    findings_text,
    first_card,
    with_findings,
)
from morphocoverage.workflows._cells_per_field import lost_cells
from morphocoverage.workflows._entry_export import FINDINGS_FILE
from morphocoverage.workflows._entry_input import FeatureTable, table_findings
from morphocoverage.workflows._html_render import chip
from morphocoverage.workflows._results import Report
from morphocoverage.workflows.table_input import load_table

MISSING = Listed("Many cells may have no outline in drug", frozenset({"drug"}))
LIGHT = Listed("The light is uneven in DAPI", frozenset())
UNKNOWN = "Not known: the results of preprocessing were not given."
NOT_CHECKED = "Not checked: whether the outlines fit the images."


# --- the cells per field ---------------------------------------------------------------------


def _results(cells: dict[str, list[int]], unit: str = "cell", fields: int = 10) -> dict:
    """Results holding what the line reads: cells per condition and repeat, against "ctrl"."""
    rows = [
        {"condition": name, "biological_repeat": f"r{i}", "fields": fields, "objects": n}
        for name, counts in cells.items()
        for i, n in enumerate(counts)
    ]
    settings = {
        "condition_col": "condition",
        "repeat_col": "biological_repeat",
        "observation_unit": unit,
    }
    table = pd.DataFrame(
        [{"condition": name, "control_condition": "ctrl"} for name in cells if name != "ctrl"]
    )
    overview = SimpleNamespace(layout=pd.DataFrame(rows), settings=settings)
    return {"overview": overview, "contrast": SimpleNamespace(table=table)}


def test_far_fewer_cells_per_field_are_said_with_the_repeats() -> None:
    said = lost_cells(_results({"ctrl": [1440, 1400, 1480], "drug": [130, 120, 140]}))
    assert said == (
        "Outlined cells per field: about 13 in drug and 144 in ctrl, 11 times fewer, lower in 3 "
        "of 3 repeats. Missing outlines can cause this: check them first."
    )


def test_far_more_cells_are_said_too_and_three_conditions_are_named() -> None:
    cells = {"ctrl": [100, 100], "a": [300, 300], "b": [20, 20], "c": [500, 500], "d": [30, 30]}
    said = lost_cells(_results(cells)) or ""
    assert "about 50 in c and 10 in ctrl, 5.0 times more, higher in 2 of 2 repeats" in said
    assert said.count(" in ctrl") == 3 and "; and 1 more. Missing" in said
    assert " in a and" not in said  # the farthest first: b and c (5 times), d (3.3 times)


def test_the_last_sentence_fits_more_cells_and_both_directions() -> None:
    more = lost_cells(_results({"ctrl": [100, 100], "a": [300, 300]})) or ""
    assert more.endswith("Cells cut into pieces can cause this: check the outlines first.")
    both = lost_cells(_results({"ctrl": [100, 100], "a": [300, 300], "b": [20, 20]})) or ""
    assert "Missing outlines, or cells cut into pieces, can cause this" in both


@pytest.mark.parametrize(
    ("cells", "unit"),
    [
        ({"ctrl": [100, 100], "drug": [51, 51]}, "cell"),  # less than twice
        ({"ctrl": [400, 100], "drug": [50, 110]}, "cell"),  # not in every repeat
        ({"ctrl": [100, 100], "drug": [20, 20]}, "patch"),  # not outlined objects
        ({"ctrl": [10, 10], "drug": [4, 4]}, "cell"),  # one or fewer a field
    ],
)
def test_the_line_is_silent_otherwise(cells, unit) -> None:
    assert lost_cells(_results(cells, unit)) is None


def test_no_cell_at_all_in_a_condition_is_said_without_a_ratio() -> None:
    said = lost_cells(_results({"ctrl": [100, 100], "drug": [0, 0]})) or ""
    assert "about 0 in drug and 10 in ctrl, lower in 2 of 2 repeats." in said


# --- the box and the answers -----------------------------------------------------------------


def _report(conditions: Status = Status.OK) -> Report:
    from morphocoverage.retrospective import MicroscopistReport

    document = MicroscopistReport(
        profile=pd.DataFrame(),
        sections={},
        inputs={},
        statuses={"overview": Status.OK, "conditions": conditions},
        headlines={"overview": "data checks: no warning", "conditions": "4 of 23 reproducible"},
    )
    results = _results({"ctrl": [100, 100], "drug": [90, 90]})
    return Report(results=results, document=document, setup=None)


def test_a_finding_on_a_compared_condition_leaves_no_green_answer() -> None:
    document = with_findings(_report(), Findings((LIGHT, MISSING), ())).document
    assert document.statuses["conditions"] is Status.CAUTION
    assert document.statuses["overview"] is Status.CAUTION
    said = document.headlines["conditions"]
    assert said == (
        "Many cells may have no outline in drug, and 1 more thing to solve first (see Before you "
        "compare): the difference may come from them. 4 of 23 reproducible"
    )
    assert "Differs, but check first" in chip(Status.CAUTION, "conditions", said)


def test_other_findings_change_the_answer_on_the_data_only() -> None:
    """Something to solve first leaves no green "The data" (owner, 26 December 2026)."""
    given = _report()
    assert with_findings(given, None).document is given.document
    other = (("Outlines missing in other", frozenset({"other"})),)
    for found in (Findings((LIGHT,), (NOT_CHECKED,)), Findings(other, ())):
        document = with_findings(given, found).document
        assert document.statuses["overview"] is Status.CAUTION
        assert document.headlines["overview"].endswith("preprocessing: 1 thing to solve first")
        assert document.statuses["conditions"] is Status.OK
        assert document.headlines["conditions"] == given.document.headlines["conditions"]


def test_an_answer_that_is_not_green_is_left() -> None:
    document = with_findings(_report(Status.NOT_ASSESSED), Findings((MISSING,), ())).document
    assert document.statuses["conditions"] is Status.NOT_ASSESSED
    assert document.headlines["conditions"] == "4 of 23 reproducible"


def _card(found: Findings) -> tuple[Status, str]:
    status, body, _ = first_card(found, Checks((), (), ()), "nuclei", "nucleus", "")
    return status, html.unescape(re.sub("<[^>]+>", " ", body))


def test_the_card_lists_every_finding_and_what_was_not_checked() -> None:
    found = Findings((MISSING, LIGHT), (NOT_CHECKED,), "run_1/report.html")
    (text,) = findings_text(found)
    said = " ".join(text.split())
    assert "Preprocessing found 2 things to solve before" in said
    assert MISSING[0] in said and LIGHT[0] in said and OUTLINES in said
    status, card = _card(found)
    assert status is Status.CAUTION and "Please check 2 things" in card
    assert (
        "in the preprocessing report: run_1/report.html" in card and "What was not checked" in card
    )


def test_nothing_found_is_never_said_as_nothing_wrong() -> None:
    _, card = _card(Findings((), (NOT_CHECKED,)))
    assert "Nothing to check first in what was looked at" in card and "Please check" not in card
    assert findings_text(None) == []


def test_findings_that_did_not_come_are_said_as_not_known() -> None:
    given = _report()
    document = with_findings(given, NOT_PASSED_ON).document
    assert document.headlines["overview"] == f"data checks: no warning; {NOT_KNOWN}"
    assert document.statuses == given.document.statuses  # no answer changes
    assert document.headlines["conditions"] == given.document.headlines["conditions"]
    assert findings_text(NOT_PASSED_ON) == []


def test_the_page_says_each_sentence_once(tmp_path) -> None:
    rows = [
        {"condition": name, "biological_repeat": "r1", "position_id": f"{name}{f}", "x": 1.0 * i}
        for name, cells in (("ctrl", 30), ("drug", 6))
        for f in range(4)
        for i in range(cells + f)
    ]
    objects = pd.DataFrame(rows).assign(repeat_group="r1")
    fovs = objects.drop(columns="x").drop_duplicates(ignore_index=True)
    setup = Setup(
        readout="x", features=("x",), control={"condition": "ctrl"}, observation_unit="cell"
    )
    result = with_findings(report(objects, fovs, setup), Findings((LIGHT,), (NOT_CHECKED,)))
    page = html_report(result, objects, fovs, tmp_path).read_text(encoding="utf-8")
    page = page[: page.index('id="files-data"')]  # the text reports it carries come after
    assert page.count("Outlined cells per field") == 1
    for said in (LIGHT[0], NOT_CHECKED, "Please check 1 thing"):
        assert page.count(said) == 1


# --- through the entry -----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _with_file(root, conditions, *, digest: str | None = None):
    """A feature output that passes on one finding, recorded as MorphoFeature records it."""
    module = pytest.importorskip("morphobricks_preprocessing.report_findings")
    source = feature_output(root)
    finding = module.ReportFinding("outlines_missing", MISSING[0], conditions, (), (), ())
    found = module.ReportFindings((finding,), (NOT_CHECKED,))
    content = module.findings_json(found, "0" * 64).encode("utf-8")
    (source / FINDINGS_FILE).write_bytes(content)
    record = {
        "identity": "1" * 64,
        "run_folder": {"path": "/data/run_1"},
        "outputs": {FINDINGS_FILE: digest or hashlib.sha256(content).hexdigest()},
    }
    (source / ENTRY_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    return source


def test_a_feature_outputs_findings_reach_the_reports_and_the_identity(tmp_path) -> None:
    result = entry.run_folder(_with_file(tmp_path, None), settings=SETTINGS)
    page = (result.output / "report.html").read_text(encoding="utf-8")
    assert page.index('id="glance"') < page.index('id="before-compare"')
    for name in ("report_short.txt", "report_full.txt"):
        said = " ".join((result.output / name).read_text(encoding="utf-8").split())
        assert MISSING[0] in said and OUTLINES in said
        assert "Preprocessing found 1 thing to solve before" in said
    record = json.loads((result.output / ENTRY_FILENAME).read_text(encoding="utf-8"))
    assert FINDINGS_FILE in record["run_folder"]["tables"]


def test_a_findings_file_that_is_not_the_one_recorded_is_refused(tmp_path) -> None:
    source = _with_file(tmp_path, None, digest="0" * 64)
    with pytest.raises((EntryError, DescriptionRefused), match=FINDINGS_FILE):
        entry.run_folder(source, settings=SETTINGS)


def _page(result) -> str:
    page = (result.output / "report.html").read_text(encoding="utf-8")
    return html.unescape(page[: page.index('id="files-data"')])


def _table_beside(root, digest: str | None = None):
    """A feature table in the output of the program that measured it, with its findings."""
    source = _with_file(root, None, digest=digest)
    rows = [
        {"condition": c, "biological_repeat": r, "image_file": f"{c}{r}{f}", "size": 1.0 * i + f}
        for c in ("ctrl", "drug")
        for r in ("r1", "r2", "r3")
        for f in range(3)
        for i in range(5)
    ]
    table = source / "features.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    record = json.loads((source / ENTRY_FILENAME).read_text(encoding="utf-8"))
    record["outputs"]["features.csv"] = hashlib.sha256(table.read_bytes()).hexdigest()
    (source / ENTRY_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    return table


TABLE_SETTINGS = {
    "entry": {
        "aim": "population",
        "features": ["size"],
        "readout": "size",
        "observation_unit": "cell",
        "control": {"condition": "ctrl"},
    }
}


def test_an_output_without_the_file_says_the_findings_are_not_known(tmp_path) -> None:
    result = entry.run_folder(feature_output(tmp_path), settings=SETTINGS)
    assert UNKNOWN in _page(result)
    assert "no report_findings.json was read with the measurements" in _page(result)
    assert NOT_KNOWN in " ".join((result.output / "report_short.txt").read_text().split())


def test_the_findings_beside_a_measured_table_reach_its_report(tmp_path) -> None:
    table = _table_beside(tmp_path)
    result = entry.run_folder(table, settings=TABLE_SETTINGS, output=tmp_path / "out")
    page = _page(result)
    assert page.index('id="glance"') < page.index('id="before-compare"')
    assert MISSING[0] in page and OUTLINES in page and NOT_KNOWN not in page
    record = json.loads((result.output / ENTRY_FILENAME).read_text(encoding="utf-8"))
    assert FINDINGS_FILE in record["run_folder"]["tables"]


def test_findings_that_are_not_the_tables_own_are_not_known_and_nothing_is_refused(
    tmp_path,
) -> None:
    table = _table_beside(tmp_path, digest="0" * 64)
    page = _page(entry.run_folder(table, settings=TABLE_SETTINGS, output=tmp_path / "out"))
    assert UNKNOWN in page and "is not the one its record lists" in page
    assert MISSING[0] not in page


@pytest.mark.parametrize(
    ("harm", "said"),
    [
        ("another version", "beside the table cannot be read (it is of version '0'"),
        ("damaged", "beside the table cannot be read (it is not UTF-8 JSON)"),
        ("cut off", "beside the table cannot be read (it is not UTF-8 JSON)"),
        ("deleted", "beside the table is no longer there"),
    ],
)
def test_a_findings_file_that_cannot_be_read_is_said_so_never_another_ones(
    tmp_path, harm, said
) -> None:
    table = _table_beside(tmp_path)
    file, record = table.parent / FINDINGS_FILE, table.parent / ENTRY_FILENAME
    content = file.read_bytes()
    file.unlink()
    if harm == "cut off":
        file.write_bytes(content[: len(content) // 2])
    elif harm != "deleted":  # as recorded, and not readable here
        content = b'{"findings_version": "0"}' if harm == "another version" else b"\xff\x00"
        file.write_bytes(content)
        listed = json.loads(record.read_text(encoding="utf-8"))
        listed["outputs"][FINDINGS_FILE] = hashlib.sha256(content).hexdigest()
        record.write_text(json.dumps(listed), encoding="utf-8")
    loaded = load_table(table, TABLE_SETTINGS)
    found, digests = table_findings(FeatureTable(table), loaded)
    assert said in (found.unknown or "") and "its record lists" not in (found.unknown or "")
    assert digests == {} and not found.listed


@pytest.mark.parametrize("harm", ["a folder", "not allowed"])
def test_a_findings_file_not_opened_is_named_without_its_whole_path(
    tmp_path, monkeypatch, harm
) -> None:
    """The page is shared: it never shows where the files are on this computer."""
    table = _table_beside(tmp_path)
    file, loaded = table.parent / FINDINGS_FILE, load_table(table, TABLE_SETTINGS)
    if harm == "a folder":
        file.unlink()
        file.mkdir()
    else:

        def refused(path):
            raise PermissionError(13, "Permission denied", str(path))

        monkeypatch.setattr(_entry_input, "snapshot", refused)
    found, digests = table_findings(FeatureTable(table), loaded)
    assert "beside the table cannot be read (" in found.unknown and digests == {}
    assert str(tmp_path) not in found.unknown and FINDINGS_FILE in found.unknown


def test_a_table_moved_away_from_its_record_brings_no_findings(tmp_path) -> None:
    table = _table_beside(tmp_path)
    table.write_text(table.read_text() + "drug,r3,drugr39,1.0\n")
    page = _page(entry.run_folder(table, settings=TABLE_SETTINGS, output=tmp_path / "out"))
    assert UNKNOWN in page and MISSING[0] not in page
