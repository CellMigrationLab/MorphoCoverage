"""The card on the images and the cells per field (owner, 25 December 2026).

preprocessing's findings reach the report through the feature output and are listed in a card.
They wait for a preprocessing that writes them, so the tests that read the file are skipped with
an older one. The cells per field need no file.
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
from _helpers_html import _tables
from morphobricks_preprocessing import ENTRY_FILENAME, EntryError

from morphocoverage.described import DescriptionRefused
from morphocoverage.workflows import Setup, _entry_input, cli, entry, html_report, report
from morphocoverage.workflows._before_compare import (
    NOT_PASSED_ON,
    OUTLINES,
    Findings,
    Listed,
    finding_rows,
    findings_text,
    size_note,
    with_findings,
)
from morphocoverage.workflows._cells_per_field import lost_cells
from morphocoverage.workflows._entry_export import FINDINGS_FILE
from morphocoverage.workflows._entry_input import FeatureTable, table_findings
from morphocoverage.workflows._html_fields import images_body
from morphocoverage.workflows._results import Report
from morphocoverage.workflows.answers import conditions, images
from morphocoverage.workflows.answers.words import Words
from morphocoverage.workflows.table_input import load_table

MISSING = Listed("Many cells may have no outline in drug", where="drug")
LIGHT = Listed("The light is uneven in DAPI")
UNKNOWN = images.TEXT.answers["not known"]
NOT_CHECKED = "Not checked: whether the outlines fit the images."
# How the page names the finding that the feature output passes on, after what was measured.
NO_OUTLINE = "without an outline"
NOTE = "The control is not marked in the images"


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


def test_far_fewer_cells_per_field_are_said_with_both_numbers() -> None:
    lost = lost_cells(_results({"ctrl": [1440, 1400, 1480], "drug": [130, 120, 140]}))
    assert lost == {"drug": ("drug", "ctrl", 13.0, 144.0)}
    assert conditions.per_field(Words(), lost["drug"]) == (
        "Cells per field: 13 in drug, 144 in ctrl. The treatment itself can cause this, or "
        "missing or cut outlines: look at the images first."
    )


def test_the_cells_per_field_of_several_conditions_stand_in_one_sentence() -> None:
    said = conditions.per_field(Words(), ("a", "ctrl", 17, 143), ("b", "ctrl", 14, 143))
    assert said.startswith("Cells per field: 17 in a and 14 in b, 143 in ctrl. The treatment")


def test_conditions_with_the_same_answer_are_named_together() -> None:
    row = {"feature": "area", "compared": "fewer than 3 repeats", "repeats": 1, "candidate": None}
    row |= {"result": "", "donors": 0, "control_donors": 0}
    held = [
        conditions.Group(name, name, pd.DataFrame([row | {"condition": name}]), False)
        for name in ("a", "b", "c")
    ]
    (said,) = conditions.together(Words(), held)
    assert said.startswith("a, b and c, each: Not known: 1 repeat holds both the condition and its")


def test_far_more_cells_are_found_too() -> None:
    cells = {"ctrl": [100, 100], "a": [300, 300], "b": [20, 20]}
    lost = lost_cells(_results(cells))
    assert lost == {"a": ("a", "ctrl", 30.0, 10.0), "b": ("b", "ctrl", 2.0, 10.0)}


@pytest.mark.parametrize(
    ("cells", "unit"),
    [
        ({"ctrl": [100, 100], "drug": [51, 51]}, "cell"),  # less than twice
        ({"ctrl": [400, 100], "drug": [50, 110]}, "cell"),  # not in every repeat
        ({"ctrl": [100, 100], "drug": [20, 20]}, "patch"),  # not outlined objects
        ({"ctrl": [10, 10], "drug": [4, 4]}, "cell"),  # one or fewer a field
    ],
)
def test_nothing_is_said_otherwise(cells, unit) -> None:
    assert lost_cells(_results(cells, unit)) == {}


def test_no_cell_at_all_in_a_condition_is_said() -> None:
    lost = lost_cells(_results({"ctrl": [100, 100], "drug": [0, 0]}))
    assert lost == {"drug": ("drug", "ctrl", 0.0, 10.0)}


# --- the card ----------------------------------------------------------------------------------


def _report() -> Report:
    from morphocoverage.retrospective import MicroscopistReport

    document = MicroscopistReport(
        profile=pd.DataFrame(), sections={}, inputs={}, statuses={}, headlines={}
    )
    return Report(results={}, document=document, setup=None)


def test_findings_are_kept_for_the_page_and_change_no_answer_of_the_text_report() -> None:
    given = _report()
    assert with_findings(given, None) is given
    for found in (Findings((MISSING,), ()), NOT_PASSED_ON):
        result = with_findings(given, found)
        assert result.results["findings"] is found and result.document is given.document


def test_the_card_lists_every_finding_and_what_was_not_checked() -> None:
    found = Findings((MISSING, LIGHT), (NOT_CHECKED,), "run_1/report.html")
    (text,) = findings_text(found, Words())
    said = " ".join(text.split())
    assert "To check: 2 things." in said
    assert MISSING.title in said and LIGHT.title in said and OUTLINES in said
    view, details = (html.unescape(re.sub("<[^>]+>", " ", part)) for part in images_body(
        found, Words()
    ))  # fmt: skip
    assert MISSING.title in view and LIGHT.title in view
    assert "in the preprocessing report: run_1/report.html" in view
    assert "What was not checked" in details and OUTLINES in details


def test_the_other_notes_are_named_and_never_counted() -> None:
    """preprocessing lists apart what cannot look like a difference between conditions."""
    notes = (
        Listed("The control is not marked"),
        Listed("Few whole outlines", "few_whole_outlines", "drug", ("drug/a.tif",)),
    )
    for listed, answer in (((), "Nothing to check."), ((MISSING,), "To check: 1 thing.")):
        found = Findings(listed, (), others=notes)
        said = " ".join(findings_text(found, Words())[0].split())
        view, details = images_body(found, Words())
        assert answer in said and "whole outlines" not in view
        for text in (said, details):
            assert "Other notes of the preprocessing report" in text
            assert notes[0].title in text and "Few whole outlines (a.tif)" in text
    assert "Other notes" not in "".join(images_body(Findings((MISSING,), ()), Words()))


def test_a_known_code_is_named_by_what_was_measured() -> None:
    found = Findings((Listed("x", "outlines_missing", "drug"),), ())
    ((what, where, _),) = finding_rows(found, Words("nucleus", "nuclei"))
    assert (what, where) == ("Nuclei without an outline", ["drug"])


def test_nothing_found_is_never_said_as_nothing_wrong() -> None:
    found = Findings((), (NOT_CHECKED,))
    (text,) = findings_text(found, Words())
    assert "Nothing to check. Not everything could be checked" in " ".join(text.split())
    view, details = images_body(found, Words())
    assert view == "" and "What was not checked" in details
    assert findings_text(None, Words()) == findings_text(NOT_PASSED_ON, Words()) == []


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
    for said in (LIGHT.title, NOT_CHECKED, "To check: 1 thing."):
        assert page.count(said) == 1


# --- pixel sizes, beside the numbers -----------------------------------------------------------

DIFFER, NONE = Listed("x", "different_pixel_sizes"), Listed("x", "missing_pixel_size")


@pytest.mark.parametrize(
    ("listed", "units", "feature", "begins"),
    [
        ((DIFFER,), {"area": "um^2", "speed": "1"}, None, "area: The images do not all have the"),
        ((NONE,), {"area": "px^2", "speed": "px"}, None, "area and speed: Not every image has a"),
        ((DIFFER, NONE), {"area": "um^2"}, "area", "area: The images do not all have the"),
        ((DIFFER,), None, None, "Areas and lengths: The images do not all have the"),
        ((DIFFER,), {"area": "um^2"}, "speed", None),  # no pixel size enters it
        ((DIFFER,), {"area": "1"}, None, None),
        ((DIFFER,), None, "area", None),  # not known: said once, for all
        ((MISSING,), {"area": "um^2"}, None, None),
    ],
)
def test_a_pixel_size_warning_names_the_numbers_it_enters(listed, units, feature, begins) -> None:
    setup = SimpleNamespace(columns=("area", "speed"), units=units)
    said = size_note(Findings(listed, ()), setup, feature)
    assert said == "" if begins is None else said.startswith(f'<p class="note">⚠️ {begins}')
    assert size_note(None, setup) == size_note(NOT_PASSED_ON, setup) == ""


def test_the_pixel_size_warning_stands_beside_the_numbers_and_changes_none(tmp_path) -> None:
    objects, fovs = _tables()
    setup = Setup(
        readout="area",
        features=("area", "speed"),
        control={"condition": "ctrl"},
        observation_unit="cell",
        units={"area": "um^2", "speed": "1"},
    )
    plain, pages = report(objects, fovs, setup), {}
    for name, found in (("plain", Findings((), ())), ("warned", Findings((DIFFER,), ()))):
        result = with_findings(plain, found)
        page = html_report(result, objects, fovs, tmp_path / name).read_text(encoding="utf-8")
        pages[name] = page[: page.index('id="files-data"')]
    note = size_note(Findings((DIFFER,), ()), setup)
    assert note not in pages["plain"]
    cards = re.split(r'(?=<section[^>]* id=")', pages["warned"])
    held = {re.search(r'id="([^"]+)', c).group(1): c.count(note) for c in cards if note in c}
    assert held == {"conditions": 2, "plan": 1}  # above every feature, and under area's figure
    for name in ("tests_across_repeats.csv", "answers.csv"):
        plain_csv, warned = (tmp_path / side / "figures" / name for side in pages)
        if plain_csv.exists():
            assert plain_csv.read_bytes() == warned.read_bytes()


# --- through the entry -----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _with_file(root, conditions, *, digest: str | None = None, older: bool = False):
    """A feature output that passes on one finding, recorded as MorphoFeature records it."""
    module = pytest.importorskip("morphobricks_preprocessing.report_findings")
    source = feature_output(root)
    finding = module.ReportFinding("outlines_missing", MISSING.title, conditions, (), (), ())
    note = module.ReportFinding("no_control_marked", NOTE)
    found = module.ReportFindings((finding,), (NOT_CHECKED,), (note,))
    content = module.findings_json(found, "0" * 64).encode("utf-8")
    content = b'{"findings_version": "1"}' if older else content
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
        assert NO_OUTLINE in said and OUTLINES in said and "To check: 1 thing." in said
        assert NOTE in said
    assert NOTE in page
    record = json.loads((result.output / ENTRY_FILENAME).read_text(encoding="utf-8"))
    assert FINDINGS_FILE in record["run_folder"]["tables"]


def test_a_findings_file_that_is_not_the_one_recorded_is_refused(tmp_path) -> None:
    source = _with_file(tmp_path, None, digest="0" * 64)
    with pytest.raises((EntryError, DescriptionRefused), match=FINDINGS_FILE):
        entry.run_folder(source, settings=SETTINGS)


@pytest.mark.parametrize("route", ["a feature output", "a feature table"])
def test_the_findings_of_an_older_preprocessing_are_said_as_lost_in_every_output(
    tmp_path, route
) -> None:
    """The report is made, and the page, both text reports and the terminal warn (owner, 1 January
    2027)."""
    source, settings = _with_file(tmp_path, None, older=True), SETTINGS
    if route == "a feature table":
        source, settings = _table_beside(tmp_path / "table", older=True), TABLE_SETTINGS
    file, output = tmp_path / "settings.json", tmp_path / "out"
    file.write_text(json.dumps(settings), encoding="utf-8")
    command = ["run", str(source), "--settings", str(file), "--output", str(output)]
    lost = images.TEXT.said["lost"]
    for _ in ("made", "reused"):
        with pytest.warns(UserWarning, match=re.escape(lost)):
            assert cli.main(command) == 0
    page = html.unescape((output / "report.html").read_text(encoding="utf-8"))
    page = page[: page.index('id="files-data"')]
    assert UNKNOWN in page and page.count(lost) == 1 and "it is of version '1'" in page
    assert "How to check the images" in page and NO_OUTLINE not in page
    for name in ("report_short.txt", "report_full.txt"):
        said = " ".join((output / name).read_text(encoding="utf-8").split())
        assert said.count(lost) == 1 and images.TEXT.title in said


def _page(result) -> str:
    page = (result.output / "report.html").read_text(encoding="utf-8")
    return html.unescape(page[: page.index('id="files-data"')])


def _table_beside(root, digest: str | None = None, *, older: bool = False):
    """A feature table in the output of the program that measured it, with its findings."""
    source = _with_file(root, None, digest=digest, older=older)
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


def test_the_findings_beside_a_measured_table_reach_its_report(tmp_path) -> None:
    table = _table_beside(tmp_path)
    result = entry.run_folder(table, settings=TABLE_SETTINGS, output=tmp_path / "out")
    page = _page(result)
    assert page.index('id="glance"') < page.index('id="before-compare"')
    assert NO_OUTLINE in page and OUTLINES in page and UNKNOWN not in page
    record = json.loads((result.output / ENTRY_FILENAME).read_text(encoding="utf-8"))
    assert FINDINGS_FILE in record["run_folder"]["tables"]


def test_findings_that_are_not_the_tables_own_are_not_known_and_nothing_is_refused(
    tmp_path,
) -> None:
    table = _table_beside(tmp_path, digest="0" * 64)
    page = _page(entry.run_folder(table, settings=TABLE_SETTINGS, output=tmp_path / "out"))
    assert UNKNOWN in page and "is not the one its record lists" in page
    assert NO_OUTLINE not in page


@pytest.mark.parametrize(
    ("harm", "said"),
    [
        ("another version", "of the table's output cannot be read (it is of version '0'"),
        ("damaged", "of the table's output cannot be read (it is not UTF-8 JSON)"),
        ("cut off", "of the table's output cannot be read (it is not UTF-8 JSON)"),
        ("deleted", "of the table's output is no longer there"),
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
    assert digests == {} and not found.listed and found.lost == (images.TEXT.said["lost"],)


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
    assert "of the table's output cannot be read (" in found.unknown and digests == {}
    assert str(tmp_path) not in found.unknown and FINDINGS_FILE in found.unknown


def test_a_table_in_a_folder_of_its_own_brings_the_findings_of_the_output_above(tmp_path) -> None:
    table = _table_beside(tmp_path)
    record = table.parent / ENTRY_FILENAME
    beside = table_findings(FeatureTable(table), load_table(table, TABLE_SETTINGS))
    below = table.parent / "objects" / table.name
    below.parent.mkdir()
    table.rename(below)
    listed = json.loads(record.read_text(encoding="utf-8"))
    listed["outputs"][f"objects/{below.name}"] = listed["outputs"].pop(table.name)
    record.write_text(json.dumps(listed), encoding="utf-8")
    found = table_findings(FeatureTable(below), load_table(below, TABLE_SETTINGS))
    assert found == beside and found[1]


def test_a_table_moved_away_from_its_record_brings_no_findings(tmp_path) -> None:
    table = _table_beside(tmp_path)
    table.write_text(table.read_text() + "drug,r3,drugr39,1.0\n")
    page = _page(entry.run_folder(table, settings=TABLE_SETTINGS, output=tmp_path / "out"))
    assert UNKNOWN in page and NO_OUTLINE not in page
