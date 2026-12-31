"""The entry on a feature table (MorphoBricks-Spec ADR 0007, amendment of 5 December 2026, T1-T13,
accepted 6 December 2026).

A table in fiberfeatures' column layout (``_helpers_table``: ``features.csv`` with a ``channel``
column and its ``fovs.csv``) goes through ``morphocoverage run`` once per module; the other tests
check, load or refuse tables without computing a report, except the table of another tool
(T13 b), reported once.
"""

from __future__ import annotations

import base64
import html
import importlib
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers_entry import SETTINGS as OUTPUT_SETTINGS
from _helpers_entry import certain_identity, feature_output
from _helpers_table import (
    CHANNELS,
    EMPTY_FEATURE,
    FEATURES,
    OTHER_COLUMNS,
    TABLE_READ,
    TABLE_RUN,
    TABLE_SETTINGS,
    fiber_table,
    fiber_tables,
    other_tool_table,
)
from morphobricks_preprocessing import EntryError, file_sha256

import morphocoverage
from morphocoverage import _brick_settings as brick
from morphocoverage import _statistics_roles as roles
from morphocoverage import described
from morphocoverage import settings as mcs
from morphocoverage.data_check import DataCheck
from morphocoverage.retrospective.overview import UNKNOWN_EMPTY
from morphocoverage.workflows import entry
from morphocoverage.workflows._before_compare import NOT_PASSED_ON, with_findings
from morphocoverage.workflows._entry_input import REBUILT_NOTE
from morphocoverage.workflows._entry_settings import declaration, given_values
from morphocoverage.workflows._guided_tables import TEXT_IDENTITY
from morphocoverage.workflows._html_card import card
from morphocoverage.workflows._report_steps import REBUILT_LIMIT
from morphocoverage.workflows.cli import main
from morphocoverage.workflows.retrospective import report
from morphocoverage.workflows.scan import Declared, scan_declared, scan_design
from morphocoverage.workflows.table_input import check_table, load_table

REFUSALS = (EntryError, described.DescriptionRefused)
COMMON = TABLE_RUN
DROPPED_NOTE = f"Feature columns that hold no value in any row were dropped: {EMPTY_FEATURE}."
UNUSED = "Columns that are not used: sample_id, image_id, channel_id and labels_file."
UNUSED_NOTE = f"{UNUSED} The analysis does not look at them: every row counts, whatever they say."


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    """The installed code's identity, certain (the suite runs from the source tree)."""
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _settings_file(folder: Path, settings: dict, name: str = "settings.toml") -> Path:
    return brick.save_settings(settings, folder / name)


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """``morphocoverage run features.csv --settings ...`` on the fiberfeatures-like table (T13 a),
    computed once: the table and the output folder."""
    root = tmp_path_factory.mktemp("table")
    table = fiber_table(root / "run")
    settings = _settings_file(root, TABLE_SETTINGS)
    patch = pytest.MonkeyPatch()
    patch.setattr(entry, "brick_identity", certain_identity)
    try:
        assert main(["run", str(table), "--settings", str(settings)]) == 0
    finally:
        patch.undo()
    return table, table.parent / "features__morphocoverage"


def _record(output: Path) -> dict:
    return json.loads((output / "morphobricks_entry.json").read_text(encoding="utf-8"))


def _refused(code: str, run, *args, **kwargs) -> Exception:
    with pytest.raises(REFUSALS) as caught:
        run(*args, **kwargs)
    assert caught.value.code == code, str(caught.value)
    return caught.value


def _nothing_written(folder: Path, before: set[str]) -> None:
    assert {p.name for p in folder.iterdir()} == before
    assert not list(folder.glob("*__morphocoverage"))


# --- T13 a: fiberfeatures' table through the command line equals report in Python -------------


def _python_tables(table: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The same tables read with pandas alone: the collagen rows, the channel column and the
    empty feature removed, the identity columns as text."""
    text = dict.fromkeys(TEXT_IDENTITY, str)
    objects = pd.read_csv(table, dtype=text)
    objects = objects.loc[objects["channel"] == "collagen"].drop(columns=["channel", EMPTY_FEATURE])
    fovs = pd.read_csv(table.parent / "fovs.csv", dtype=text)
    return objects.reset_index(drop=True), fovs


def test_a_fiberfeatures_table_run_equals_report_in_python(ran) -> None:
    table, output = ran
    objects, fovs = _python_tables(table)
    scan = scan_design(objects, fovs, observation_unit="cell")
    setup = scan.setup("nematic_order", features=tuple(FEATURES), control=COMMON["control"])
    result = report(scan.objects, scan.fovs, setup, integrity=True)
    result = with_findings(result, NOT_PASSED_ON)  # what the entry adds: no findings came
    for name, detail in (("report_short.txt", "short"), ("report_full.txt", "full")):
        expected = f"{DROPPED_NOTE}\n\n{UNUSED_NOTE}\n\n{result.summary(detail=detail)}\n"
        assert (output / name).read_text(encoding="utf-8") == expected


def test_the_output_is_next_to_the_table_and_holds_the_report(ran) -> None:
    table, output = ran
    assert output == table.parent / f"{table.stem}__morphocoverage"
    names = {p.name for p in output.iterdir()}
    assert {"report.html", "report_short.txt", "scan.txt", "settings_used.toml"} <= names
    assert "24 fields, 1 without cells" in (output / "report_short.txt").read_text()


def test_the_entry_run_names_both_roles_and_labels_each_test(ran) -> None:
    """Decision 69 on the entry route: the report, the page and feature_discovery.csv carry
    the roles from ``_statistics_roles``."""
    _, output = ran
    full = " ".join((output / "report_full.txt").read_text(encoding="utf-8").split())
    assert roles.comparing_observations("cells") in full and roles.REPRODUCIBILITY_ROLE in full
    page = (output / "report.html").read_text(encoding="utf-8")
    assert "Paired t-test on the biological repeat means: reproducibility" in page
    files = json.loads(re.search(r'id="files-data">(.*?)</script>', page).group(1))
    data = base64.b64decode(files["figures/feature_discovery.csv"][1])
    table = pd.read_csv(io.BytesIO(data))
    assert list(table.columns[-2:]) == [roles.EVIDENCE_COLUMN, roles.EVIDENCE_NOTE_COLUMN]
    expected = roles.evidence_level(table["passes"], table["confirmed"])
    assert table[roles.EVIDENCE_COLUMN].tolist() == expected.tolist()
    notes = roles.evidence_note(table, 3).tolist()
    assert table[roles.EVIDENCE_NOTE_COLUMN].fillna("").tolist() == notes


def test_the_record_holds_each_files_digest_and_the_table_settings(ran) -> None:
    table, output = ran
    record = _record(output)
    digests = {"observations": table, "fovs": table.parent / "fovs.csv"}
    assert record["run_folder"]["tables"] == {
        role: file_sha256(path) for role, path in digests.items()
    }
    assert record["run_folder"]["input_kind"] == "feature_table"
    assert record["run_folder"]["plane_histograms"] == {}
    assert record["run_folder"]["fovs_from_observations"] is False
    assert record["run_folder"]["dropped_feature_columns"] == [EMPTY_FEATURE]
    assert record["source"]["path"] == str(table.resolve())
    assert record["source"]["input_kind"] == "feature_table"
    settings = record["settings"]
    assert settings["entry.select"] == {
        "value": {"channel": "collagen"},
        "source": "given",
        "affects_values": True,
    }
    assert settings["entry.fovs"]["value"] == "fovs.csv"
    assert "entry.object_set" not in settings


def test_a_moved_table_is_reused_and_a_changed_byte_is_another_identity(ran, tmp_path) -> None:
    table, output = ran
    moved = tmp_path / "moved"
    moved.mkdir()
    for name in ("features.csv", "fovs.csv"):
        shutil.copy(table.parent / name, moved / name)
    again = entry.run_folder(moved / "features.csv", output, settings=TABLE_SETTINGS)
    assert again.reused
    with open(moved / "fovs.csv", "a", encoding="utf-8") as handle:
        handle.write("\n")
    before = sorted(p.name for p in output.iterdir())
    error = _refused(
        "ENTRY_OUTPUT_EXISTS",
        entry.run_folder,
        moved / "features.csv",
        output,
        settings=TABLE_SETTINGS,
    )
    assert "run_folder.tables.fovs" in error.subjects
    assert sorted(p.name for p in output.iterdir()) == before  # refused before any write


# --- T13 b: a table from another tool, mapped with [entry.columns] -----------------------------


@pytest.fixture(scope="module")
def other(tmp_path_factory):
    """Another tool's table, its columns mapped, no FOV table and no control, run once."""
    root = tmp_path_factory.mktemp("other")
    table = other_tool_table(root)
    common = {k: v for k, v in COMMON.items() if k != "control"}
    settings = {"entry": {**common, "features": FEATURES, "columns": OTHER_COLUMNS}}
    patch = pytest.MonkeyPatch()
    patch.setattr(entry, "brick_identity", certain_identity)
    try:
        path = _settings_file(root, settings)
        assert main(["run", str(table), "--settings", str(path)]) == 0
    finally:
        patch.undo()
    return table, root / "measurements__morphocoverage"


def test_a_table_of_another_tool_runs_through_its_mapping(other) -> None:
    _, output = other
    record = _record(output)
    assert record["settings"]["entry.columns"]["value"] == OTHER_COLUMNS
    assert set(record["run_folder"]["tables"]) == {"observations"}
    text = (output / "report_short.txt").read_text(encoding="utf-8")
    assert "2 conditions (control, drugA), 3 biological repeats" in text


def test_without_a_fov_table_the_report_says_empty_fields_are_not_counted(other) -> None:
    _, output = other
    assert _record(output)["run_folder"]["fovs_from_observations"] is True
    text = (output / "report_short.txt").read_text(encoding="utf-8")
    assert text.startswith(REBUILT_NOTE)
    assert "138 cells in 23 fields" in text  # the empty field of the FOV table is not there


@pytest.mark.parametrize(("fixture", "rebuilt"), [("other", True), ("ran", False)])
def test_a_rebuilt_fov_table_keeps_its_provenance_through_report_and_page(
    request, fixture, rebuilt
) -> None:
    """T5 (review bn B4): no FOV file against a real FOV file with an empty field. The rebuilt
    table is never passed on as the acquisition's: the report's data check warns as without
    one, its overview says the empty fields are unknown (not none), every answer is read with
    the undercounted-effort note, and the page says all of it; the real one counts its empty
    field and says none of it."""
    output = request.getfixturevalue(fixture)[1]
    assert _record(output)["run_folder"]["fovs_from_observations"] is rebuilt
    full = (output / "report_full.txt").read_text(encoding="utf-8")
    short = (output / "report_short.txt").read_text(encoding="utf-8")
    page = (output / "report.html").read_text(encoding="utf-8")
    unknown = UNKNOWN_EMPTY.lstrip(", ")
    for text in (" ".join(full.split()), " ".join(short.split())):
        assert (REBUILT_LIMIT in text) is rebuilt
        assert (unknown in text) is rebuilt
        assert "none empty" not in text  # the real table has an empty field; the rebuilt, unknown
    assert ("No FOV table was given" in full) is rebuilt
    assert (html.escape(REBUILT_LIMIT) in " ".join(page.split())) is rebuilt
    assert (html.escape(unknown) in page) is rebuilt
    if not rebuilt:  # the acquisition's empty field, counted
        assert "1 without cells" in " ".join(short.split())
    scan = (output / "scan.txt").read_text(encoding="utf-8")
    assert ("Add a FOV table" in scan) is rebuilt


def _strict_json(text: str) -> object:
    """``text`` as JSON, refusing ``NaN`` and the like (``json.dumps``' non-standard words)."""

    def refuse(word: str) -> None:
        raise AssertionError(f"not JSON: {word}")

    return json.loads(text, parse_constant=refuse)


@pytest.mark.parametrize(("fixture", "rebuilt"), [("other", True), ("ran", False)])
def test_the_answers_and_the_pages_data_serialise_without_an_unknown_count(
    request, fixture, rebuilt
) -> None:
    """#688: ``morphocoverage_answers.json`` and every JSON block of the page read as standard
    JSON, rebuilt FOV table or given; no unknown count is written as the text ``<NA>``. The
    answers say the FOV table only when one was given (``fovs_checksum``, ``null`` rebuilt)
    and the page carries the same answers, byte for byte."""
    output = request.getfixturevalue(fixture)[1]
    answers = (output / "morphocoverage_answers.json").read_text(encoding="utf-8")
    assert "<NA>" not in answers
    checksum = _strict_json(answers)["dataset"]["fovs_checksum"]
    assert (checksum is None) is rebuilt
    page = (output / "report.html").read_text(encoding="utf-8")
    blocks = re.findall(r'<script type="application/json" id="([^"]+)">(.*?)</script>', page)
    assert "files-data" in dict(blocks)
    for name, block in blocks:  # the page writes "<" as \u003c: read, then looked at
        assert "<NA>" not in json.dumps(_strict_json(block)), name
    files = _strict_json(dict(blocks)["files-data"])
    carried = base64.b64decode(files["morphocoverage_answers.json"][1]).decode("utf-8")
    assert carried == answers


def test_the_data_check_of_a_rebuilt_fov_table_warns_as_without_one(tmp_path) -> None:
    """``check_tables(..., fovs_from_observations=True)``, as the scan and the report call it
    on a rebuilt table: the warning of no FOV table, the rows said rebuilt; unchanged without."""
    from morphocoverage import check_tables

    loaded = load_table(fiber_table(tmp_path), TABLE_SETTINGS)
    args = (loaded.objects, loaded.fovs)
    kwargs = {"feature_cols": list(loaded.feature_columns), "observation_unit": "cell"}
    given = check_tables(*args, **kwargs)
    rebuilt = check_tables(*args, **kwargs, fovs_from_observations=True)
    titles = [p.title for p in rebuilt.warnings]
    assert titles == ["No FOV table was given.", *(p.title for p in given.warnings)]
    assert "rebuilt from the observations" in rebuilt.understood[0]
    assert "rebuilt" not in given.understood[0]
    scanned = scan_design(loaded.objects, None, observation_unit="cell").data_check
    assert any(p.title == "No FOV table was given." for p in scanned.warnings)


def test_without_a_control_the_comparison_is_not_applicable(other) -> None:
    text = (other[1] / "report_short.txt").read_text(encoding="utf-8")
    assert "Do the features differ between conditions? — Not known: no control was named" in text
    assert "Not applicable: no control is declared" in text


# --- T5, T7 on the page: the notes of the text reports, from the same source (#673) ----------


def _notes_card(notes: list[str]) -> str:
    said = "".join(f"<p>{html.escape(note)}</p>" for note in notes)
    return card("input-notes", view=said)


@pytest.mark.parametrize(
    ("fixture", "said", "not_said"),
    [("ran", DROPPED_NOTE, REBUILT_NOTE), ("other", REBUILT_NOTE, DROPPED_NOTE)],
)
def test_the_page_says_the_notes_the_text_reports_start_with(
    request, fixture, said, not_said
) -> None:
    """A rebuilt FOV table (T5) or a dropped empty column (T7) is said on the page as in
    report_short.txt and report_full.txt, word for word; a case that did not occur is not."""
    output = request.getfixturevalue(fixture)[1]
    page = (output / "report.html").read_text(encoding="utf-8")
    for name in ("report_short.txt", "report_full.txt"):
        assert (output / name).read_text(encoding="utf-8").startswith(f"{said}\n")
    assert _notes_card([said])[: -len("</section>")] in page  # first, others may follow
    assert html.escape(not_said) not in page
    assert page.index('id="glance"') < page.index('id="input-notes"')


def test_both_notes_are_on_the_page_in_the_text_reports_order(tmp_path) -> None:
    """Both cases at once: the page's card holds the entry's notes (``table_notes``), in order,
    each as said (no report is computed: the card is built from the prepared notes)."""
    page = importlib.import_module("morphocoverage.workflows.html_report")
    table = fiber_table(tmp_path)
    settings = {"entry": {**TABLE_RUN, "select": {"channel": "collagen"}}}
    source = entry.open_input(table)
    with pytest.warns(UserWarning, match="FOV table reconstructed from observations"):
        prepared = entry.prepare(source, entry.resolve_settings(source, settings))
    assert prepared.notes == (REBUILT_NOTE, DROPPED_NOTE, UNUSED_NOTE)
    markup, _ = page._notes_card(prepared.notes)
    assert 0 < markup.index(html.escape(REBUILT_NOTE)) < markup.index(html.escape(DROPPED_NOTE))
    assert page._notes_card(()) is None


def test_an_unmapped_near_miss_is_refused_with_the_mapping_line(tmp_path) -> None:
    table = other_tool_table(tmp_path)
    columns = {k: v for k, v in OTHER_COLUMNS.items() if k != "biological_repeat"}
    settings = {"entry": {**COMMON, "features": FEATURES, "columns": columns}}
    found = check_table(table, settings)
    assert not found.ok
    assert '[entry.columns] biological_repeat = "Biological Replicate"' in found.summary()
    error = _refused(described.TABLES_REFUSED, load_table, table, settings)
    assert "Biological Replicate" in str(error)


# --- T1, T11 and T13 c: what the path is, every refusal before anything is written ------------


def test_a_path_that_is_neither_input_is_refused_naming_both(tmp_path) -> None:
    folder = tmp_path / "experiment_MorphoBricks_Preprocessing"
    folder.mkdir()
    for path in (folder, tmp_path / "nothing.csv"):
        error = _refused(described.INPUT_MISSING, entry.run_folder, path, settings=TABLE_SETTINGS)
        assert "feature output" in str(error) and "feature table" in str(error)
    _nothing_written(tmp_path, {folder.name})


def _broken(tmp_path: Path, kind: str) -> tuple[Path, dict]:
    """A table and settings that one T11 refusal stops."""
    table = fiber_table(tmp_path)
    settings = json.loads(json.dumps(TABLE_SETTINGS))
    if kind == "xlsx":
        table = table.rename(table.with_suffix(".xlsx"))
    elif kind == "unparseable":
        table.write_bytes(b"condition,x\n\xff\xfe\x00 not text\n")
    elif kind == "mapped":
        settings["entry"]["columns"] = {"condition": "Treatment"}
    elif kind == "selected":
        settings["entry"]["select"] = {"stain": "collagen"}
    elif kind == "fovs":
        settings["entry"]["fovs"] = "acquired.csv"
    elif kind == "tables":  # the channel column neither selected nor grouped
        del settings["entry"]["select"]
    elif kind == "collision":  # mapped onto a column the table has, then selected (bn B2)
        features = pd.read_csv(table)
        features["Treatment"] = features["condition"]
        features.to_csv(table, index=False)
        settings["entry"]["columns"] = {"condition": "Treatment"}
        settings["entry"]["select"] = {"channel": "collagen", "condition": "control"}
    elif kind == "feature_collision":  # a named feature mapped onto another feature
        settings["entry"]["columns"] = {"nematic_order": "linearity_mean"}
    elif kind == "header":  # a column name twice, which pandas would rename "x.1"
        lines = table.read_text(encoding="utf-8").split("\n", 1)
        table.write_text(lines[0].replace("linearity_mean", "nematic_order") + "\n" + lines[1])
    return table, settings


@pytest.mark.parametrize(
    ("kind", "code", "named"),
    [
        ("xlsx", described.TABLE_UNREADABLE, "Save the sheet as CSV"),
        ("unparseable", described.TABLE_UNREADABLE, "cannot be read as csv"),
        ("mapped", described.TABLE_UNREADABLE, "condition = 'Treatment'"),
        ("selected", described.TABLE_UNREADABLE, "'stain'"),
        ("fovs", described.TABLE_UNREADABLE, "acquired.csv"),
        ("tables", described.TABLES_REFUSED, "entry.select = {channel"),
        ("collision", "ENTRY_SETTING_INVALID", "condition = 'Treatment'"),
        ("feature_collision", "ENTRY_SETTING_INVALID", "nematic_order = 'linearity_mean'"),
        ("header", described.TABLE_UNREADABLE, "names a column twice: ['nematic_order']"),
    ],
)
def test_each_refusal_comes_before_anything_is_computed_or_written(
    tmp_path, capsys, kind, code, named
) -> None:
    table, settings = _broken(tmp_path, kind)
    before = {p.name for p in tmp_path.iterdir()}
    error = _refused(code, entry.run_folder, table, settings=settings)
    assert named in str(error)
    if kind != "tables":  # a data problem is check_table's DataCheck, not a refusal
        assert named in str(_refused(code, check_table, table, settings))
    path = _settings_file(tmp_path.parent, settings, f"{kind}.toml")
    for command in ("run", "check"):
        assert main([command, str(table), "--settings", str(path)]) == 1
        assert json.loads(capsys.readouterr().err.splitlines()[-1])["code"] == code
    _nothing_written(tmp_path, before)


# --- T2: the formats, never sniffed, identity columns as text ---------------------------------


def test_csv_tsv_tab_and_parquet_load_the_same_tables(tmp_path) -> None:
    pytest.importorskip("pyarrow")
    table = fiber_table(tmp_path / "csv")
    features, fovs = (
        pd.read_csv(p, dtype=dict.fromkeys(TEXT_IDENTITY, str))
        for p in (
            table,
            table.parent / "fovs.csv",
        )
    )
    written = {}
    for suffix in (".tsv", ".tab", ".parquet"):
        folder = tmp_path / suffix[1:]
        folder.mkdir()
        fovs_name = f"fovs{suffix}"
        if suffix == ".parquet":
            features.to_parquet(folder / f"features{suffix}")
            fovs.to_parquet(folder / fovs_name)
        else:
            features.to_csv(folder / f"features{suffix}", sep="\t", index=False)
            fovs.to_csv(folder / fovs_name, sep="\t", index=False)
        settings = {"entry": {**TABLE_SETTINGS["entry"], "fovs": fovs_name}}
        written[suffix] = load_table(folder / f"features{suffix}", settings)
    reference = load_table(table, TABLE_SETTINGS)
    for loaded in written.values():
        pd.testing.assert_frame_equal(loaded.objects, reference.objects)
        pd.testing.assert_frame_equal(loaded.fovs, reference.fovs)


def test_the_format_is_named_never_sniffed(tmp_path) -> None:
    table = fiber_table(tmp_path)
    text = table.rename(table.with_suffix(".txt"))
    _refused(described.TABLE_UNREADABLE, check_table, text, TABLE_SETTINGS)
    named = {"entry": {**TABLE_SETTINGS["entry"], "format": "csv"}}
    assert check_table(text, named).ok
    tsv = {"entry": {**TABLE_SETTINGS["entry"], "format": "tsv"}}
    error = _refused(described.TABLE_UNREADABLE, check_table, text, tsv)
    assert "'channel'" in str(error)  # a CSV read as TSV is one column: refused, not guessed


def test_identity_columns_are_read_as_text(tmp_path) -> None:
    features, fovs = fiber_tables()
    features["technical_repeat"] = fovs["technical_repeat"] = "01"
    features.to_csv(tmp_path / "features.csv", index=False)
    fovs.to_csv(tmp_path / "fovs.csv", index=False)
    loaded = load_table(tmp_path / "features.csv", TABLE_SETTINGS)
    assert set(loaded.objects["technical_repeat"]) == set(loaded.fovs["technical_repeat"]) == {"01"}


# --- T3: the keys; a table is one object set -------------------------------------------------


def test_an_object_set_with_a_table_and_a_table_section_with_an_export_are_invalid(
    tmp_path,
) -> None:
    table = fiber_table(tmp_path / "t")
    settings = {"entry": {**TABLE_SETTINGS["entry"], "object_set": "Cells"}}
    for run in (check_table, load_table):
        error = _refused("ENTRY_SETTING_INVALID", run, table, settings)
        assert error.subjects == ("entry.object_set",)
    _refused("ENTRY_SETTING_INVALID", entry.run_folder, table, settings=settings, check=True)
    source = feature_output(tmp_path)
    with_table = {"entry": {**OUTPUT_SETTINGS["entry"], "select": {"channel": "collagen"}}}
    error = _refused(
        "ENTRY_SETTING_INVALID", entry.run_folder, source, settings=with_table, check=True
    )
    assert error.subjects == ("entry.select",)


# --- T4: columns mapped before validation ----------------------------------------------------


def test_mapped_columns_are_renamed_and_recorded(tmp_path) -> None:
    table = other_tool_table(tmp_path)
    common = {**COMMON, "features": FEATURES, "control": {"condition": "control"}}
    settings = {"entry": {**common, "columns": OTHER_COLUMNS}}
    loaded = load_table(table, settings)
    assert dict(loaded.mapped) == OTHER_COLUMNS
    assert set(OTHER_COLUMNS) <= set(loaded.objects.columns)
    assert not set(OTHER_COLUMNS.values()) & set(loaded.objects.columns)
    twice = {**OTHER_COLUMNS, "fov_id": "ImageNumber"}
    error = _refused(
        "ENTRY_SETTING_INVALID", load_table, table, {"entry": {**common, "columns": twice}}
    )
    assert "more than one name" in str(error)


# --- T5: the FOV table -----------------------------------------------------------------------


def test_the_fov_table_counts_empty_fields_and_without_it_they_vanish(tmp_path) -> None:
    table = fiber_table(tmp_path)
    given = load_table(table, TABLE_SETTINGS)
    settings = {"entry": {**TABLE_RUN, "select": {"channel": "collagen"}}}
    with pytest.warns(UserWarning, match="FOV table reconstructed from observations"):
        rebuilt = load_table(table, settings)
    assert not given.fovs_from_observations and rebuilt.fovs_from_observations
    assert (len(given.fovs), len(rebuilt.fovs)) == (24, 23)
    assert any("No FOV table was given" in p.title for p in rebuilt.check.warnings)
    same = load_table(
        table,
        {"entry": {**settings["entry"], "select": {"channel": "collagen"}}},
        fovs=(table.parent / "fovs.csv"),
    )
    assert len(same.fovs) == 24
    both = {"entry": {**TABLE_SETTINGS["entry"], "fovs": "other.csv"}}
    _refused("ENTRY_SETTING_INVALID", load_table, table, both, fovs=table.parent / "fovs.csv")


def test_a_rebuilt_fov_table_is_scanned_as_no_fov_table(tmp_path) -> None:
    """Without entry.fovs the scan is the library's on no FOV table: it says to add one, and a
    table carrying condition_id gets no control guessed from its condition names (#631)."""
    table = fiber_table(tmp_path)
    settings = {"entry": {**TABLE_RUN, "select": {"channel": "collagen"}}}
    source = entry.open_input(table)
    values = entry.resolve_settings(source, settings)
    with pytest.warns(UserWarning, match="FOV table reconstructed from observations"):
        prepared = entry.prepare(source, values)
    with pytest.warns(UserWarning, match="FOV table reconstructed from observations"):
        objects = load_table(table, settings).objects
    told = Declared(
        feature_cols=[f for f in COMMON["features"] if f != EMPTY_FEATURE],
        control=COMMON["control"],
        observation_unit="cell",
    )
    expected = scan_declared(objects, None, told)  # the declared control and features (bn FILE)
    assert prepared.scan.summary() == expected.summary()
    assert "Add a FOV table" in prepared.scan.summary()
    assert "named like a control" not in prepared.scan.summary()


# --- T6: rows of several channels ------------------------------------------------------------


def test_select_keeps_the_rows_of_one_channel_and_records_it(tmp_path) -> None:
    table = fiber_table(tmp_path)
    loaded = load_table(table, TABLE_SETTINGS)
    rows = len(fiber_tables()[0]) // len(CHANNELS)
    assert len(loaded.objects) == rows and "channel" not in loaded.objects.columns
    assert set(loaded.objects["c"]) == {0}  # a data-format column, kept
    assert dict(loaded.selected) == {"channel": "collagen"}
    wrong = {"entry": {**TABLE_SETTINGS["entry"], "select": {"channel": "x"}}}
    error = _refused("ENTRY_SETTING_INVALID", load_table, table, wrong)
    assert "'collagen', 'nuclei'" in str(error)


def test_group_cols_analyse_each_channel_apart(tmp_path) -> None:
    features = fiber_tables()[0].drop(columns="c")  # a tool that names its channels only
    features.to_csv(tmp_path / "features.csv", index=False)
    settings = {"entry": {**TABLE_RUN, "group_cols": ["channel"]}}
    loaded = load_table(tmp_path / "features.csv", settings)
    assert loaded.group_cols == ("channel",)
    assert set(loaded.fovs["channel"]) == set(CHANNELS)
    told = Declared(observation_unit="cell", group_cols=["channel"])
    scan = scan_declared(loaded.objects, loaded.fovs, told)
    assert scan.data_check.ok and scan.settings["group_cols"][-1] == "channel"


# --- T7: a feature column with no value ------------------------------------------------------


def test_an_empty_feature_is_dropped_and_listed_and_missing_values_are_kept(tmp_path) -> None:
    loaded = load_table(fiber_table(tmp_path), TABLE_SETTINGS)
    assert loaded.dropped == (EMPTY_FEATURE,)
    assert loaded.feature_columns == tuple(FEATURES)
    assert EMPTY_FEATURE not in loaded.objects.columns
    assert loaded.objects["entropy_mean"].isna().sum() == 1  # kept, never imputed
    assert np.isfinite(loaded.objects["nematic_order"]).all()


def test_an_empty_readout_is_an_invalid_setting(tmp_path) -> None:
    table = fiber_table(tmp_path)
    settings = {"entry": {**TABLE_SETTINGS["entry"], "readout": EMPTY_FEATURE}}
    error = _refused("ENTRY_SETTING_INVALID", entry.run_folder, table, settings=settings)
    assert error.subjects == ("entry.readout",)


# --- T8: two public functions ----------------------------------------------------------------


def test_check_table_returns_every_problem_and_load_table_raises_them(tmp_path) -> None:
    assert morphocoverage.check_table is check_table and morphocoverage.load_table is load_table
    assert {"check_table", "load_table"} <= set(morphocoverage.__all__)
    features, fovs = fiber_tables()
    features.drop(columns="condition").to_csv(tmp_path / "features.csv", index=False)
    fovs.drop(columns="condition").to_csv(tmp_path / "fovs.csv", index=False)
    found = check_table(tmp_path / "features.csv", TABLE_SETTINGS)
    assert isinstance(found, DataCheck) and not found.ok
    error = _refused(
        described.TABLES_REFUSED, load_table, tmp_path / "features.csv", TABLE_SETTINGS
    )
    for problem in found.errors:
        assert problem.title in str(error)


def _check_json(check: DataCheck) -> dict:
    """``check_table``'s ``DataCheck`` as the command line prints it."""
    return {
        "ok": check.ok,
        "understood": list(check.understood),
        "problems": [
            {"level": p.level, "title": p.title, "where": p.where, "fix": p.fix, "code": p.code}
            for p in check.problems
        ],
        "summary": check.summary(detail="full"),
    }


# The settings check_table reads (#674): the keys that say how to read the table and the ones
# it names;
# neither aim nor readout nor observation_unit.
CHECK_SETTINGS = {
    "entry": {"features": COMMON["features"], "control": COMMON["control"], **TABLE_READ},
}


def test_check_on_the_command_line_prints_check_table_and_writes_nothing(tmp_path, capsys) -> None:
    table = fiber_table(tmp_path / "t")
    settings = _settings_file(tmp_path, CHECK_SETTINGS)
    assert main(["check", str(table), "--settings", str(settings)]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found == {
        "output": str(table.parent / "features__morphocoverage"),
        "check": _check_json(check_table(table, CHECK_SETTINGS)),
    }
    assert found["check"]["ok"] and "MorphoCoverage data check" in found["check"]["summary"]
    _nothing_written(table.parent, {"features.csv", "fovs.csv"})


@pytest.mark.parametrize(
    ("settings", "ok"), [(CHECK_SETTINGS, True), ({"entry": TABLE_READ}, False)]
)
def test_the_entrys_check_of_a_table_is_check_table_without_the_run_settings(
    tmp_path, settings, ok
) -> None:
    """T8 (#674): the check needs no aim, readout or observation unit, and returns the very
    DataCheck check_table returns (without features, its "No feature column" error)."""
    table = fiber_table(tmp_path / "t")
    result = entry.run_folder(table, settings=settings, check=True)
    assert result.check == check_table(table, settings)
    assert result.check.ok is ok and not result.reused and dict(result.record) == {}
    assert result.output == table.parent / "features__morphocoverage"
    _nothing_written(table.parent, {"features.csv", "fovs.csv"})
    _refused("ENTRY_SETTING_MISSING", entry.run_folder, table, settings=settings)


def test_a_table_that_fails_its_check_is_shown_by_both_routes(tmp_path, capsys) -> None:
    """A failing check is returned, never raised, by the Python route; the command line prints
    the same check, then refuses as run would (coverage_tables_refused, exit 1)."""
    table = fiber_table(tmp_path / "t")
    settings = {  # the channel not selected
        "entry": {"features": COMMON["features"], "control": COMMON["control"], "fovs": "fovs.csv"}
    }
    expected = check_table(table, settings)
    assert not expected.ok
    assert entry.run_folder(table, settings=settings, check=True).check == expected
    path = _settings_file(tmp_path, settings)
    assert main(["check", str(table), "--settings", str(path)]) == 1
    out, err = capsys.readouterr()
    assert json.loads(out)["check"] == _check_json(expected)  # each problem, for a program
    assert expected.summary(detail="full") in err
    refusal = json.loads(err.splitlines()[-1])
    assert refusal["code"] == described.TABLES_REFUSED
    assert refusal["message"] == f"{table.resolve()}: {expected.summary(detail='full')}"
    _nothing_written(table.parent, {"features.csv", "fovs.csv"})


def test_the_check_of_a_table_takes_an_earlier_outputs_settings(ran) -> None:
    table, output = ran
    result = entry.run_folder(table, settings=output, check=True)
    assert result.check == check_table(table, TABLE_SETTINGS)


# --- L27 (owner decision 18 of 7 December 2026): an earlier output of the other input kind ----


def test_a_table_outputs_settings_replayed_on_a_feature_output_are_refused_by_check_and_run(
    ran, tmp_path
) -> None:
    """The earlier output read a table: its table's keys are named, never dropped."""
    _, output = ran
    source = feature_output(tmp_path)
    for check in (True, False):
        error = _refused(
            "ENTRY_SETTING_INVALID", entry.run_folder, source, settings=output, check=check
        )
        # its features and unit are not this export's either: refused as given ones would be
        assert {"entry.fovs", "entry.select"} <= set(error.subjects)
        assert "delete entry.fovs, entry.select there" in str(error)
    assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]


def _replayed(monkeypatch, recorded: dict) -> None:
    """An earlier output whose record holds ``recorded`` (``entry._given``'s second part)."""
    monkeypatch.setattr(entry, "_given", lambda settings: (None, dict(recorded)))


def test_a_feature_outputs_settings_replayed_on_a_table_are_refused_by_check_and_run(
    tmp_path, monkeypatch
) -> None:
    table = fiber_table(tmp_path / "t")
    recorded = {f"entry.{k}": v for k, v in {**COMMON, "object_set": "Cells", "n_jobs": 1}.items()}
    _replayed(monkeypatch, recorded)
    for check in (True, False):
        error = _refused(
            "ENTRY_SETTING_INVALID", entry.run_folder, table, settings=tmp_path, check=check
        )
        assert error.subjects == ("entry.object_set",)
        assert "delete entry.object_set there" in str(error)
    _nothing_written(table.parent, {"features.csv", "fovs.csv"})


@pytest.mark.parametrize(
    ("key", "value"),
    [("entry.features", "nematic_order"), ("entry.aim", "anything"), ("entry.unknown", 1)],
)
def test_recorded_settings_are_checked_as_given_ones_by_check_and_run(
    tmp_path, monkeypatch, key, value
) -> None:
    table = fiber_table(tmp_path / "t")
    recorded = {f"entry.{k}": v for k, v in COMMON.items()}
    recorded |= {f"entry.{k}": v for k, v in TABLE_READ.items()}
    _replayed(monkeypatch, {**recorded, key: value})
    for check in (True, False):
        error = _refused(
            "ENTRY_SETTING_INVALID", entry.run_folder, table, settings=tmp_path, check=check
        )
        assert error.subjects == (key,) and "recorded by the earlier output" in str(error)


def test_the_check_of_a_table_still_refuses_a_setting_of_the_wrong_type(tmp_path) -> None:
    table = fiber_table(tmp_path / "t")
    wrong = {**CHECK_SETTINGS, "entry": {**CHECK_SETTINGS["entry"], "features": "x"}}
    error = _refused("ENTRY_SETTING_INVALID", entry.run_folder, table, settings=wrong, check=True)
    assert error.subjects == ("entry.features",)


@pytest.mark.parametrize("check", [True, False])
def test_all_the_features_of_a_table_is_refused_as_it_does_not_list_them(tmp_path, check) -> None:
    table = fiber_table(tmp_path / "t")
    every = {**CHECK_SETTINGS, "entry": {**CHECK_SETTINGS["entry"], "features": "all"}}
    error = _refused("ENTRY_SETTING_INVALID", entry.run_folder, table, settings=every, check=check)
    assert "a table does not say which columns are features. Name each one." in str(error)


# --- T8, RE1: check refuses what run would refuse (repeats that cannot be paired) -------------


def _without_repeat_group(root: Path) -> Path:
    """The fiberfeatures-like table whose two tables hold ``biological_repeat`` without
    ``repeat_group`` (a MorphoFeature run's top-level ``fovs.parquet``, for one)."""
    table = fiber_table(root)
    for name in ("features.csv", "fovs.csv"):
        frame = pd.read_csv(root / name)
        frame.drop(columns="repeat_group").to_csv(root / name, index=False)
    return table


def test_check_warns_of_repeats_that_cannot_be_paired_as_run_screens_them(tmp_path, capsys) -> None:
    """A control with biological repeats but no repeat_group: check and run agree (Spec T13).
    Owner decision 68 (which amends 59): check warns, with the code, and run writes the report
    with the exploratory screen, the paired test across repeats skipped."""
    table = _without_repeat_group(tmp_path / "t")
    found = entry.run_folder(table, settings=CHECK_SETTINGS, check=True).check
    assert found.ok and not found.errors
    (problem,) = [p for p in found.warnings if "paired" in p.title]
    assert "(repeat_group_absent)" in problem.title
    assert "has no 'repeat_group' column" in problem.fix
    path = _settings_file(tmp_path, CHECK_SETTINGS)
    assert main(["check", str(table), "--settings", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["check"]["ok"] is True
    output = entry.run_folder(table, settings=TABLE_SETTINGS).output
    text = (output / "report_full.txt").read_text(encoding="utf-8")
    assert "Exploratory screen only (repeat_group_absent)" in text


def _without_control(settings: dict) -> dict:
    return {"entry": {key: value for key, value in settings["entry"].items() if key != "control"}}


def test_a_table_with_condition_ids_and_no_repeat_group_runs_without_a_control(tmp_path) -> None:
    """condition_id without repeat_group: with no control, check said ok and run crashed
    ("results from different acquisitions cannot be assembled"), as the analyses read the folder
    labels and the overview the IDs (decision 60, Spec T13). Now run writes the report. With a
    control check warns and run screens the conditions (repeat_group_absent, decision 68)."""
    table = _without_repeat_group(tmp_path / "t")
    assert "condition_id" in pd.read_csv(table.parent / "fovs.csv").columns
    assert check_table(table, _without_control(CHECK_SETTINGS)).ok
    output = entry.run_folder(table, settings=_without_control(TABLE_SETTINGS)).output
    assert (output / "report.html").is_file()
    assert "drug_a" in (output / "report_full.txt").read_text(encoding="utf-8")
    shutil.rmtree(output)
    found = check_table(table, CHECK_SETTINGS)
    assert found.ok and [p for p in found.warnings if "(repeat_group_absent)" in p.title]


def _declaring(settings: dict, columns: dict) -> dict:
    return {"entry": {**settings["entry"], "columns": columns}}


@pytest.mark.parametrize("renamed", [False, True], ids=["as named", "mapped too"])
def test_the_folder_labels_are_declared_as_the_repeat_groups_in_the_settings(
    tmp_path, renamed
) -> None:
    """Owner decision 68: a table with ``biological_repeat`` and no ``repeat_group`` was refused
    with a control, and the fix was to edit the file, since one column could not be mapped to
    two names. ``repeat_group`` mapped to the biological repeat's own column declares the folder
    labels as the repeat groups: explicit, recorded with the mapping, never inferred."""
    table = _without_repeat_group(tmp_path / "t")
    column = "biological_repeat"
    if renamed:  # another tool's name for the repeat, mapped to both names
        column = "Experiment"
        for name in ("features.csv", "fovs.csv"):
            frame = pd.read_csv(tmp_path / "t" / name)
            frame.rename(columns={"biological_repeat": column}).to_csv(
                tmp_path / "t" / name, index=False
            )
    columns = {"repeat_group": column, **({"biological_repeat": column} if renamed else {})}
    undeclared = {"biological_repeat": column} if renamed else {}
    found = check_table(table, _declaring(CHECK_SETTINGS, undeclared))
    (unpaired,) = [p for p in found.warnings if "paired" in p.title]
    assert "(repeat_group_absent)" in unpaired.title  # nothing is inferred
    assert "[entry.columns]" in unpaired.fix
    declared = check_table(table, _declaring(CHECK_SETTINGS, columns))
    assert declared.ok and not [p for p in declared.warnings if "paired" in p.title]
    loaded = load_table(table, _declaring(TABLE_SETTINGS, columns))
    for frame in (loaded.objects, loaded.fovs):
        assert frame["repeat_group"].tolist() == frame["biological_repeat"].tolist()
    assert dict(loaded.mapped) == columns  # the declaration, in the run record


def test_a_declared_repeat_group_never_writes_over_the_tables_own(tmp_path) -> None:
    table = fiber_table(tmp_path / "t")  # holds repeat_group
    settings = _declaring(TABLE_SETTINGS, {"repeat_group": "biological_repeat"})
    error = _refused("ENTRY_SETTING_INVALID", load_table, table, settings)
    assert error.subjects == ("entry.columns",) and "of its own" in str(error)
    twice = _declaring(TABLE_SETTINGS, {"condition": "channel", "technical_repeat": "channel"})
    assert "mapped to more than one name" in str(
        _refused("ENTRY_SETTING_INVALID", load_table, table, twice)
    )


def test_check_passes_the_same_table_with_its_repeat_groups(tmp_path) -> None:
    table = fiber_table(tmp_path / "t")
    assert entry.run_folder(table, settings=CHECK_SETTINGS, check=True).check.ok
    assert check_table(table, CHECK_SETTINGS).ok


def test_the_page_of_a_report_whose_repeats_cannot_be_paired_is_written(tmp_path) -> None:
    """In Python, report() on tables without repeat_group compares nothing and says why; its
    page is written too (with 3 features the maps were normalised to the control, which paired
    the repeats and raised repeat_group_absent while the page was built). The conditions are
    named by their condition_id, unpaired too (decision 60)."""
    from morphocoverage.workflows import Setup, html_report

    objects, fovs = _python_tables(_without_repeat_group(tmp_path / "t"))
    scan = scan_design(objects, fovs, observation_unit="cell")
    assert "repeat_group" not in scan.fovs.columns and len(FEATURES) >= 3
    setup = Setup(
        readout="nematic_order",
        features=tuple(FEATURES),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    result = report(scan.objects, scan.fovs, setup)
    assert "repeat_group_absent" in result.summary(detail="full")
    html_report(result, scan.objects, scan.fovs, tmp_path / "page")
    assert (tmp_path / "page" / "report.html").is_file()


def test_several_controls_in_the_settings_are_checked_and_run_on_a_table(tmp_path) -> None:
    """The check refused the forms of several controls the ``Setup`` takes ("gives a column
    several values"), and the run with it (#833)."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "condition": condition,
            "biological_repeat": repeat,
            "repeat_group": repeat,
            "position_id": f"p{field}",
            "score": 10.0 + number + rng.normal(),
        }
        for number, condition in enumerate(["ctrl_a", "drug_a", "ctrl_b", "drug_b"])
        for repeat in ("r1", "r2", "r3")
        for field in range(4)
    ]
    table = tmp_path / "features.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    given = {"aim": "population", "features": ["score"], "readout": "score"}
    forms = (
        {"ctrl_a": {"one": "drug_a"}, "ctrl_b": {"two": "drug_b"}},
        {"ctrl_a": ["drug_a"], "ctrl_b": ["drug_b"]},
    )
    for form in forms:
        settings = {"entry": {**given, "observation_unit": "image", "control": {"condition": form}}}
        check = check_table(table, settings)
        assert check.ok, check.summary()
    output = entry.run_folder(table, settings=settings).output
    rows = pd.read_csv(output / "figures" / "tests_across_repeats.csv")
    text = (output / "report_full.txt").read_text(encoding="utf-8")
    assert len(rows) and "drug_a vs ctrl_a" in text and "drug_b vs ctrl_b" in text
    spelled = {"ctrl_a": ["drug_x"], "ctrl_b": ["drug_b"]}
    wrong = {"entry": {**settings["entry"], "control": {"condition": spelled}}}
    (error,) = check_table(table, wrong).errors
    assert "not in the tables" in error.title and "drug_x" in error.where


# --- the settings, read from [entry] --------------------------------------------------------------


def test_each_key_given_in_entry_is_read_from_there(tmp_path) -> None:
    """Every key of ``[entry]``, written in a file, is a given value of that key."""
    values = {
        "object_set": "Cells",
        "images": "prepared",
        "aim": "population",
        "features": ["x"],
        "readout": "x",
        "observation_unit": "cell",
        "control": {"condition": "ctrl"},
        "control_parents": {"ctrl": "ctrl0"},
        "master_control": "ctrl0",
        "positive": {"condition": "drug"},
        "fingerprint_tolerance": 0.2,
        "rare_label": "mitotic",
        "new_kinds": True,
        "scales": {"x": "ratio"},
        "design": "unpaired",
        "targets": {"drug": ["t1"]},
        "n_jobs": 2,
        "format": "csv",
        "fovs": "fovs.csv",
        "columns": {"condition": "Treatment"},
        "group_cols": ["channel"],
        "select": {"channel": "collagen"},
    }
    assert {f"entry.{key}" for key in values} == {
        k for k in declaration() if k.startswith("entry.")
    }
    path = brick.save_settings({"entry": values}, tmp_path / "settings.toml")
    given, problems = given_values(path)
    assert problems == []
    assert given == {f"entry.{key}": value for key, value in values.items()}


@pytest.mark.parametrize("check", [True, False])
def test_an_unknown_setting_is_refused_with_the_known_names(tmp_path, capsys, check) -> None:
    """In a file, a mapping or a ``--set``; the names of 0.3 (``[common]``, ``[table]``) alike."""
    table = fiber_table(tmp_path / "t")
    old = {"common": TABLE_RUN, "table": TABLE_READ}
    for settings in (old, _settings_file(tmp_path, old)):
        error = _refused("ENTRY_SETTING_INVALID", entry.run_folder, table, settings=settings)
        assert "unknown section" in str(error) or "is not a setting" in str(error)
        assert all(key in str(error) for key in declaration())
    command = [("check" if check else "run"), str(table), "--set", 'common.aim="population"']
    assert main(command) == 1
    refusal = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert refusal["code"] == "ENTRY_SETTING_INVALID" and "entry.aim" in refusal["fix"]
    assert sorted(p.name for p in table.parent.iterdir()) == ["features.csv", "fovs.csv"]


def test_the_run_records_and_writes_its_settings_in_entry(ran) -> None:
    _, output = ran
    record = _record(output)["settings"]
    assert {key.split(".", 1)[0] for key in record} == {"entry"}
    assert record["entry.fovs"]["source"] == "given" and record["entry.aim"]["source"] == "given"
    used = mcs.load_settings(output / entry.SETTINGS_USED)
    assert used["common"] == {} and used["entry"]["select"] == {"channel": "collagen"}


def test_fovs_and_select_are_read_from_entry_with_the_tables(ran, tmp_path) -> None:
    """Without ``entry.fovs`` the FOV table is rebuilt: the record and the report say so."""
    table, output = ran
    rebuilt = {"entry": {k: v for k, v in TABLE_SETTINGS["entry"].items() if k != "fovs"}}
    source = entry.open_input(table)
    values = entry.resolve_settings(source, rebuilt)
    with pytest.warns(UserWarning, match="FOV table reconstructed"):
        prepared = entry.prepare(source, values)
    assert prepared.run_folder["fovs_from_observations"] is True
    assert _record(output)["run_folder"]["fovs_from_observations"] is False
    unselected = {"entry": {k: v for k, v in TABLE_SETTINGS["entry"].items() if k != "select"}}
    found = entry.run_folder(table, tmp_path / "out", settings=unselected, check=True).check
    assert not found.ok  # the channel neither selected nor grouped


def test_design_is_read_from_entry_with_the_tables(ran, tmp_path) -> None:
    table, _ = ran
    unpaired = {"entry": {**TABLE_SETTINGS["entry"], "design": "unpaired"}}
    result = entry.run_folder(table, tmp_path / "unpaired", settings=unpaired)
    design = result.record["settings"]["entry.design"]
    assert (design["value"], design["source"]) == ("unpaired", "given")
    text = (result.output / "report_full.txt").read_text(encoding="utf-8")
    assert 'design = "unpaired"' in text
