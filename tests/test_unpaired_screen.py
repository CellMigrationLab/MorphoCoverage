"""Repeats that cannot be paired: the exploratory screen runs, only the paired test is skipped.

Owner decision 68 of 8 December 2026 (which amends decision 59) and decision 77. With a control
and ``biological_repeat`` but no valid ``repeat_group``, the entry refused the tables and
``report`` compared nothing. Now:

- ``report`` runs the exploratory screen with the control kept: each condition against the
  control over the whole table, by the comparison the analyses already make without biological
  repeats (no test of its own), nothing joined by a folder label;
- only the paired test across biological repeats is skipped, and the report says why, with the
  code, wherever it speaks of that test;
- ``check`` warns instead of refusing, by the routine the report pairs with (Spec T13), and the
  entry runs both input forms, an undescribed feature output with ``entry.control`` included;
- the folder names read as the repeat identity are said (decision 77.1);
- a ``repeat_group`` that is not a label still raises (77.3), a repeat group without a control
  is still a warning (77.2), conditions that cannot be named are still refused, and the
  planning workflows still refuse.
"""

from __future__ import annotations

import html
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from _helpers_embedding import KEY, _cells
from _helpers_entry import SETTINGS as OUTPUT_SETTINGS
from _helpers_entry import certain_identity
from _helpers_reports import shared_report
from _helpers_table import TABLE_READ, TABLE_RUN, TABLE_SETTINGS, fiber_table
from test_paired_identity import (
    CONTROL,
    FEATURES,
    _checked,
    _design,
    _setup,
    _undescribed_output,
    _with_empty_field,
)

from morphocoverage import _repeat_checks as rc
from morphocoverage import _repeat_groups as rg
from morphocoverage import _statistics_roles as roles
from morphocoverage import described
from morphocoverage._style import Status
from morphocoverage.sampling_unit import condition_contrast, feature_discovery
from morphocoverage.sampling_unit.reading_text import WHOLE_TABLE, condition_readings
from morphocoverage.workflows import entry, optimise, report, scan_design
from morphocoverage.workflows._html_next import _repeats_line
from morphocoverage.workflows._pairing import UNPAIRED_COLUMN
from morphocoverage.workflows.html_report import html_report
from morphocoverage.workflows.setup import PositiveControl, Setup, default_novelty
from morphocoverage.workflows.table_input import check_table

IDS = {"CTRL": "ctrl", "DrugA": "drug_a"}
TITLE = "The biological repeats cannot be paired to their control"


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    """The installed code's identity, certain (the suite runs from the source tree)."""
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _unpaired(seed: int = 0):
    """The design without ``repeat_group``: the repeats cannot be paired."""
    objects, fovs = _design(seed=seed)
    return objects, fovs.drop(columns="repeat_group")


def _report(objects, fovs, setup=None):
    return shared_report(objects, fovs, _setup(control=CONTROL) if setup is None else setup)


def _whole_tables(objects, fovs):
    """The tables as a caller would write them to compare over the whole table: the conditions
    by ID, the folder an analysis group that is no biological repeat."""
    renamed = {"biological_repeat": UNPAIRED_COLUMN}
    objects = objects.assign(condition=objects["condition"].map(IDS)).rename(columns=renamed)
    fovs = fovs.assign(condition=fovs["condition"].map(IDS)).rename(columns=renamed)
    return objects, fovs.drop(columns="condition_id")


def _page_text(path) -> str:
    markup = path.read_text(encoding="utf-8")
    markup = re.sub(r"<(script|style).*?</\1>", " ", markup, flags=re.DOTALL)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", markup)))


# --- 1. the exploratory screen runs, the control kept ------------------------------------------


def test_the_report_screens_the_conditions_it_cannot_pair():
    """On c6da78e: no ``contrast`` and no ``discovery``, "not compared" under “Do the conditions
    differ?”."""
    result = _report(*_unpaired())
    contrast, discovery = result.results["contrast"], result.results["discovery"]
    assert contrast.settings["control"] == CONTROL  # the control is kept
    assert result.setup.control == CONTROL  # and the declaration recorded is the one given
    cells = contrast.cells.set_index("condition")
    assert cells.index.tolist() == ["drug_a"] and cells.loc["drug_a", "control_condition"] == "ctrl"
    # The cell-level randomization test, with its chance of p <= 0.05 without an effect.
    assert 0 < cells.loc["drug_a", "p_cells"] <= 1
    assert 0.05 < cells.loc["drug_a", "chance_low"] < cells.loc["drug_a", "chance_high"] < 1
    assert set(discovery.tests["feature"]) == set(FEATURES)
    assert discovery.tests["p_cells"].notna().all()


@pytest.mark.parametrize("features", [("area", "load"), ("area",)])
@pytest.mark.parametrize("cells", [1, 6])
@pytest.mark.parametrize("held", ["1234", "5678"])
def test_a_clear_difference_with_no_repeat_paired_is_no_conclusion(features, cells, held, tmp_path):
    """The marker was a green "Differs" when no test across repeats could run: no
    ``repeat_group`` (``1234``), or no repeat that holds both conditions (``5678``)."""
    rng = np.random.default_rng(0)
    rows = [
        {"condition": c, "biological_repeat": f"r{r}", "position_id": f"{c}{r}", "label_id": k}
        | {"area": mean + rng.normal(), "load": 5 + rng.normal()}
        for c, repeats, mean in (("ctrl", "1234", 30), ("KD", held, 10))
        for r in repeats
        for k in range(cells)
    ]
    objects = pd.DataFrame(rows)
    if held == "5678":
        objects["repeat_group"] = objects["biological_repeat"]
    fovs = objects.drop(columns=["label_id", "area", "load"]).drop_duplicates()
    setup = Setup("area", features=features, observation_unit="cell", control={"condition": "ctrl"})
    result = report(objects, fovs, setup)
    assert result.document.statuses["conditions"] is Status.NOT_ASSESSED
    assert "➖ Do the features differ between conditions" in result.summary()
    if cells == 1 and len(features) == 1:
        html_report(result, objects, fovs, tmp_path)
        assert "➖ Not known" in _page_text(tmp_path / "report.html")


def test_a_declared_positive_control_is_never_reported_as_missing(tmp_path):
    """The page said "needs a positive control" although one was declared: without the pairing
    the report drops it, and “Would I see a known effect?” must say that it was not checked, and
    why."""
    objects, fovs = _unpaired()
    declared = {"positive": PositiveControl({"condition": "drug_a"}, fovs_seen=5)}
    result = _report(
        objects, fovs, _setup(control=CONTROL, novelty=default_novelty(FEATURES), **declared)
    )
    document = result.document
    assert document.statuses["controls"] is Status.NOT_ASSESSED
    said = document.headlines["controls"]
    assert said.startswith("Not known: the repeats of drug_a") and rc.ABSENT not in said
    html_report(result, objects, fovs, tmp_path)
    page = _page_text(tmp_path / "report.html")
    assert "needs a positive control" not in page
    assert "name a condition known to change the phenotype" not in page


def test_only_the_paired_test_across_repeats_is_skipped_and_the_reason_is_said():
    result = _report(*_unpaired())
    contrast, discovery = result.results["contrast"], result.results["discovery"]
    assert contrast.repeats.empty and discovery.tests["p_paired"].isna().all()
    assert not discovery.tests["confirmed"].any()
    assert contrast.settings["repeat_col"] is None  # compared over the whole table
    for name in ("contrast", "discovery", "ranking"):
        assert result.results[name].settings["repeats_unpaired"] == rc.ABSENT
    reason = result.not_assessed["conditions"]
    assert reason.startswith(f"exploratory screen only ({rc.ABSENT})")
    # The two roles, in the words of ``_statistics_roles`` (owner decisions 67, 69 and 71): the
    # screen exploratory with its false-positive caveat, the paired test the one skipped.
    assert roles.screen_role("observation") in reason
    assert "it describes the observations imaged and is good for finding candidates" in reason
    assert f"which {roles.REPRODUCIBILITY_ROLE}, was skipped" in reason
    assert "Add a 'repeat_group' column" in reason  # which column is missing, and the fix
    # The analyses against the control of the same repeat are still not run, with the code.
    for section in ("unit", "profile"):
        assert result.not_assessed[section].startswith(f"not compared ({rc.ABSENT})")
    assert "object_rules" not in result.results and "unusual" not in result.results


def test_the_reports_words_name_the_skipped_test_never_one_repeat():
    result = _report(*_unpaired())
    flat = re.sub(r"\s+", " ", result.summary(detail="full"))
    short = re.sub(r"\s+", " ", result.summary())
    unpaired = "could not be paired"
    said = "Not known: the repeats of drug_a and its control cannot be matched. "
    assert said + "Check the column repeat_group" in short
    assert f"Not compared ({rc.ABSENT})" in short and "cannot be paired" in short
    assert (
        f"No paired test: the biological repeats {unpaired} with the control ({rc.ABSENT})" in flat
    )
    assert "drug_a — no repeats paired: higher than the control over the whole table" in flat
    assert "exploratory" in flat and "one None" not in flat
    assert "n = 1" not in flat and "fewer than 3 biological repeats" not in flat
    readings = condition_readings(result.results["contrast"])
    assert readings["verdict"].tolist() == [WHOLE_TABLE]


# --- review of #694: three folders a condition are never "1 biological repeat" (F1), and the
# --- folder is called a repeat folder, its column never printed (F2) ----------------------------

THREE = {(c, f"rep{i}"): f"g{i}" for c in ("CTRL", "DrugA") for i in (1, 2, 3)}


def _three_unpaired():
    """Three repeat folders a condition, no ``repeat_group``."""
    objects, fovs = _design(THREE)
    return objects, fovs.drop(columns="repeat_group")


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    """The report of ``_three_unpaired``, its full text and its page's text; the screen's CSV
    files name the paired test as not run (#727)."""
    objects, fovs = _three_unpaired()
    result = _report(objects, fovs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        folder = tmp_path_factory.mktemp("three")
        page = _page_text(html_report(result, objects, fovs, folder))
    for file in ("tests_cell_level.csv", "heatmap_d.csv"):
        said = pd.read_csv(folder / "figures" / file)["test_across_repeats"]
        assert set(said) == {"paired t-test not run: repeat_group_absent"}, file
    return result, re.sub(r"\s+", " ", result.summary(detail="full")), page


def test_the_plan_never_says_one_repeat_of_three_folders_it_could_not_pair(three):
    result, _, page = three
    assert int(result.discovery.tests["repeats"].max()) == 1  # what the plan read as "1 repeat"
    assert "With 1 biological repeat" not in page and "Plan at least 3" not in page
    said = (
        f"The biological repeats could not be paired with the control ({rc.ABSENT}), so no "
        "difference can be called reproducible across repeats: the paired t-test on the repeat "
        "means was skipped. Declare which folders are one biological repeat (a 'repeat_group' "
        "column in the FOV table"
    )
    line = _repeats_line(result.discovery)
    assert line.startswith(said) and "1 biological repeat" not in line
    unpaired = f"could not be paired with the control ({rc.ABSENT})"
    assert f"{unpaired}, so no difference can be called reproducible across repeats" in page
    assert "Declare which folders are one biological repeat (a 'repeat_group' column" in page
    # Nor does the tab of the test across repeats give rows of "1 of 1" repeat.
    assert f"No test across repeats: the biological repeats {unpaired}" in page
    assert (
        "higher in 1 of 1" not in page
        and "lower in 1 of 1" not in page
        and "not tested (needs" not in page
    )


def test_the_folder_unit_is_called_a_repeat_folder_and_its_column_never_printed(three):
    result, text, page = three
    contrast = result.results["contrast"]
    assert contrast.settings["unit"] == UNPAIRED_COLUMN  # the folder is the unit shuffled
    for shown in (text, page, re.sub(r"\s+", " ", result.summary())):
        assert UNPAIRED_COLUMN not in shown and "unpaired_repeat" not in shown
        assert "technical repeat (" not in shown and "technical repeats (" not in shown
        assert "tech. repeats" not in shown and "more wells" not in shown
        assert "wells per condition" not in shown and "well-level test" not in shown
        assert "too few technical repeats" not in shown
    assert "with the repeat folder as the unit" in text
    assert "the fields of repeat folders drawn with replacement" in text
    assert "folder-to-folder variation" in text
    assert "No test over whole repeat folders in the contrast: too few repeat folders" in text
    assert "3 biological repeats per condition" in page
    # Nor is the whole table read "within each repeat" against "the control of the same repeat".
    assert "control of the same repeat" not in text and "enough in this repeat?" not in text
    assert "normalised to the control over the whole table" in text
    assert "1 of 1 higher" not in text
    assert "every condition is compared with it over the whole table" in page


def test_the_evidence_note_gives_the_code_of_the_pairing_never_few_repeats(three):
    result, _, _ = three
    tests = result.discovery.tests
    exploratory = tests[tests[roles.EVIDENCE_COLUMN] == roles.EXPLORATORY_SCREEN]
    assert len(exploratory)
    note = f"{roles.NOT_ASSESSED}: {rc.ABSENT}"
    assert exploratory[roles.EVIDENCE_NOTE_COLUMN].tolist() == [note] * len(exploratory)
    assert not tests[roles.EVIDENCE_NOTE_COLUMN].astype(str).str.contains("few_repeats").any()
    assert set(tests[roles.EVIDENCE_COLUMN]) <= {roles.EXPLORATORY_SCREEN, roles.NOT_A_CANDIDATE}
    # A paired table keeps the notes of ``_statistics_roles`` (two repeats: few_repeats).
    paired = _report(*_design()).discovery.tests[roles.EVIDENCE_NOTE_COLUMN].astype(str)
    assert not paired.str.contains(rc.ABSENT).any()


def test_a_table_that_holds_the_screens_column_is_refused_by_name():
    objects, fovs = _unpaired()
    with pytest.raises(ValueError, match=f"hold a column '{UNPAIRED_COLUMN}'"):
        _report(objects.assign(**{UNPAIRED_COLUMN: "x"}), fovs.assign(**{UNPAIRED_COLUMN: "x"}))


# --- 6. one routine, no math of its own, nothing guessed ---------------------------------------


def test_the_screen_is_the_comparison_over_the_whole_table_no_test_of_its_own():
    """The screen's numbers are those of ``condition_contrast`` and ``feature_discovery`` on a
    table that holds no biological repeat, the folder an analysis group."""
    objects, fovs = _unpaired()
    result = _report(objects, fovs)
    whole = _whole_tables(objects, fovs)
    common = {"control": CONTROL, "observation_unit": "cell"}
    groups = {"group_cols": ["condition", UNPAIRED_COLUMN]}
    direct = condition_contrast(*whole, feature="a", **common, **groups)
    screened = result.results["contrast"]
    # The effect sizes and the chance without an effect; the p-values are the discovery's
    # below (the readout's tests join its correction family on the page, ``shared_family``).
    numbers = ["d_cells", "d_cells_normalised", "chance_low", "chance_high"]
    pd.testing.assert_frame_equal(screened.cells[numbers], direct.cells[numbers])
    assert direct.settings["repeat_col"] is None
    assert screened.table["d_objects"].tolist() == direct.table["d_objects"].tolist()
    found = feature_discovery(*whole, features=list(FEATURES), **common, **groups)
    ours = result.results["discovery"].tests.set_index("feature")
    theirs = found.tests.set_index("feature")
    assert ours["d"].to_dict() == theirs["d"].to_dict()
    assert ours["p_cells"].to_dict() == theirs["p_cells"].to_dict()


def test_the_screen_never_joins_two_folders_by_their_label():
    """Renaming the drug's repeat folders changes which control folder shares their name. A
    comparison paired by folder label would change with it; the screen does not."""
    objects, fovs = _unpaired()
    other = {"rep1": "plate_7", "rep2": "plate_9"}
    drug = objects["condition"] == "DrugA"
    renamed = objects.copy()
    renamed.loc[drug, "biological_repeat"] = objects.loc[drug, "biological_repeat"].map(other)
    renamed["position_id"] = objects["position_id"]
    renamed_fovs = fovs.copy()
    drug = fovs["condition"] == "DrugA"
    renamed_fovs.loc[drug, "biological_repeat"] = fovs.loc[drug, "biological_repeat"].map(other)
    first = _report(objects, fovs).results["discovery"].tests
    second = _report(renamed, renamed_fovs).results["discovery"].tests
    for column in ("d", "p_cells", "p_cells", "change"):
        assert first[column].tolist() == second[column].tolist(), column
    # The batch between the repeat groups is in the pooled spread: d is the pooled one.
    a = objects.assign(condition=objects["condition"].map(IDS))
    treated, control = (a.loc[a["condition"] == c, "a"] for c in ("drug_a", "ctrl"))
    pooled = np.sqrt((treated.var(ddof=1) + control.var(ddof=1)) / 2)
    expected = (treated.mean() - control.mean()) / pooled
    assert first.set_index("feature").loc["a", "d"] == pytest.approx(expected)


def test_the_folder_is_the_unit_a_randomization_shuffles_never_a_repeat():
    result = _report(*_unpaired())
    contrast = result.results["contrast"]
    assert contrast.settings["unit"] == UNPAIRED_COLUMN
    assert contrast.table["technical"].tolist() == [2]  # two folders a side, each a unit
    assert (
        "biological_repeat" not in contrast.table
        or contrast.table["biological_repeat"].isna().all()
    )


# --- 2. check warns, as the run goes on --------------------------------------------------------


def test_the_check_warns_of_repeats_it_cannot_pair():
    """On c6da78e an error, and ``ok`` false."""
    objects, fovs = _unpaired()
    check = _checked(objects, fovs, control=CONTROL)
    assert check.ok and not check.errors
    (warning,) = [p for p in check.warnings if TITLE in p.title]
    assert warning.title == f"{TITLE} ({rc.ABSENT}): only the exploratory screen can run."
    assert "has no 'repeat_group' column" in warning.fix
    assert "exploratory screen still runs" in warning.fix and "is skipped" in warning.fix
    assert roles.screen_role("observation") in warning.fix  # with its false-positive caveat
    # Without a control nothing is paired, and nothing is warned of.
    assert not [p for p in _checked(objects, fovs).warnings if TITLE in p.title]


def test_the_scan_warns_and_goes_on():
    objects, fovs = _unpaired()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scan = scan_design(objects, fovs, feature_cols=FEATURES, control=CONTROL)
    assert scan.data_check.ok
    assert [p for p in scan.data_check.warnings if rc.ABSENT in p.title]
    entry.refuse_unreadable(scan, _setup(control=CONTROL), "tables")  # the preflight passes


def test_a_repeat_group_in_the_observations_alone_that_misses_a_folder_is_screened():
    """``repeat_group_incomplete``: on c6da78e the check refused and the report compared
    nothing. The folder's group is still never read from its label."""
    objects, fovs = _with_empty_field({"condition": "DrugA", "biological_repeat": "G1"})
    check = _checked(objects, fovs, control=CONTROL)
    assert check.ok
    assert [p.title for p in check.warnings if TITLE in p.title] == [
        f"{TITLE} ({rg.INCOMPLETE}): only the exploratory screen can run."
    ]
    result = _report(objects, fovs)
    assert result.not_assessed["conditions"].startswith(
        f"exploratory screen only ({rg.INCOMPLETE})"
    )
    assert result.results["discovery"].tests["p_cells"].notna().all()


@pytest.mark.parametrize("check", [True, False], ids=["check", "run"])
def test_a_table_whose_repeats_cannot_be_paired_is_checked_and_run_alike(tmp_path, check):
    """The table entry (Spec T13): on c6da78e ``check`` gave an error and ``run`` refused."""
    table = fiber_table(tmp_path / "t")
    for name in ("features.csv", "fovs.csv"):
        frame = pd.read_csv(tmp_path / "t" / name)
        frame.drop(columns="repeat_group").to_csv(tmp_path / "t" / name, index=False)
    if check:
        settings = {
            "entry": {**{k: TABLE_RUN[k] for k in ("features", "control")}, **TABLE_READ},
        }
        found = check_table(table, settings)
        assert found.ok and [p for p in found.warnings if f"({rc.ABSENT})" in p.title]
        return
    output = entry.run_folder(table, settings=TABLE_SETTINGS).output
    text = re.sub(r"\s+", " ", (output / "report_full.txt").read_text(encoding="utf-8"))
    assert f"Exploratory screen only ({rc.ABSENT})" in text
    assert "screen (exploratory) p" in text and (output / "report.html").is_file()


# --- 3. an undescribed feature output with entry.control runs again ----------------------------


@pytest.mark.parametrize("check", [True, False], ids=["check", "run"])
def test_an_undescribed_feature_output_with_a_control_runs_the_screen(tmp_path, check):
    """On c6da78e both refused (``coverage_tables_refused``, ``repeat_group_absent``)."""
    source = _undescribed_output(tmp_path)
    common = {**OUTPUT_SETTINGS["entry"], "control": {"condition": "CTRL"}}
    result = entry.run_folder(source, settings={"entry": common}, check=check)
    if check:  # accepted, as the run accepts it (Spec T13); nothing written
        assert not result.reused
        assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]
        return
    text = re.sub(r"\s+", " ", (result.output / "report_full.txt").read_text(encoding="utf-8"))
    assert f"Exploratory screen only ({rc.ABSENT})" in text
    assert f"which {roles.REPRODUCIBILITY_ROLE}, was skipped" in text
    assert "screen (exploratory)" in text  # the screen's result, labelled


# --- 4. decision 77.1: the folder names read as the repeat identity are said -------------------


def test_the_report_says_the_folder_names_were_read_as_the_repeat_identity(tmp_path):
    objects, fovs = _unpaired()
    result = _report(objects, fovs)
    note = result.settings["folder_repeats"]
    assert f"could not be paired ({rc.ABSENT})" in note
    assert "folder names in 'biological_repeat' as the repeat identity" in note
    assert "separation" in note and "centring" in note
    assert result.settings["repeats_unpaired"] == rc.ABSENT
    assert note in re.sub(r"\s+", " ", result.summary(detail="full"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        page = _page_text(html_report(result, objects, fovs, tmp_path))
    assert "folder names in 'biological_repeat' as the repeat identity" in page
    # The separation still reads the folders as the repeats (unchanged, and now said).
    assert result.results["separation"] is not None
    # Paired tables say nothing of it.
    paired = _report(*_design())
    assert "folder_repeats" not in paired.settings


def test_the_page_names_the_skipped_test_on_its_card_and_in_its_legends(tmp_path):
    objects, fovs = _unpaired()
    objects["a"] += 10  # no negative value, so it is divided; "e" has some, so it is not
    result = _report(objects, fovs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        page = _page_text(html_report(result, objects, fovs, tmp_path))
    unpaired = "could not be paired with the control"
    assert "drug_a Not known: the repeats of drug_a and its control cannot be matched." in page
    assert f"{unpaired} ({rc.ABSENT}), so the test across repeats" in page
    assert (
        f"{unpaired}. Green, p ≤ 0.05. Difference of the mean of all cells from" in page
    )  # the legend: no code
    assert "the mean of the control over the whole dataset" in page  # the legend
    # The heatmap's legend.
    assert "the mean of ctrl over the whole dataset (raw values for a feature with neg" in page
    assert "from 1 biological repeat" not in page and "in repeats without the control" not in page
    assert "its one None" not in page and "in one None" not in page
    # The screen's versions as the unpaired screen runs them: normalised to the control over
    # the whole table, never balanced over repeats (discovery.tests: normalised, not balanced).
    assert not result.results["discovery"].tests["balanced"].any()
    assert (
        "Normalised: divided by the control's mean over the whole table; the repeats are not "
        "paired, so there is no repeat to balance over or to take a control from." in page
    )
    assert "Balanced: as many from each repeat" not in page
    assert "Raw: not divided by the control's mean." in page
    assert "Raw: not divided by each repeat's control mean." not in page


# --- 5. what stays refused ----------------------------------------------------------------------


def test_a_repeat_group_that_is_not_a_label_still_raises():
    """Decision 77.3."""
    objects, fovs = _design()
    fovs["repeat_group"] = [["G1"]] * len(fovs)
    with pytest.raises(rg.PairingRefused) as refused:
        _report(objects, fovs)
    assert refused.value.code == rg.INVALID
    assert not _checked(objects, fovs, control=CONTROL).ok


def test_a_repeat_group_without_a_control_is_still_a_warning():
    """Decision 77.2: paired, with one group holding no control field."""
    groups = {("CTRL", "rep1"): "G1", ("DrugA", "rep1"): "G1", ("DrugA", "rep2"): "G2"}
    objects, fovs = _design(groups)
    check = _checked(objects, fovs, control=CONTROL)
    assert check.ok
    assert [p.title for p in check.warnings if "control" in p.title] == [
        "1 repeat has no control field."
    ]


def test_conditions_that_cannot_be_named_are_still_refused():
    """Without its conditions a table cannot be compared, by the screen either."""
    objects, fovs = _with_empty_field({"condition": "Other", "biological_repeat": "rep1"})
    check = _checked(objects, fovs, control=CONTROL)
    assert not check.ok and rg.ID_INCOMPLETE in check.errors[0].title
    with pytest.raises(rg.PairingRefused) as refused:
        _report(objects, fovs)
    assert refused.value.code == rg.ID_INCOMPLETE


def test_a_control_that_is_no_condition_is_still_refused_by_the_entrys_preflight():
    objects, fovs = _unpaired()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scan = scan_design(objects, fovs, feature_cols=FEATURES)
    with pytest.raises(rg.PairingRefused) as refused:
        entry.refuse_unreadable(scan, _setup(control={"condition": "CTRL"}), "tables")
    assert refused.value.code == rg.FOLDER_CONTROL  # a folder label, named with its ID
    assert described.TABLES_REFUSED  # the code of what the preflight itself refuses


def test_the_planning_workflow_still_refuses_repeats_it_cannot_pair():
    objects, fovs = _unpaired()
    with pytest.raises(rg.PairingRefused) as refused, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimise(objects, fovs, _setup(control=CONTROL), fov_counts=[2], reservoir_fraction=0.5)
    assert refused.value.code == rc.ABSENT


# --- a comparison over the whole table is said as one ------------------------------------------


def test_a_table_without_biological_repeats_reads_one_repeat_single():
    """With a control and no ``biological_repeat`` column the readings said "in one None";
    the missing level is now one repeat, ``single`` (owner decision 82): read in that one
    repeat, the paired test skipped for n = 1, and said in the settings."""
    objects, fovs = _whole_tables(*_unpaired())
    drop = [UNPAIRED_COLUMN]
    result = _report(objects.drop(columns=drop), fovs.drop(columns=drop))
    text = re.sub(r"\s+", " ", result.summary(detail="full"))
    assert "one None" not in text
    assert "in one biological repeat: the direction and Cohen's d of the" in text
    short = re.sub(r"\s+", " ", result.summary())
    assert "Not known: 1 repeat holds both drug_a and its control, at least 3" in short
    assert "1 biological repeat (single)" in short
    assert result.settings["single_levels"].startswith("No biological repeat column")
    assert "repeats_unpaired" not in result.results["contrast"].settings
    assert "conditions" not in result.not_assessed and "folder_repeats" not in result.settings


def test_the_figure_legends_count_the_tables_the_comparison_read(tmp_path):
    """Paired tables whose folders are not their IDs: the legend counted the folder-labelled
    tables beside a contrast named by ID, so every observation was "in repeats without the
    control, not compared"."""
    objects, fovs = _design()
    result = _report(objects, fovs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        page = _page_text(html_report(result, objects, fovs, tmp_path))
    assert "n = 2 biological repeats (128 cells in total" in page
    assert "in repeats without the control" not in page


# --- ChatGPT review cd: the folder names said without a control, the screen's column refused ----


def test_a_report_without_a_control_says_the_folder_names_were_read_as_the_repeats(tmp_path):
    """cd B1 (decision 77.1): with no control the refusal was dropped, so the separation and
    the analysis groups read the folders as the repeats and the report said nothing of it."""
    objects, fovs = _unpaired()
    result = _report(objects, fovs, _setup())
    assert result.results["separation"] is not None  # still read by folder, as 77.1 allows
    note = result.settings["folder_repeats"]
    assert f"could not be paired ({rc.ABSENT})" in note
    assert "folder names in 'biological_repeat' as the repeat identity" in note
    assert note in re.sub(r"\s+", " ", result.summary(detail="full"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        page = _page_text(html_report(result, objects, fovs, tmp_path))
    assert "folder names in 'biological_repeat' as the repeat identity" in page
    # Nothing was compared, so no comparison is said to be skipped.
    assert "repeats_unpaired" not in result.settings
    assert rc.ABSENT not in result.not_assessed.get("conditions", "")
    # Paired tables, or tables without a repeat column, say nothing of it.
    assert "folder_repeats" not in _report(*_design(), _setup()).settings
    drop = ["biological_repeat"]
    single = _report(objects.drop(columns=drop), fovs.drop(columns=drop), _setup())
    assert "folder_repeats" not in single.settings


def test_the_screens_column_is_refused_by_the_check_and_before_the_report_computes():
    """cd B4: ``check`` accepted a table holding ``repeat_folder`` that the screen then
    refused with a ``ValueError`` in the middle of the report."""
    objects, fovs = _unpaired()
    held = {UNPAIRED_COLUMN: "x"}
    check = _checked(objects.assign(**held), fovs.assign(**held), control=CONTROL)
    assert not check.ok and [e for e in check.errors if f"({rg.SCREEN_COLUMN})" in e.title]
    with pytest.raises(rg.PairingRefused) as refused:
        _report(objects.assign(**held), fovs.assign(**held))
    assert refused.value.code == rg.SCREEN_COLUMN
    # In the FOV table alone, too.
    with pytest.raises(rg.PairingRefused):
        _report(objects, fovs.assign(**held))
    # Paired tables, or tables whose conditions are not compared, never read it: they run.
    paired_objects, paired_fovs = _design()
    paired = _report(paired_objects.assign(**held), paired_fovs.assign(**held))
    assert paired.results["contrast"] is not None
    assert _checked(paired_objects.assign(**held), paired_fovs.assign(**held), control=CONTROL).ok
    assert _report(objects.assign(**held), fovs.assign(**held), _setup()) is not None


def _embedding_only_unpaired(**held):
    """An embedding-only report (no readout) with a control, on tables whose repeats cannot be
    paired, each table holding the columns ``held``."""
    objects, fovs, table = _cells()
    objects = objects.drop(columns="repeat_group")  # in neither table: cannot be paired
    setup = Setup(control={"condition": "ctrl"}, observation_unit="cell")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(
            objects.assign(**held),
            fovs.assign(**held),
            setup,
            feature_tables={"DINO": table[KEY + ["e0", "e1", "e2"]]},
        )


def test_an_embedding_only_report_never_reads_the_screens_column_so_runs():
    """cu F3: an embedding-only report runs no exploratory screen, so a user's
    ``repeat_folder`` column collides with nothing. It was refused by the ordinary report's
    rule; it now runs as it does without the column, and says why the control was not
    compared. The ordinary report on unpaired tables still refuses it."""
    held = _embedding_only_unpaired(**{UNPAIRED_COLUMN: "x"})
    without = _embedding_only_unpaired()
    assert held.not_assessed == without.not_assessed
    assert held.not_assessed["conditions"].startswith("not compared (repeat_group_absent)")
    assert sorted(held.results) == sorted(without.results)
    assert held.settings == without.settings
    # The ordinary report on unpaired tables screens the conditions, so still refuses it.
    objects, fovs = _unpaired()
    with pytest.raises(rg.PairingRefused) as refused:
        _report(objects.assign(**{UNPAIRED_COLUMN: "x"}), fovs.assign(**{UNPAIRED_COLUMN: "x"}))
    assert refused.value.code == rg.SCREEN_COLUMN


@pytest.mark.parametrize("check", [True, False], ids=["check", "run"])
def test_the_table_entry_refuses_the_screens_column_on_check_and_run_alike(tmp_path, check):
    """cd B4 on the table entry: ``check`` said the table was fine, ``run`` failed in the
    report with a bare ``ValueError``; now both refuse it, by code, before computing."""
    table = fiber_table(tmp_path / "t")
    for name in ("features.csv", "fovs.csv"):
        frame = pd.read_csv(tmp_path / "t" / name)
        frame = frame.drop(columns="repeat_group").assign(**{UNPAIRED_COLUMN: "x"})
        frame.to_csv(tmp_path / "t" / name, index=False)
    if check:
        settings = {
            "entry": {**{k: TABLE_RUN[k] for k in ("features", "control")}, **TABLE_READ},
        }
        found = check_table(table, settings)
        assert not found.ok and [p for p in found.errors if f"({rg.SCREEN_COLUMN})" in p.title]
        return
    with pytest.raises(described.DescriptionRefused) as refused:
        entry.run_folder(table, settings=TABLE_SETTINGS)
    assert refused.value.code == described.TABLES_REFUSED and rg.SCREEN_COLUMN in str(refused.value)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]  # nothing staged or written


# --- cu F4: the screen's column in one table alone, refused alike by check and run -------------

ONE_TABLE = ["observations", "fovs"]


@pytest.mark.parametrize("alone", ONE_TABLE)
def test_the_screens_column_in_one_table_alone_is_refused_by_check_and_report_alike(alone):
    """cu F4: the check and the report refuse ``repeat_folder`` held by the observation
    table alone, or by the FOV table alone, as they refuse it held by both."""
    objects, fovs = _unpaired()
    held = {UNPAIRED_COLUMN: "x"}
    if alone == "observations":
        objects = objects.assign(**held)
    else:
        fovs = fovs.assign(**held)
    check = _checked(objects, fovs, control=CONTROL)
    assert not check.ok and [e for e in check.errors if f"({rg.SCREEN_COLUMN})" in e.title]
    with pytest.raises(rg.PairingRefused) as refused:
        _report(objects, fovs)
    assert refused.value.code == rg.SCREEN_COLUMN


@pytest.mark.parametrize("alone", ["features.csv", "fovs.csv"])
@pytest.mark.parametrize("check", [True, False], ids=["check", "run"])
def test_the_table_entry_refuses_the_screens_column_in_one_table_alone(tmp_path, check, alone):
    """cu F4 on the table entry: ``repeat_folder`` in the observation table alone, or the FOV
    table alone, is refused by ``check`` and ``run`` alike, by code, before computing."""
    table = fiber_table(tmp_path / "t")
    for name in ("features.csv", "fovs.csv"):
        frame = pd.read_csv(tmp_path / "t" / name).drop(columns="repeat_group")
        if name == alone:
            frame = frame.assign(**{UNPAIRED_COLUMN: "x"})
        frame.to_csv(tmp_path / "t" / name, index=False)
    if check:
        settings = {
            "entry": {**{k: TABLE_RUN[k] for k in ("features", "control")}, **TABLE_READ},
        }
        found = check_table(table, settings)
        assert not found.ok and [p for p in found.errors if f"({rg.SCREEN_COLUMN})" in p.title]
        return
    with pytest.raises(described.DescriptionRefused) as refused:
        entry.run_folder(table, settings=TABLE_SETTINGS)
    assert refused.value.code == described.TABLES_REFUSED and rg.SCREEN_COLUMN in str(refused.value)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]  # nothing staged or written


def test_a_declared_control_left_unused_is_never_said_missing_among_the_populations():
    """The populations said "no control is declared" when only the pairing was missing."""
    rng = np.random.default_rng(0)
    rows = [
        {"condition": c, "biological_repeat": r, "position_id": f"{c}{r}{f}", "label_id": k}
        | dict(zip("abe", rng.normal(12.0 * (k % 5 == 0), 1, 3), strict=True))
        for c in ("ctrl", "KD")
        for r in ("r1", "r2")
        for f in range(4)
        for k in range(20)
    ]
    objects = pd.DataFrame(rows)
    fovs = objects[["condition", "biological_repeat", "position_id"]].drop_duplicates()
    document = _report(objects, fovs).document
    said = "the control is declared, but was not used because the biological repeats could not"
    section = " ".join(document.sections["populations"].split())
    assert said in section and "no control is declared" not in section
    assert document.statuses["populations"] is not Status.OK
    alone = _report(objects, fovs, _setup()).document
    assert "no control is declared" in " ".join(alone.sections["populations"].split())
    # Grouped by repeat, nothing is screened: there is no contrast to read the reason from.
    unpaired = "the control is declared, but was not used because the design is declared unpaired"
    for design, why in (("paired", said), ("unpaired", unpaired)):
        setup = _setup(control=CONTROL, group_cols=("biological_repeat",), design=design)
        grouped = _report(objects, fovs, setup)
        assert "contrast" not in grouped.results
        section = " ".join(grouped.document.sections["populations"].split())
        assert why in section and "no control is declared" not in section


def test_the_populations_of_feature_tables_alone_say_why_the_control_is_unused():
    """Without a readout there is no contrast: the reason is the pairing's own."""
    objects, fovs, table = _cells()
    values = [c for c in table if c not in KEY]
    table.loc[table["label_id"] <= 2, values] += 12.0  # two groups of cells to find
    objects, fovs = (t.drop(columns="repeat_group", errors="ignore") for t in (objects, fovs))
    said = "the control is declared, but was not used because the biological repeats could not"
    for control, declared in ((CONTROL, True), (None, False)):
        setup = Setup(control=control, observation_unit="cell")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = report(objects, fovs, setup, feature_tables={"DINO": table})
        section = " ".join(result.document.sections["populations"].split())
        assert (said in section) is declared
        assert ("no control is declared" in section) is not declared
