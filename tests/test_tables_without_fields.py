"""Tables without a list of fields: the sampling unit is the field, a named column, or each row
(owner, 2026-12-23). The report refused them, so a western blot could not be read."""

import html
import json
import re

import numpy as np
import pandas as pd
import pytest

from morphocoverage import RareTarget, check_table, check_tables, run_folder
from morphocoverage._single_values import averaged_readings
from morphocoverage._style import Status
from morphocoverage.retrospective import dataset_overview
from morphocoverage.schema import fov_table_from_observations
from morphocoverage.workflows import (
    Setup,
    benchmark,
    html_report,
    optimise,
    plots,
    report,
    scan_design,
)
from morphocoverage.workflows._declaration_rare import rare_line, rare_short
from morphocoverage.workflows._sampling_unit import UNIT_KEY, rows_are_units, with_sampling_unit
from morphocoverage.workflows.table_input import load_table

CONTROL = {"condition": "ctrl"}


def _blot(**columns) -> pd.DataFrame:
    """Four repeats, one lane per condition: no field of view."""
    rng = np.random.default_rng(3)
    rows = [
        {"condition": c, "biological_repeat": f"r{r}", "repeat_group": f"r{r}", **columns}
        | {"signal": np.exp(rng.normal(0, 0.1) + shift), "loading": np.exp(rng.normal(0, 0.1))}
        for r in range(4)
        for c, shift in (("ctrl", 0), ("drug", 0.5))
    ]
    return pd.DataFrame(rows)


def _setup(**fields) -> Setup:
    given = {"readout": "signal", "features": ("signal", "loading"), "control": CONTROL}
    return Setup(**{**given, "observation_unit": "band", "n_jobs": 1, **fields})


@pytest.fixture(scope="module")
def blot():
    return report(_blot(), None, _setup())


def test_a_table_without_fields_is_read_row_by_row(blot, tmp_path):
    counts = blot.results["overview"].counts
    assert counts["fields"] == 8 and counts["empty_fields"] == 0
    assert "each row" in blot.settings[UNIT_KEY] and not blot.settings["fovs_from_observations"]
    said = " ".join(blot.summary().split())
    assert "Sampling unit: each row" in said and "undercounted" not in said
    page = html_report(blot, _blot(), None, tmp_path).read_text("utf-8")
    assert "Sampling unit: each row" in page


def test_the_test_across_repeats_is_the_one_of_a_named_lane(blot):
    """Nothing is computed differently: the same table with a lane column gives the same."""
    table = _blot().assign(position_id=[f"lane {i}" for i in range(8)])
    fovs = table.drop(columns=["signal", "loading"])
    named = report(table, fovs, _setup())
    columns = ["condition", "p_paired_t", "p_paired_t_normalised", "fold_change"]
    pd.testing.assert_frame_equal(
        blot.results["contrast"].repeats[columns], named.results["contrast"].repeats[columns]
    )
    assert UNIT_KEY not in named.settings


NO_FIELD = "not assessed: no field recorded"
ONE_VALUE = "Not known: one value for each repeat"


def _cells() -> pd.DataFrame:
    """Four repeats of 12 cells per condition, whose fields were not recorded."""
    rng = np.random.default_rng(4)
    table = _blot()
    cells = table.loc[table.index.repeat(12)].reset_index(drop=True)
    noise = np.exp(rng.normal(0, 0.2, (len(cells), 2)))
    return cells.assign(**(cells[["signal", "loading"]] * noise))


@pytest.fixture(scope="module")
def cells():
    return report(_cells(), None, _setup(observation_unit="cell"))


def test_rows_never_answer_the_questions_on_fields(blot, cells):
    """Each row counts as a field for comparing the conditions only (owner, 2026-12-23): the
    report answered "Did I image enough?". What limits the sampling is not asked."""
    for found in (blot, cells):
        document = found.document
        assert document.statuses["enough"] is Status.NOT_ASSESSED
        assert document.headlines["enough"] == ONE_VALUE and "unit" not in document.sections
        for text in (document.short["enough"], document.sections["enough"]):
            assert "Not assessed: no field recorded." in text and "coincide" not in text
    assert not {"variability", "object_rules", "sufficiency"} & set(cells.results)
    # One value for each condition and repeat: nothing limits the sampling within a repeat.
    assert "profile" not in blot.document.sections and "profile" in cells.document.sections


def test_the_page_says_no_field_was_recorded_too(cells, tmp_path):
    page = html_report(cells, _cells(), None, tmp_path).read_text("utf-8")
    assert NO_FIELD in page and "run sufficiency_report" not in page
    assert "Enough cells to compare" not in page
    # What a repeat shares, without a field (owner, 2026-12-23).
    said = html.unescape(page)
    assert "share that repeat's conditions" in said and "culture, staining" not in said


def test_the_page_plans_repeats_only(cells, tmp_path):
    """No number of fields and no rule to stop on is offered where no field was recorded."""
    page = html_report(cells, _cells(), None, tmp_path).read_text("utf-8")
    assert f"when the microscope should stop: {NO_FIELD}" in page
    assert "A difference from the control" in page
    for offered in ("optimise(objects", "live_session", "Want to optimise your imaging?"):
        assert offered not in page
    assert "replays each rule" not in page and "replays each rule" not in cells.summary("full")


def test_what_a_microscope_did_not_record_is_said_for_cells_and_not_for_blots(blot, cells):
    said, short = (" ".join(r.summary("full").split()) for r in (cells, blot))
    for note in (
        "No stage coordinates:",
        "No acquisition order:",
        "unusual cells cluster in a few fields of view is not assessed: no field recorded",
    ):
        assert note in said and note.replace("cells", "bands") not in short


@pytest.mark.parametrize(("lanes", "said"), [(1, "All conditions are"), (2, "Shared")])
def test_a_blot_says_that_its_conditions_share_a_control(lanes, said):
    """Provide and warn (owner, 28 December 2026): two conditions reproducible the same way."""
    table = pd.concat([_blot(), _blot().query("condition == 'drug'").replace("drug", "other")])
    table = pd.concat([table] * lanes, ignore_index=True)
    table["signal"] *= np.linspace(1, 1.01, len(table))
    found = " ".join(report(table, None, _setup()).summary("full").split())
    assert f"⚠️ {said}" in found
    if lanes == 1:
        assert (
            "the same control band of each repeat, so an unusual control band changes all "
            "comparisons of that repeat." in found
        )


def test_the_check_of_a_blot_names_its_values_of_zero(tmp_path):
    """Row numbers start at 1, as in a table opened in a spreadsheet without its names."""
    given = {"features": ["signal", "loading"], "readout": "signal", "control": CONTROL}
    given |= {"aim": "population", "observation_unit": "band"}
    for zero in (0.0, 0.5):
        table = _blot()
        table.loc[1, "signal"] = zero
        table.to_csv(tmp_path / "blot.csv", index=False)
        said = run_folder(tmp_path / "blot.csv", settings={"entry": given}, check=True).check
        lines = [line for line in said.understood if "exactly 0" in line]
        assert len(lines) == (zero == 0)
        assert not lines or "signal is exactly 0 in 1 row: row 2 (condition='drug'" in lines[0]


def test_the_figures_of_a_blot_name_each_repeat_and_hold_no_empty_panel(blot, tmp_path):
    figure = plots(_blot(), None, _setup(), features=["signal"])["signal"][0]
    titles = [text.get_text() for ax in figure.axes for text in [*ax.texts, ax.title]]
    assert "B" in titles + [t.get_text() for t in figure.texts] and "D" not in titles
    page = html_report(blot, _blot(), None, tmp_path).read_text("utf-8")
    assert "microscope should stop" not in page and "stage" not in html.unescape(page)
    assert "Its repeat is above it." in page and "Hover for its repeat" not in page
    assert '"named"' in page


def test_planning_in_fields_is_refused_on_the_rows_the_scan_names():
    setup = _setup(observation_unit="cell")
    scan = scan_design(_cells(), None, feature_cols=["signal", "loading"], observation_unit="cell")
    with pytest.raises(ValueError, match=f"optimise plans.*{NO_FIELD}"):
        optimise(scan.objects, scan.fovs, setup, fov_counts=[2, 3], reservoir_fraction=0.3)
    with pytest.raises(ValueError, match=f"benchmark plans.*{NO_FIELD}"):
        benchmark(scan.objects, scan.fovs, setup, reservoir_fraction=0.3)
    # The report of the scan's tables is the report of the table alone.
    found = report(scan.objects, scan.fovs, setup)
    assert found.document.headlines["enough"] == ONE_VALUE


def test_the_scan_of_named_rows_does_not_speak_of_missing_fields():
    named = with_sampling_unit(_cells(), None, _setup()).objects
    said = scan_design(named, None, feature_cols=["signal", "loading"]).summary()
    assert "optimistic" not in said and "one per row" in said


def test_a_rare_target_asks_for_no_number_of_fields_without_fields():
    rare = RareTarget(
        phenotype="bright", fov_incidence=0.1, min_fov_occurrences=3, detection_probability=0.95
    )
    setup = _setup(observation_unit="cell", rare=rare)
    for said in (rare_line(setup, False), rare_short(setup, False)[0]):
        assert "representative fields" not in said and NO_FIELD in said
    assert "representative fields" in rare_line(setup)
    document = report(_cells(), None, setup).document
    assert "representative fields" not in document.summary() + document.summary(detail="full")


def test_a_column_that_looks_like_the_field_is_named():
    setup = _setup()
    said = with_sampling_unit(_blot(FOV=1), None, setup).said
    assert "The table has 'FOV'" in said and "Setup(fov_col='FOV')" in said
    said = with_sampling_unit(_blot(position_id=None), None, setup).said
    assert "'position_id' is empty" in said
    assert "The table" not in with_sampling_unit(_blot(gel="a"), None, setup).said


def test_the_conditions_are_compared_as_with_each_row_named(cells):
    table = _cells().assign(position_id=[f"site {i + 1}" for i in range(96)])
    fovs = table.drop(columns=["signal", "loading"])
    named = report(table, fovs, _setup(observation_unit="cell"))
    pd.testing.assert_frame_equal(cells.discovery.tests, named.discovery.tests)
    assert named.document.headlines["enough"] != ONE_VALUE


def test_comparing_cells_is_called_exploratory_only_where_it_ran(blot, cells):
    """The report's own sentence, and no other beside it."""
    said, blots = (" ".join(r.summary().split()) for r in (cells, blot))
    sentence = "It describes the cells measured and is good for finding candidates"
    assert sentence.lower() in said.lower()
    assert "good for finding candidates" not in blots
    assert "resemble each other" not in said + blots


# What a western blot has none of: fields, wells, cells, missing rows, a spread within a repeat.
NOT_FOR_BLOTS = (
    "in 8 fields",
    "assumed",
    "well per",
    "cut short",
    "the same value everywhere",
    "leave it out",
    "leave them out",
    "a microscope acquires",
    "30 cells",
    "resampling",
)


def test_one_value_per_repeat_gets_no_note_on_fields_or_cells(blot, tmp_path):
    """The report of a blot asked to leave out its only feature and to look for lost rows."""
    scan = scan_design(_blot(), None, feature_cols=["signal"], observation_unit="band")
    figure = plots(_blot(), None, _setup(), features=["signal"])["signal"][0]
    legend = " ".join(" ".join(text.get_text().split()) for text in figure.texts)
    page = html_report(blot, _blot(), None, tmp_path).read_text("utf-8")
    page = re.sub(r"(?s)<(script|style|dialog)\b.*?</\1>", " ", page)
    said = {
        "scan": scan.summary("full"),
        "short": blot.summary(),
        "full": blot.summary("full"),
        "legend": legend,
        "page": html.unescape(re.sub(r"<[^>]+>", " ", page)),
    }
    for where, text in said.items():
        text = " ".join(text.split())
        assert [w for w in NOT_FOR_BLOTS if w in text] == [], where
    assert scan.status is Status.OK and "8 bands, 2 conditions" in said["scan"]


def _scan(table: pd.DataFrame, unit: str | None = "band"):
    return scan_design(table, None, feature_cols=["signal", "loading"], observation_unit=unit)


def test_cells_whose_fields_were_not_recorded_keep_their_notes(cells):
    said = " ".join(cells.summary("full").split())
    assert "30 cells" in said and "a microscope acquires" in said
    assert "96 cells in 96 fields" in _scan(_cells(), "cell").summary()


@pytest.mark.parametrize("unit", ["cell", "nuclei", "patch", "organoid", None])
def test_a_table_cut_to_one_object_a_repeat_keeps_every_note(unit):
    """One cell per condition and repeat looks as a blot does, but its rows were lost."""
    scan = _scan(_blot(), unit)
    said = " ".join(scan.summary("full").split())
    assert scan.status is Status.CAUTION and "in 8 fields" in said
    assert "check it was not cut short or filtered by mistake" in said


def test_the_report_of_a_table_cut_to_one_cell_a_repeat_keeps_its_notes():
    said = " ".join(report(_blot(), None, _setup(observation_unit="cell")).summary("full").split())
    assert all(
        note in said for note in ("the same value everywhere", "a microscope acquires", "30 cells")
    )


@pytest.mark.parametrize("column", ["image_file", "fov_id", "mask_file"])
def test_a_blot_table_that_names_an_image_keeps_every_note(column):
    table = _blot().assign(**{column: [f"{i}.tif" for i in range(8)]})
    assert "cut short" in " ".join(_scan(table).summary("full").split())


def test_a_condition_without_a_repeat_the_others_hold_is_a_caution():
    scan = _scan(_blot().drop(index=5))
    assert scan.status is Status.CAUTION
    [missing] = [f.text for f in scan.findings if f.status is Status.CAUTION]
    assert missing.startswith("No band of drug in biological repeat r2, which other conditions")


def _read_twice() -> pd.DataFrame:
    """The blot with two readings of each sample, whose mean is the blot's value."""
    first, second = _blot(technical_repeat="1"), _blot(technical_repeat="2")
    for column in ("signal", "loading"):
        error = np.linspace(0.01, 0.05, len(first))
        first[column] += error
        second[column] -= error
    return pd.concat([first, second], ignore_index=True)


SAID = "16 readings of 8 bands: the readings of each band are averaged first, so each band counts"


def test_the_readings_of_a_blot_are_averaged_first(blot, tmp_path):
    """Two readings of one blot counted as two blots in the exploratory part."""
    twice = report(_read_twice(), None, _setup())
    assert twice.results["overview"].counts["objects"] == 8
    pd.testing.assert_frame_equal(
        twice.results["contrast"].repeats, blot.results["contrast"].repeats
    )
    assert SAID in " ".join(twice.summary().split()) and SAID not in " ".join(
        blot.summary().split()
    )
    page = html_report(twice, _read_twice(), None, tmp_path).read_text("utf-8")
    assert "16 readings of 8 bands" in " ".join(re.sub(r"<[^>]+>", " ", page).split())
    scan = _scan(_read_twice())
    assert len(scan.objects) == 8 and SAID in " ".join(scan.summary("full").split())
    assert averaged_readings(scan.objects, "band") is scan.objects  # once


def test_the_entry_averages_the_readings_and_the_check_says_so(tmp_path):
    path = tmp_path / "blot.csv"
    _read_twice().to_csv(path, index=False)
    given = {"features": ["signal"], "observation_unit": "band", "control": CONTROL}
    said = " ".join(check_table(path, {"entry": given}).summary(detail="full").split())
    assert "8 observations (band)" in said and SAID in said


def test_several_lanes_without_a_technical_repeat_and_unused_columns_are_said(tmp_path):
    path = tmp_path / "blot.csv"
    twice = _read_twice().drop(columns="technical_repeat")
    twice.assign(operator="AB", gel="g1").to_csv(path, index=False)
    given = {"features": ["signal", "loading"], "observation_unit": "lane", "control": CONTROL}
    check = check_table(path, {"entry": given})
    codes = [problem.code for problem in check.problems]
    assert "several_rows" in codes and "no_fov_table" not in codes
    said = " ".join(check.summary(detail="full").split())
    assert "Several lanes for one condition and repeat." in said and "technical_repeat" in said
    assert "Columns that are not used: operator." in said
    # The report's own check, on the same rows, warns too.
    unit = {"observation_unit": "lane"}
    found = check_tables(
        load_table(path, {"entry": given}).objects, feature_cols=["signal"], **unit
    )
    assert "several_rows" in [problem.code for problem in found.problems]
    # Averaged readings and one lane for each give no such warning; neither do cells.
    for table, unit in ((_read_twice(), "lane"), (_blot(), "lane"), (twice, "cell")):
        table.to_csv(path, index=False)
        check = check_table(path, {"entry": {**given, "observation_unit": unit}})
        assert "several_rows" not in [problem.code for problem in check.problems]


def test_a_test_across_repeats_of_uneven_readings_is_the_same():
    table = _read_twice().drop(index=[9, 12])  # one reading of two samples
    averaged = averaged_readings(table, "band")
    assert sorted(averaged["readings_averaged"]) == [1, 1, 2, 2, 2, 2, 2, 2]
    means = table.groupby(["condition", "biological_repeat"], sort=False)["signal"].mean()
    np.testing.assert_allclose(averaged["signal"], means)


def test_only_the_readings_of_single_values_are_averaged():
    twice = _read_twice()
    one_more = pd.concat([twice, twice.iloc[[0]]], ignore_index=True)
    unnamed = twice.assign(technical_repeat=["", *twice["technical_repeat"][1:]])
    kept = {
        "cell": twice,
        "nucleus": twice,
        None: twice,
        "band": twice.assign(image_file=[f"{i}.tif" for i in range(16)]),
        "blot": one_more,  # one technical repeat holds two values: none is averaged
        "lane": unnamed,
        "gel": twice.drop(columns="technical_repeat"),
        "sample": _blot(technical_repeat="1"),
    }
    for unit, table in kept.items():
        assert averaged_readings(table, unit) is table, unit
    reading = twice["technical_repeat"]
    split = twice.assign(antibody=reading, operator="AB" + reading.astype(str))
    assert averaged_readings(split, "band", ["antibody"]) is split
    mean = averaged_readings(split, "band")  # both antibodies named, never averaged
    assert set(mean["antibody"]) == {"1 + 2"} and "operator" not in mean
    cells = _scan(twice, "cell")
    assert len(cells.objects) == 16 and "readings" not in cells.summary("full")


def test_the_words_the_owner_chose_for_single_values(blot, cells):
    short, full = (" ".join(blot.summary(detail).split()) for detail in ("short", "full"))
    assert short.startswith("Report — 8 bands") and "one value per condition and repeat" in short
    assert "Planning the next experiment" not in short + full
    said = " ".join(cells.summary().split())
    assert "All repeats going the same way is not evidence by itself: with 3 repeats this" in said
    assert "than the control (geometric mean of the ratios per repeat)" in said
    assert "are in “Did I image enough?”" not in said and "Planning the next experiment" in said
    figure = plots(_blot(), None, _setup(), features=["signal"])["signal"][0]
    legend = " ".join(" ".join(text.get_text().split()) for text in figure.texts)
    assert "imaged both" not in legend and "every repeat that holds both" in legend


def _overview(table: pd.DataFrame, unit: str = "band"):
    scan = _scan(table, unit)
    features = ["signal", "loading"]
    given = {"feature_cols": features, "control": CONTROL, "observation_unit": unit}
    return dataset_overview(scan.objects, scan.fovs, **given)


def _held(value: float, condition: str = "ctrl", divided: bool = True) -> pd.DataFrame:
    """The blot with ``signal`` at ``value`` in every repeat of ``condition``."""
    table = _blot()
    own = table[table["condition"] == "ctrl"].set_index("biological_repeat")["signal"]
    if divided:
        table["signal"] /= table["biological_repeat"].map(own).to_numpy()
        table["signal"] *= value
    table.loc[table["condition"] == condition, "signal"] = value
    return table


@pytest.mark.parametrize("level", [1, 100])
def test_values_already_divided_by_the_control_say_it_has_no_spread(level):
    overview = _overview(_held(level))
    said = f"signal is {level} in every repeat of ctrl, as after normalising to it, so ctrl has no"
    for detail in ("short", "full"):
        assert said in " ".join(overview.summary(detail=detail).split())
    assert overview.value_checks == ()


KNOCK_OUT = {"knock-out": (0, "drug"), "filled down": (1.82, "drug"), "drug at 1": (1, "drug")}


@pytest.mark.parametrize(
    "table",
    [
        *(pytest.param(_held(*held, divided=False), id=name) for name, held in KNOCK_OUT.items()),
        pytest.param(_held(1.37), id="control at 1.37"),
        pytest.param(_blot().assign(signal=1.0), id="constant"),
        pytest.param(_held(1).assign(signal=[1.0, 0.0] * 4), id="normalised knock-out"),
    ],
)
def test_other_values_held_in_a_condition_keep_the_warning(table):
    """A knock-out at 0 was said to be "as after normalising to it"."""
    overview = _overview(table)
    said = " ".join(overview.summary(detail="full").split())
    assert "as after normalising" not in said and "as given (not normalised)" in said
    assert ["Few distinct values"] == [name for name, _ in overview.value_checks]


def test_cells_held_at_one_in_the_control_keep_the_warning():
    [(name, said)] = _overview(_held(1), "cell").value_checks
    assert name == "Few distinct values" and said.startswith("signal")


def test_values_that_all_differ_are_not_few():
    table = _blot().assign(signal=[1.0 + n / 10 for n in range(8)])
    assert _overview(table).value_checks == ()
    assert _overview(table.iloc[:3]).value_checks == ()


def test_a_chosen_column_is_the_unit():
    table = pd.concat([_blot(well="a"), _blot(well="b")], ignore_index=True)
    sampled = with_sampling_unit(table, None, _setup(fov_col="well"))
    assert len(sampled.fovs) == 16 and "repeat_group" in sampled.fovs
    assert sampled.rebuilt and sampled.names == ("well", "wells")
    # Two rows of a well, one unit.
    doubled = pd.concat([table, table], ignore_index=True)
    assert len(with_sampling_unit(doubled, None, _setup(fov_col="well")).fovs) == 16
    with pytest.raises(ValueError, match="fov_col='dish' is not a column"):
        report(table, None, _setup(fov_col="dish"))


def test_a_field_column_is_used_before_the_rows_and_its_empty_fields_are_unknown():
    table = _blot().assign(image_file="a.tif")
    sampled = with_sampling_unit(table, None, _setup())
    assert sampled.rebuilt and sampled.said is None and not rows_are_units(sampled.objects)
    found = report(table, None, _setup())
    assert found.settings["fovs_from_observations"] and "undercounted" in found.summary()


def test_tables_with_a_fov_table_are_returned_as_they_are():
    table = _blot().assign(position_id="p")
    sampled = with_sampling_unit(table, table, _setup())
    assert sampled.objects is table and sampled.fovs is table and sampled.said is None


def test_the_figures_take_the_table_alone():
    assert set(plots(_blot(), None, _setup(), features=["signal"])) == {"signal"}


def test_the_entry_reads_a_blot_row_by_row(tmp_path):
    path = tmp_path / "blot.csv"
    _blot().drop(columns="repeat_group").to_csv(path, index=False)
    columns = {"repeat_group": "biological_repeat"}
    given = {"columns": columns, "features": ["signal", "loading"], "readout": "signal"}
    given |= {"aim": "population", "control": CONTROL, "observation_unit": "band"}
    done = run_folder(path, settings={"entry": given})
    said = (done.output / "report_short.txt").read_text("utf-8")
    assert "Each row is one band: no fields are recorded." in said
    assert "undercounted" not in said and "Report — 8 bands\n" in said and "stage" not in said
    assert json.loads((done.output / "morphobricks_entry.json").read_text("utf-8"))


def _without(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The table without one row, and with its rows in another order."""
    return {"dropped": table[table["position_id"] != "row 61"], "shuffled": table.sample(frac=1)}


@pytest.mark.parametrize("change", ["dropped", "shuffled"])
@pytest.mark.parametrize("listed", [True, False])
def test_the_rows_stay_the_unit_when_one_is_left_out_or_they_are_shuffled(change, listed):
    """The page's own code drops a row: the report then answered "Did I image enough?"."""
    setup = _setup(observation_unit="cell")
    scan = scan_design(_cells(), None, feature_cols=["signal", "loading"], observation_unit="cell")
    objects = _without(scan.objects)[change]
    fovs = _without(scan.fovs)[change] if listed else None
    found = report(objects, fovs, setup)
    assert found.settings[UNIT_KEY].startswith("Sampling unit: each row")
    assert found.document.headlines["enough"] == ONE_VALUE
    names = set(with_sampling_unit(objects, fovs, setup).objects["position_id"])
    assert names == set(objects["position_id"])  # each row keeps its name
    with pytest.raises(ValueError, match=NO_FIELD):
        optimise(objects, scan.fovs, setup, fov_counts=[2, 3], reservoir_fraction=0.3)


def test_named_fields_are_never_read_as_rows():
    fields = _blot().assign(position_id=["row 1", "row 1", *(f"row {i}" for i in range(2, 8))])
    assert not rows_are_units(fields)
    assert not rows_are_units(fields.assign(position_id=[f"row {i}" for i in range(8)]))


def _artefact() -> pd.DataFrame:
    """The cells, one of them far from the others: the fields to check name it."""
    cells = _cells()
    cells.loc[60, "signal"] *= 1e4
    return cells


@pytest.mark.parametrize("column", [None, "well"])
def test_the_pages_code_runs_without_a_fov_table(column, tmp_path):
    table = _artefact()
    if column:
        table[column] = [f"w{i // 2}" for i in range(len(table))]
    setup = _setup(observation_unit="cell", fov_col=column)
    result = report(table, None, setup)
    page = html.unescape(html_report(result, table, None, tmp_path).read_text("utf-8"))
    code = page[page.index("artefacts = [") :].split("</code>")[0]
    left = "'row 61'" if column is None else "'w30'"
    assert left in code and "fovs" not in code
    code = page[: page.index("artefacts = [")].rsplit("<code", 1)[1].split(">", 1)[1] + code
    scope = {"result": result, "objects": table, "fovs": None}
    exec(code.replace("    # (", "    ("), scope)  # noqa: S102 - the page's own code
    again = scope["result"]
    assert again.results["overview"].counts["objects"] == len(table) - (1 if column is None else 2)
    said = [r.document.headlines["enough"].split(" of ")[-1] for r in (again, result)]
    said = [
        words.rstrip(")") for words in said
    ]  # "no (0 of 2 results)" or "yes for 1 of 2 results"
    assert said[0] == said[1]


def test_the_plan_of_a_table_without_a_list_of_fields_says_how_to_make_one(tmp_path):
    """The page offers ``optimise(objects, fovs, ...)``, which needs the list."""
    table, setup = _cells(), _setup(observation_unit="cell", fov_col="well")
    table["well"] = [f"w{i // 2}" for i in range(len(table))]
    result = report(table, None, setup)
    page = html.unescape(html_report(result, table, None, tmp_path).read_text("utf-8"))
    line = re.search(r"fovs = fov_table_from_observations\([^)]*\)", page).group(0)
    scope = {"objects": table, "fov_table_from_observations": fov_table_from_observations}
    with pytest.warns(UserWarning, match="undercounted"):
        exec(line, scope)  # noqa: S102 - the page's own code
    plan = optimise(table, scope["fovs"], setup, fov_counts=[2, 3], reservoir_fraction=0.3)
    assert plan.source == result.source
    listed = html_report(result, table, scope["fovs"], tmp_path / "listed").read_text("utf-8")
    assert "fov_table_from_observations" not in listed


def test_a_column_of_empty_texts_is_called_empty():
    said = with_sampling_unit(_blot(position_id=" "), None, _setup()).said
    assert "'position_id' is empty" in said


def test_no_text_sends_to_optimise_where_no_field_was_recorded(cells):
    for detail in ("short", "full"):
        said = " ".join(cells.summary(detail).split())
        assert "optimise" not in said and "run live" not in said
        assert "Stopping rules and live decision: not assessed: no field recorded." in said
