"""Tables without a list of fields: the sampling unit is the field, a named column, or each row
(owner, 2026-12-23). The report refused them, so a western blot could not be read."""

import html
import json
import re

import numpy as np
import pandas as pd
import pytest

from morphocoverage import RareTarget, run_folder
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


@pytest.mark.parametrize("key", ["enough", "unit"])
def test_rows_never_answer_the_questions_on_fields(blot, cells, key):
    """Each row counts as a field for comparing the conditions only (owner, 2026-12-23): the
    report answered "Did I sample enough?" and the Foundation was a green check."""
    for found in (blot, cells):
        document = found.document
        assert document.statuses[key] is Status.NOT_ASSESSED
        assert document.headlines[key] == NO_FIELD
        for text in (document.short[key], document.sections[key]):
            assert "Not assessed: no field recorded." in text and "coincide" not in text
    assert not {"variability", "object_rules", "sufficiency"} & set(cells.results)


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


def test_planning_in_fields_is_refused_on_the_rows_the_scan_names():
    setup = _setup(observation_unit="cell")
    scan = scan_design(_cells(), None, feature_cols=["signal", "loading"], observation_unit="cell")
    with pytest.raises(ValueError, match=f"optimise plans.*{NO_FIELD}"):
        optimise(scan.objects, scan.fovs, setup, fov_counts=[2, 3], reservoir_fraction=0.3)
    with pytest.raises(ValueError, match=f"benchmark plans.*{NO_FIELD}"):
        benchmark(scan.objects, scan.fovs, setup, reservoir_fraction=0.3)
    # The report of the scan's tables is the report of the table alone.
    found = report(scan.objects, scan.fovs, setup)
    assert found.document.headlines["enough"] == NO_FIELD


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
    assert named.document.headlines["enough"] != NO_FIELD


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
    "zero SD",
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
    assert all(note in said for note in ("zero SD", "a microscope acquires", "30 cells"))


@pytest.mark.parametrize("column", ["image_file", "fov_id", "mask_file"])
def test_a_blot_table_that_names_an_image_keeps_every_note(column):
    table = _blot().assign(**{column: [f"{i}.tif" for i in range(8)]})
    assert "cut short" in " ".join(_scan(table).summary("full").split())


def test_a_condition_without_a_repeat_the_others_hold_is_a_caution():
    scan = _scan(_blot().drop(index=5))
    assert scan.status is Status.CAUTION
    [missing] = [f.text for f in scan.findings if f.status is Status.CAUTION]
    assert missing.startswith("No band of drug in biological repeat r2, which other conditions")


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
    assert any(check.startswith("Few distinct values: signal") for check in overview.value_checks)


def test_cells_held_at_one_in_the_control_keep_the_warning():
    [check] = _overview(_held(1), "cell").value_checks
    assert check.startswith("Few distinct values: signal")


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
    assert "each row is read as its own sampling unit" in said
    assert "undercounted" not in said and "8 bands in 8 rows" in said
    assert json.loads((done.output / "morphobricks_entry.json").read_text("utf-8"))


def _without(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The table without one row, and with its rows in another order."""
    return {"dropped": table[table["position_id"] != "row 61"], "shuffled": table.sample(frac=1)}


@pytest.mark.parametrize("change", ["dropped", "shuffled"])
@pytest.mark.parametrize("listed", [True, False])
def test_the_rows_stay_the_unit_when_one_is_left_out_or_they_are_shuffled(change, listed):
    """The page's own code drops a row: the report then answered "Did I sample enough?"."""
    setup = _setup(observation_unit="cell")
    scan = scan_design(_cells(), None, feature_cols=["signal", "loading"], observation_unit="cell")
    objects = _without(scan.objects)[change]
    fovs = _without(scan.fovs)[change] if listed else None
    found = report(objects, fovs, setup)
    assert found.settings[UNIT_KEY].startswith("Sampling unit: each row")
    assert found.document.headlines["enough"] == NO_FIELD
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
    assert again.document.headlines["enough"] == result.document.headlines["enough"]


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
