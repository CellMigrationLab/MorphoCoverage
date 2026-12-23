"""Tables without a list of fields: the sampling unit is the field, a named column, or each row
(owner, 2026-12-23). The report refused them, so a western blot could not be read."""

import json

import numpy as np
import pandas as pd
import pytest

from morphocoverage import run_folder
from morphocoverage.workflows import Setup, html_report, plots, report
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


def test_single_cells_as_rows_are_warned_of_and_blots_are_not():
    for unit, warned in (("cell", True), (None, True), ("band", False), ("mouse", False)):
        said = with_sampling_unit(_blot(), None, _setup(observation_unit=unit)).said
        assert ("resemble each other" in said) is warned, unit


def test_a_chosen_column_is_the_unit():
    table = pd.concat([_blot(well="a"), _blot(well="b")], ignore_index=True)
    sampled = with_sampling_unit(table, None, _setup(fov_col="well"))
    assert len(sampled.fovs) == 16 and "repeat_group" in sampled.fovs
    assert sampled.rebuilt and "read well" in sampled.said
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
    assert "undercounted" not in said and "8 bands in 8 fields" in said
    assert json.loads((done.output / "morphobricks_entry.json").read_text("utf-8"))
