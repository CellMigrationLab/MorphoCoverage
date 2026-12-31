"""PlotsOfData-style figures: objects as points, median and quartiles, legible limits."""

from __future__ import annotations

import matplotlib
from _helpers_sampling_unit import (
    _two_repeats,
    _well_tables,
    _well_tables_with_empty_fields,
    _without_technical,
)
from _helpers_tables import _four_cell_tables, _plate_tables
from _helpers_workflows import READOUT, _acquisition, _setup
from scenarios import FEATURE_COLS

import morphocoverage.workflows.figures as figures_module
from morphocoverage import _figure_layout, validate_input_tables
from morphocoverage._palette import COLOURS
from morphocoverage._plots_text import axis_name, in_lines
from morphocoverage.plots import _layout
from morphocoverage.retrospective import dataset_overview
from morphocoverage.sampling_unit import FeatureRanking

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from morphocoverage.plots import plots_of_data
from morphocoverage.workflows import Setup, plots

# The well is named as technical_col: only technical_repeat is found by itself (audit 3, H-5).
GROUPS = ["condition", "biological_repeat", "well"]


def _tables(n_conditions: int = 2, n_repeats: int = 2, n_fields: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows, fovs = [], []
    for c in range(n_conditions):
        for r in range(n_repeats):
            for j in range(n_fields):
                name = f"c{c}_r{r}_f{j}"
                fovs.append(
                    {
                        "condition": f"c{c}",
                        "biological_repeat": f"r{r}",
                        "repeat_group": f"r{r}",
                        "well": "w",
                        "image_file": name,
                    }
                )
                offset = rng.normal(0, 0.5)
                for _ in range(15):
                    rows.append(
                        {
                            "condition": f"c{c}",
                            "biological_repeat": f"r{r}",
                            "repeat_group": f"r{r}",
                            "well": "w",
                            "image_file": name,
                            "x": c + offset + rng.normal(),
                            "y": rng.normal(),
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(fovs)


def test_one_figure_per_feature_with_points_median_and_quartiles():
    objects, fovs = _tables()
    figures = plots_of_data(
        objects, fovs, features=["x", "y"], group_cols=GROUPS, technical_col="well"
    )
    assert set(figures) == {"x", "y"} and all(len(v) == 1 for v in figures.values())
    figure = figures["x"][0]
    assert isinstance(figure, Figure)
    ax = figure.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "c0\n120 cells\n8 fields\n2 repeats",
        "c1\n120 cells\n8 fields\n2 repeats",
    ]
    assert len(ax.collections) >= 4  # points per condition and repeat, plus legend handles
    # Per condition and repeat cluster: the median and the quartiles' line, without the caps of an
    # interval and without a box (owner, 25 December 2026).
    assert sum(isinstance(c, LineCollection) for c in ax.collections) == 8 and not ax.patches
    title = ax.figure.caption
    assert (
        "the thin line holds the middle half of the cells (quartiles): it shows how the cells "
        "spread, not how sure the median is"
    ) in title
    assert "interval" not in title
    mine = objects[(objects["condition"] == "c1") & (objects["biological_repeat"] == "r0")]["x"]
    row = figure.cluster_summaries.set_index(["condition", "biological_repeat"]).loc[("c1", "r0")]
    drawn = row[["quartile_low", "median", "quartile_high"]].tolist()
    assert drawn == pytest.approx(np.percentile(mine, [25, 50, 75]))
    assert "each biological repeat side by side" in title
    # Repeats are labelled above their clusters; points are shaped by the well, and one
    # well per repeat needs no legend.
    assert sorted(t.get_text() for t in ax.texts) == ["r0", "r0", "r1", "r1"]
    assert ax.get_legend() is None
    assert "its shape the well" in title


def test_each_part_of_a_split_figure_describes_its_own_wells():
    """#179: both parts read the wells of all 14 conditions, not those they show."""
    objects, fovs = _tables(n_conditions=14, n_repeats=1, n_fields=4)
    first = sorted(fovs["condition"].unique())[:7]  # the conditions of the first part
    two = fovs["condition"].isin(first) & fovs["image_file"].str.endswith(("f2", "f3"))
    fovs.loc[two, "well"] = "w2"
    objects["well"] = objects["image_file"].map(dict(zip(fovs["image_file"], fovs["well"])))
    parts = plots_of_data(objects, fovs, features=["x"], group_cols=GROUPS, technical_col="well")[
        "x"
    ]
    assert parts[0].axes[0].get_legend() is not None
    assert parts[1].axes[0].get_legend() is None


def test_many_conditions_split_and_many_repeats_are_pooled():
    objects, fovs = _tables(n_conditions=14, n_repeats=1, n_fields=2)
    figures = plots_of_data(objects, fovs, features=["x"], group_cols=GROUPS, technical_col="well")
    assert len(figures["x"]) == 2
    # Split evenly over the two figures, never 12 and 2.
    assert "conditions 1 to 7 of 14" in figures["x"][0].axes[0].figure.caption
    assert "conditions 8 to 14 of 14" in figures["x"][1].axes[0].figure.caption
    objects, fovs = _tables(n_conditions=1, n_repeats=9, n_fields=2)
    figures = plots_of_data(objects, fovs, features=["x"], group_cols=GROUPS, technical_col="well")
    ax = figures["x"][0].axes[0]
    assert "each condition's biological repeats pooled (more than the 8" in ax.figure.caption
    assert sum(isinstance(c, LineCollection) for c in ax.collections) == 2 and not ax.texts
    # Too many technical replicates of one biological repeat to colour: a note instead of a
    # legend (well names are counted per repeat, so 9 fields a repeat, each its own well).
    objects, fovs = _tables(n_conditions=1, n_repeats=9, n_fields=9)
    wells = {name: f"w{i % 9}" for i, name in enumerate(fovs["image_file"])}
    objects["well"], fovs["well"] = objects["image_file"].map(wells), fovs["image_file"].map(wells)
    figures = plots_of_data(objects, fovs, features=["x"], group_cols=GROUPS, technical_col="well")
    ax = figures["x"][0].axes[0]
    assert ax.get_legend() is None
    assert "9 wells per biological repeat" in figures["x"][0].caption


def test_limits_and_declarations_are_enforced():
    objects, fovs = _tables()
    with pytest.raises(ValueError, match="max_features"):
        plots_of_data(objects, fovs, features=["x"] * 25, group_cols=GROUPS, technical_col="well")
    setup = Setup(readout="x", group_cols=tuple(GROUPS))
    with pytest.raises(ValueError, match="declared in the setup"):
        plots(objects, fovs, setup, features=["y"])


def test_workflow_plots_save_one_png_per_figure(tmp_path):
    objects, fovs = _tables()
    # Normalising needs positive control means: values around zero are shifted up.
    objects[["x", "y"]] += 10.0
    setup = Setup(
        readout="x",
        features=("x", "y"),
        control={"condition": "c0"},
        normalize="control_mean",
        group_cols=tuple(GROUPS),
    )
    figures = plots(
        objects, fovs, setup, features=["x", "y"], folder=tmp_path, technical_col="well"
    )
    assert set(figures) == {"x", "y"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.png", "y.png"]
    # Without a condition or repeat column the plot still draws: one group, one colour.
    bare_objects = objects.drop(columns=["condition", "biological_repeat"])
    bare_fovs = fovs.drop(columns=["condition", "biological_repeat"])
    figures = plots_of_data(
        bare_objects,
        bare_fovs,
        features=["x"],
        group_cols=["well"],
        technical_col="well",
    )
    assert [t.get_text() for t in figures["x"][0].axes[0].get_xticklabels()] == [
        "240 cells\n16 fields"
    ]


def test_the_morphobricks_technical_repeat_is_the_default_colour_and_bootstrap_unit():
    objects, fovs = _tables()
    wells = {name: f"w{i % 2}" for i, name in enumerate(fovs["image_file"])}
    objects["technical_repeat"] = objects["image_file"].map(wells)
    fovs["technical_repeat"] = fovs["image_file"].map(wells)
    # No group_cols: the MorphoBricks defaults find condition, repeat and technical_repeat.
    bare = objects.drop(columns="well"), fovs.drop(columns="well")
    figures = plots_of_data(*bare, features=["x"])
    ax = figures["x"][0].axes[0]
    title = ax.figure.caption
    assert "its shape the well\n" in title
    legend = ax.get_legend()
    assert legend.get_title().get_text().startswith("well,\nin order")
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == ["1st", "2nd"]


def test_a_field_without_observations_must_have_its_condition_in_the_fov_table():
    """#200: a layout column only the observations carry cannot place an empty field, which
    is refused rather than left out of the resampling."""
    rng = np.random.default_rng(0)
    objects = pd.DataFrame(
        {
            "position_id": np.repeat(["a", "b", "c", "d"], 5),
            "treatment": np.repeat(["X", "X", "Y", "Y"], 5),
            "f": rng.normal(size=20),
        }
    )
    fovs = pd.DataFrame({"position_id": ["a", "b", "c", "d", "e"]})
    arguments = {"features": ["f"], "condition_col": "treatment", "repeat_col": None}
    with pytest.raises(ValueError, match="add 'treatment' to the FOV table"):
        plots_of_data(objects, fovs, **arguments)
    fovs["treatment"] = ["X", "X", "Y", "Y", "Y"]
    assert len(plots_of_data(objects, fovs, **arguments)["f"]) == 1
    # Every field holds observations: the observations' values place them, as before.
    assert plots_of_data(objects, fovs.iloc[:4].drop(columns="treatment"), **arguments)["f"]


def test_h9_plots_raise_on_a_misspelt_column():
    objects, fovs = _two_repeats()
    common = {"features": ["x"]}
    for argument in ("condition_col", "repeat_col", "technical_col"):
        with pytest.raises(ValueError, match=f"{argument} 'Wrong' is not a column"):
            plots_of_data(objects, fovs, **{argument: "Wrong"}, **common)
    # The default condition and repeat columns may be absent.
    figures = plots_of_data(
        objects.drop(columns=["biological_repeat", "repeat_group"], errors="ignore"),
        fovs.drop(columns=["biological_repeat", "repeat_group"], errors="ignore"),
        group_cols=["condition", "technical_repeat"],
        **common,
    )
    assert len(figures["x"]) == 1


def test_h12_the_legend_counts_wells_within_each_repeat():
    spec = [("ctrl", f"r{r}", f"r{r}_w{i}", 3, 0, 0.1) for r in range(9) for i in range(2)]
    objects, fovs = _well_tables(spec, per_field=5)
    ax = plots_of_data(objects, fovs, features=["x"])["x"][0].axes[0]
    assert not ax.texts
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["1st", "2nd"]


def test_h4_repeats_left_out_of_the_layout_are_pooled_not_merged():
    spec = [("ctrl", f"r{r}", w, 4, 2.0 * r, 0.2) for r in range(3) for w in ("A", "B")]
    objects, fovs = _well_tables_with_empty_fields(spec, per_field=15)
    ax = plots_of_data(objects, fovs, features=["x"], repeat_col=None)["x"][0].axes[0]
    # Two shapes: each repeat's two wells in order, never well A of all repeats.
    title = ax.figure.caption
    assert "repeat not shown apart, pooled within each cluster" in title
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["1st", "2nd"]


def test_h5_only_the_technical_repeat_column_is_taken_by_itself():
    spec = [(c, "r1", "w", 6, m, 0.2) for c, m in (("ctrl", 0.0), ("drug", 3.0))]
    objects, fovs = _without_technical(*_well_tables_with_empty_fields(spec, per_field=15))
    renamed = objects.rename(columns={"condition": "treatment"})
    renamed_fovs = fovs.rename(columns={"condition": "treatment"})
    with pytest.raises(ValueError, match=r"hold \['treatment'\], which the figure does not"):
        plots_of_data(
            renamed, renamed_fovs, features=["x"], group_cols=["treatment", "biological_repeat"]
        )
    figures = plots_of_data(
        renamed,
        renamed_fovs,
        features=["x"],
        condition_col="treatment",
        group_cols=["treatment", "biological_repeat"],
    )
    ax = figures["x"][0].axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "ctrl\n90 cells\n6 fields\n1 repeat",
        "drug\n90 cells\n6 fields\n1 repeat",
    ]
    assert "coloured by technical repeat" not in ax.figure.caption


def test_h6_a_missing_technical_repeat_value_raises():
    spec = [("ctrl", "r1", w, 4, 0.0, 0.2) for w in ("A", "B", "C")]
    objects, fovs = _without_technical(*_well_tables_with_empty_fields(spec, per_field=15))
    fovs["well"] = [p.split("_")[2] for p in fovs["position_id"]]
    fovs.loc[fovs.index[:2], "well"] = None
    with pytest.raises(ValueError, match="2 rows of the FOV table have no 'well' value"):
        plots_of_data(objects, fovs, features=["x"], technical_col="well")


def test_h16_a_technical_column_of_the_fov_table_only_is_used():
    spec = [("ctrl", "r1", w, 4, 0.0, 0.2) for w in ("A", "B", "C")]
    objects, fovs = _without_technical(*_well_tables_with_empty_fields(spec, per_field=10))
    fovs["well"] = [p.split("_")[2] for p in fovs["position_id"]]
    ax = plots_of_data(objects, fovs, features=["x"], technical_col="well")["x"][0]
    title = ax.axes[0].figure.caption
    assert "its shape the well" in title
    assert len(ax.axes[0].get_legend().get_texts()) == 3


def test_p9_10_control_first_then_sorted_whatever_the_row_order():
    cells, fovs = _plate_tables()
    cells = cells.assign(condition=cells["condition"].map({"control": "mock", "drug": "a_drug"}))
    fovs = fovs.assign(condition=fovs["condition"].map({"control": "mock", "drug": "a_drug"}))
    shuffled = fovs.sample(frac=1, random_state=7)
    shuffled_cells = cells.sample(frac=1, random_state=8)
    overview = dataset_overview(
        shuffled_cells, shuffled, feature_cols=["area"], control={"condition": "mock"}
    )
    assert overview.layout["condition"].tolist()[:2] == ["mock", "mock"]
    assert "(condition: mock, a_drug)" in overview.summary(detail="full")
    assert "(biological_repeat: 2026_01_01, 2026_01_02)" in overview.summary(detail="full")
    short = " ".join(overview.summary().split())
    assert "2 conditions (mock, a_drug), 2 biological repeats (2026_01_01, 2026_01_02)" in short
    data = validate_input_tables(shuffled_cells, fovs=shuffled, feature_cols=["area"])
    layout = _layout(data, "condition", "biological_repeat", None, 6, "mock")
    assert layout.conditions == ["mock", "a_drug"]
    assert layout.repeats == ["2026_01_01", "2026_01_02"]
    assert _layout(data, "condition", "biological_repeat", None, 6).conditions == ["a_drug", "mock"]


def _pooled_wells():
    """9 biological repeats (more than are drawn side by side), 2 wells each named alike."""
    rng = np.random.default_rng(0)
    rows, fields = [], []
    for repeat in range(9):
        for well in range(2):
            shift = rng.normal(0, 3)
            for field in range(3):
                key = {
                    "condition": "c",
                    "biological_repeat": f"r{repeat}",
                    "repeat_group": f"r{repeat}",
                    "technical_repeat": f"w{well}",
                    "image_file": f"f{field}.tif",
                }
                fields.append(key)
                rows += [{**key, "x": shift + rng.normal()} for _ in range(10)]
    return pd.DataFrame(rows), pd.DataFrame(fields)


def test_h5_the_palette_note_and_limit_say_what_is_drawn():
    assert not any(colour in ("#8C8C8C", "#999999") for colour in COLOURS)
    with pytest.raises(ValueError, match="max_technical can be at most 8"):
        plots_of_data(*_pooled_wells(), features=["x"], max_technical=9)
    figure = plots_of_data(*_pooled_wells(), features=["x"], max_technical=1)["x"][0]
    # In the figure's words, never over its points.
    assert "the first 1 shaped in order, the others small dots" in figure.caption.lower()
    assert not any("small dots" in t.get_text() for t in figure.axes[0].texts)


def test_h10_df2_plots_give_the_top_places_to_the_best_ranked(monkeypatch):
    """The readout is plotted only when it ranks (owner, 2026-10-02: the report is neutral)."""
    seen = {}

    def spy(objects, fovs, *, features, value_note=None, **kwargs):
        seen["features"], seen["note"] = list(features), value_note
        return {}

    monkeypatch.setattr(figures_module, "plots_of_data", spy)
    ranking = FeatureRanking(
        pd.DataFrame(),
        pd.DataFrame({"feature": [READOUT, FEATURE_COLS[1]], "score": [3.0, 2.0]}),
        {},
    )
    objects, fovs = _acquisition(n_fovs=8, n_objects=6)
    plots(objects, fovs, _setup(), ranking=ranking, top=1)
    assert seen["features"] == [READOUT] and seen["note"] is None
    other_first = FeatureRanking(
        pd.DataFrame(),
        pd.DataFrame({"feature": [FEATURE_COLS[1], READOUT], "score": [3.0, 2.0]}),
        {},
    )
    plots(objects, fovs, _setup(), ranking=other_first, top=1)
    assert seen["features"] == [FEATURE_COLS[1]]
    plots(objects, fovs, _setup(normalize="control_mean"), ranking=ranking, top=1)
    assert seen["note"] == "relative to control"


def test_plots_of_data_refuses_no_feature():
    objects, fovs = _four_cell_tables()
    with pytest.raises(ValueError) as error:
        plots_of_data(objects, fovs, features=[])
    assert str(error.value) == "features must name at least one column"


def test_a_legend_in_a_font_of_tall_lines_is_not_cut_off(monkeypatch):
    # The height reserved was the default font's; a font with taller lines (Inter) lost its
    # last lines. A low constant stands for such a font on any computer.
    monkeypatch.setattr(_figure_layout, "LINE_INCHES", 0.05)
    figure = Figure(figsize=(6, 3))
    axes = figure.add_axes((0.1, 0.1, 0.8, 0.8))
    _figure_layout.set_legend(figure, ["Every observation a point, the median. " * 20] * 3)
    legend = figure.legend_artist.get_window_extent()
    assert legend.y0 >= 0 and legend.y1 <= axes.get_window_extent().y0


def test_a_condition_imaged_without_any_object_is_named_under_the_figure():
    """#200: its fields were acquired, so it is said, not dropped without a word."""
    objects, fovs = _tables(n_conditions=3)
    without = objects[objects["condition"] != "c2"]
    without = without[~((without["condition"] == "c1") & (without["biological_repeat"] == "r1"))]
    feature = next(c for c in objects.columns if c not in fovs.columns)
    figure = plots_of_data(without, fovs, features=[feature])[feature][0]
    said = "imaged, but without cells: c1 r1 (4 fields), c2 r0 (4 fields) and c2 r1 (4 fields)"
    assert said in figure.caption
    assert "imaged, but" not in plots_of_data(objects, fovs, features=[feature])[feature][0].caption
    with pytest.raises(ValueError, match="max_features"):
        plots_of_data(objects, fovs, features=[feature], max_features=True)


def test_the_axis_names_the_unit_and_the_n_leaves_out_what_is_not_counted():
    """Owner, 25 December 2026: "Nuclei area (µm²)" where the table has the unit, n under each
    condition; one observation per field is counted once, "single" is no repeat."""
    objects, fovs = _tables()
    common = {"features": ["x"], "group_cols": GROUPS, "technical_col": "well"}

    def label(**given):
        return plots_of_data(objects, fovs, **common, **given)["x"][0].axes[0].get_ylabel()

    assert label() == "x" and label(units={"x": "dimensionless"}) == "x"
    assert label(units={"x": "um^2"}) == "x (µm²)"
    # Normalised values have no unit left.
    assert label(units={"x": "um^2"}, value_note="relative to control") == "x (relative to control)"
    assert axis_name("Nuclei__area", None, "um^2") == "Nuclei area (µm²)"
    assert in_lines("Cells__area (relative to control)") == "Cells__area\n(relative to control)"
    one = objects.drop_duplicates("image_file").assign(biological_repeat="single")
    alone = fovs.assign(biological_repeat="single")
    for table in (one, alone):
        table["repeat_group"] = "single"
    ax = plots_of_data(one, alone, **common)["x"][0].axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["c0\n8 cells", "c1\n8 cells"]


def test_the_axis_of_values_relative_to_the_control_starts_at_0():
    """Owner, 31 December 2026: a graph that does not start at 0 is bad practice. A negative
    value stays inside the axis; other values keep the axis of their own range."""
    objects, fovs = _tables()
    common = {"features": ["x"], "group_cols": GROUPS, "technical_col": "well"}
    near = objects.assign(x=1 + 0.01 * np.tanh(objects["x"]))

    def limits(table, note="relative to control"):
        figure = plots_of_data(table, fovs, value_note=note, **common)["x"][0]
        return figure.from_zero, *figure.axes[0].get_ylim()

    zero, bottom, top = limits(near)
    assert zero and bottom == 0 and near["x"].max() < top < 1.1
    assert limits(near.assign(x=near["x"] - 0.99))[1] == 0  # no room below the smallest value
    zero, bottom, top = limits(near.assign(x=near["x"].where(near.index > 0, -0.5)))
    assert zero and bottom < -0.5 and top > near["x"].max()
    assert limits(near.assign(x=-near["x"]))[2] == 0
    zero, bottom, _ = limits(near, None)
    assert not zero and bottom > 0.9


def test_a_cluster_is_the_same_whatever_else_is_drawn_and_however_the_rows_are_sorted():
    objects, fovs = _tables()
    common = {"group_cols": GROUPS, "technical_col": "well"}

    def summaries(objects, fovs, features):
        return plots_of_data(objects, fovs, features=features, **common)["y"][0].cluster_summaries

    first = summaries(objects, fovs, ["y"])
    pd.testing.assert_frame_equal(summaries(objects, fovs, ["x", "y"]), first)
    shuffled = objects.sample(frac=1, random_state=1), fovs.sample(frac=1, random_state=2)
    pd.testing.assert_frame_equal(summaries(*shuffled, ["y"]), first)
