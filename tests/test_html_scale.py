"""The HTML report at scale (owner decisions of 2026-10-05): many conditions, many features
and long names. Small fixtures: 3 features and 16 conditions, a few fields each."""

import base64
import json
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from morphocoverage._palette import COLOURS, GREY, condition_palette
from morphocoverage._too_few import TOO_FEW
from morphocoverage._wording import shortened
from morphocoverage.embedding import _pca, _standardised, embed
from morphocoverage.plots import plots_of_data
from morphocoverage.plots_embedding import embedding_figures
from morphocoverage.plots_pairwise import D_CAP, pairwise_contrasts
from morphocoverage.sampling_unit import FeatureDiscovery
from morphocoverage.workflows import Setup, html_report, plots, report
from morphocoverage.workflows._html_data import (
    LINKED,
    files_answer,
    files_body,
    page_files,
)
from morphocoverage.workflows._html_heatmap import FOLD, _colour, heatmap
from morphocoverage.workflows._html_map_script import MAP_SCRIPT
from morphocoverage.workflows._html_map_sets import _set
from morphocoverage.workflows._html_plotly_script import PLOTLY_SCRIPT
from morphocoverage.workflows._html_static import map_text
from morphocoverage.workflows.answers.words import Words
from morphocoverage.workflows.figures import colour_note, highlighted
from morphocoverage.workflows.guided import rough_runtime

CONDITIONS = ["ctrl"] + [f"c{i:02d}" for i in range(1, 16)]


def _tables(conditions=CONDITIONS, features=("area", "speed", "aspect"), fields=2, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in ("2026_03_02", "2026_03_09", "2026_03_16"):
        batch = rng.normal(0, 0.3)
        for condition in conditions:
            shift = 4.0 if condition in ("c03", "c07") else 0.0
            for field in range(fields):
                for label in range(6):
                    row = {
                        "condition": condition,
                        "biological_repeat": repeat,
                        "repeat_group": repeat,
                        "image_file": f"{condition}_{repeat}_{field}.tif",
                        "label_id": label + 1,
                    }
                    for k, feature in enumerate(features):
                        row[feature] = rng.normal(20 + (shift if k == 0 else 0) + batch, 2)
                    rows.append(row)
    objects = pd.DataFrame(rows)
    fovs = objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    return objects, fovs


def _setup(features=("area", "speed", "aspect")):
    return Setup(
        readout=features[0],
        features=tuple(features),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )


def test_up_to_12_conditions_each_keep_their_own_colour():
    names = [f"c{i}" for i in range(12)]
    assert list(condition_palette(names, "c0").values()) == list(COLOURS)


def test_past_12_the_control_and_the_hits_are_coloured_the_rest_grey():
    names = ["ctrl", *[f"c{i:02d}" for i in range(1, 40)]]
    hits = [f"c{i:02d}" for i in range(39, 0, -1)]  # more hits than colours
    palette = condition_palette(names, "ctrl", hits)
    assert palette["ctrl"] == COLOURS[0]
    coloured = [c for c, colour in palette.items() if colour != GREY]
    assert coloured[0] == "ctrl" and len(coloured) == len(COLOURS)
    # The best hits keep a colour, each its own, and none the control's blue.
    assert [palette[h] for h in hits[:11]] == list(COLOURS[1:])
    assert list(palette.values()).count(COLOURS[0]) == 1
    # Without the control drawn, its blue stays unused.
    without = condition_palette(names[1:], "ctrl", hits)
    assert COLOURS[0] not in without.values()
    note = colour_note(palette, "the {shown} conditions reproducible across repeats")
    assert "the 11 conditions reproducible across repeats are in colour" in note
    assert "the other 28 are grey" in note
    assert colour_note(condition_palette(names[:5], "ctrl"), "x") == ""


def test_each_part_of_a_split_figure_colours_its_own_conditions():
    objects, fovs = _tables()
    figures = plots_of_data(objects, fovs, features=["area"], control={"condition": "ctrl"})["area"]
    assert len(figures) == 2
    for figure in figures:
        conditions = list(dict.fromkeys(figure.cluster_summaries["condition"]))
        assert conditions[0] == "ctrl" and figure.colours["ctrl"] == COLOURS[0]
        assert list(figure.colours.values()) == list(COLOURS[: len(conditions)])
        assert GREY not in figure.colours.values()


def test_a_figure_in_parts_says_its_legend_counts_them_all(tmp_path):
    """The legend sits under the first part and its n counts every condition, so a reader took
    it for that figure's."""
    from morphocoverage.workflows import Setup
    from morphocoverage.workflows._html_figures import feature_figures

    for conditions, said in ((CONDITIONS, True), (CONDITIONS[:3], False)):
        objects, fovs = _tables(conditions=conditions, features=("area",), fields=1)
        objects, fovs = (t.assign(repeat_group=t["biological_repeat"]) for t in (objects, fovs))
        setup = Setup(readout="area", control={"condition": "ctrl"}, observation_unit="cell")
        result = SimpleNamespace(setup=setup, discovery=None, results={})
        blocks, _ = feature_figures(result, objects, fovs, tmp_path, lambda _: {"area": "n = 1."})
        page = "".join(map(str, blocks))
        assert ("n = 1. The conditions are shown in 2 figures; n and the tests" in page) is said


def test_a_figure_past_12_conditions_greys_all_but_the_control_and_the_highlighted():
    objects, fovs = _tables()
    (figure,) = plots_of_data(
        objects,
        fovs,
        features=["area"],
        control={"condition": "ctrl"},
        max_conditions=16,
        highlight=["c07", "c03"],
    )["area"]
    assert figure.colours["c07"] == COLOURS[1] and figure.colours["c03"] == COLOURS[2]
    assert sum(colour == GREY for colour in figure.colours.values()) == 13
    assert "the other 13 in grey" in figure.caption


def test_repeat_names_wider_than_their_slot_are_slanted():
    objects, fovs = _tables(conditions=CONDITIONS[:12], features=("area",), fields=1)
    (figure,) = plots_of_data(objects, fovs, features=["area"], control={"condition": "ctrl"})[
        "area"
    ]
    names = [t for t in figure.axes[0].texts if t.get_text().startswith("2026_")]
    assert names and all(t.get_rotation() == 40 for t in names)


def test_a_split_figures_pairs_are_adjusted_over_its_own_pairs():
    objects, fovs = _tables(features=("area",), fields=1)
    setup = _setup(("area",))
    figures = plots(objects, fovs, setup)["area"]
    assert len(figures) == 2
    for figure in figures:
        conditions = list(dict.fromkeys(figure.cluster_summaries["condition"]))
        table = figure.pairwise
        n = len(conditions)
        assert len(table) == n * (n - 1) // 2
        assert set(table["first"]) | set(table["second"]) == set(conditions)
    # The p-values are those of the pairs tested over every condition.
    every = pairwise_contrasts(
        objects, fovs, feature="area", control="ctrl", random_state=setup.random_state
    )
    second = figures[1].pairwise.merge(every, on=["first", "second"], suffixes=("", "_every"))
    assert len(second) == len(figures[1].pairwise)
    assert np.allclose(second["p"], second["p_every"], equal_nan=True)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_maps_of_many_conditions_grey_all_but_the_control_and_the_hits():
    objects, fovs = _tables()
    embedding = embed(objects, fovs, features=["area", "speed", "aspect"], umap=False)
    figures = embedding_figures(embedding, control={"condition": "ctrl"}, highlight=["c03"])
    labels = [t.get_text() for t in figures["pca"].axes[0].get_legend().get_texts()]
    assert labels[0].startswith("the other 14 conditions")
    assert any(label.startswith("ctrl") for label in labels)
    assert any(label.startswith("c03") for label in labels) and len(labels) == 3


def test_the_legend_text_of_a_map_names_the_coloured_conditions_and_counts_the_grey():
    objects, fovs = _tables()
    embedding = embed(objects, fovs, features=["area", "speed", "aspect"], umap=False)
    drawn = {"control": {"condition": "ctrl"}, "highlight": ["c15", "c07"]}
    figure = embedding_figures(embedding, **drawn)["pca"]
    words = Words("cell", "cells")
    said = map_text(words, "raw", embedding, "3 features", "the loadings", figure)
    assert "(ctrl, n = 36; c07, n = 36; c15, n = 36; 13 more conditions, in grey)" in said


def test_the_embedding_is_built_at_once_and_holds_every_feature():
    features = [f"f{i:03d}" for i in range(120)]
    objects, fovs = _tables(conditions=CONDITIONS[:3], features=features, fields=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        embedding = embed(objects, fovs, features=features, umap=False)
    points = embedding.points
    z = [c for c in points.columns if c.startswith("z:")]
    assert z == [f"z:{f}" for f in features]
    assert list(points.columns[:2]) == ["condition", "biological_repeat"]
    assert list(points.columns[-4:]) == ["pc1", "pc2", "umap1", "umap2"]
    # The same values as built one column at a time before.
    z_values, _ = _standardised(objects[features].to_numpy(float))
    assert np.array_equal(points[z].to_numpy(), z_values)
    scores, _, _ = _pca(z_values)
    assert np.array_equal(points["pc1"].to_numpy(), scores[:, 0])
    assert points["umap1"].isna().all() and len(points) == len(objects)


def test_highlighted_takes_the_significant_conditions_else_the_candidates():
    class Discovery:
        pass

    tests = pd.DataFrame(
        {
            "condition": ["a", "b", "c", "a"],
            "d": [0.5, -2.0, 1.0, 3.0],
            "passes": [True, True, False, True],
            "confirmed": [False, True, False, False],
            "change": np.nan,
            "paired_values": "normalised",
        }
    )
    discovery = FeatureDiscovery(tests, pd.DataFrame(), {})
    assert highlighted(discovery) == (["b"], "the {shown} conditions reproducible across repeats")
    none = FeatureDiscovery(tests.assign(confirmed=False), pd.DataFrame(), {})
    assert highlighted(none)[0] == ["a", "b"]
    assert highlighted(None) == ([], "") and highlighted(Discovery()) == ([], "")


def test_without_a_d_the_largest_fold_changes_are_coloured_and_the_map_says_how_many():
    """A screen with one well per condition and repeat has no d: the first in the alphabet were in
    colour, called "the 11 conditions reproducible" of 59."""
    names = [f"c{i:02d}" for i in range(20)]
    folds = [1 + i / 10 for i in range(19)] + [0.1]
    tests = pd.DataFrame({"condition": names, "d": np.nan, "change": folds})
    tests["paired_values"], tests["passes"], tests["confirmed"] = "normalised", False, True
    hits, words = highlighted(FeatureDiscovery(tests, pd.DataFrame(), {}))
    assert hits == ["c19", *reversed(names[9:19])]
    note = colour_note(condition_palette(["ctrl", *names], "ctrl", hits), words)
    assert "11 of the 20 conditions reproducible across repeats, those with the largest" in note
    assert "fold change, are in colour; the other 9 are grey" in note
    with_d = FeatureDiscovery(tests.assign(d=range(20, 0, -1)), pd.DataFrame(), {})
    hits, words = highlighted(with_d)
    assert hits == names[:11] and "the largest Cohen's d" in words


def test_the_heatmap_scrolls_shortens_long_names_and_turns_when_conditions_outnumber():
    long = "siRNA_pool_against_CCT8_targeting_exon_3_batch_2026_03_15_plate_A_well_B07_4471"
    conditions = [long, *[f"c{i}" for i in range(5)]]
    tests = pd.DataFrame(
        {
            "feature": ["area"] * 6 + ["speed"] * 6,
            "condition": conditions * 2,
            "control_condition": "ctrl",
            "d": np.linspace(-1, 1, 12),
            "passes": False,
            "confirmed": False,
            "p_cells": 0.5,
            "p_paired": np.nan,
            "status": "ok",
            "repeats": 3,
        }
    )

    class Discovery:
        pass

    discovery = Discovery()
    discovery.tests = tests
    discovery.settings = {"repeat_col": "biological_repeat"}
    discovery.ranking = pd.DataFrame({"feature": ["area", "speed"]})
    svg = heatmap(discovery, conditions)
    assert 'class="heatmap-scroll"' in svg and "table-wrap" not in svg
    # More conditions than features: the conditions are the rows.
    rows = re.findall(r'class="hm-row"[^>]*>([^<]*)<', svg)
    columns = re.findall(r'class="hm-col"[^>]*>([^<]*)<', svg)
    # The control first, a grey row without a value.
    assert columns == ["area", "speed"] and rows[0] == "ctrl" and rows[2:] == conditions[1:]
    assert svg.count("<title>ctrl: the control</title>") == 2
    assert rows[1] == shortened(long, 60) and len(rows[1]) == 60 and "…" in rows[1]
    # Cut in the middle: names of a series that differ only at their end stay apart.
    assert rows[1].endswith(long[-5:])
    assert f"<title>{long}</title>" in svg
    # The axis titles follow their axes.
    titles = re.findall(r'class="hm-axis"[^>]*>([^<]*)<', svg)
    assert titles == ["feature, best-ranked first", "condition, against ctrl"]
    wide = heatmap(discovery, conditions[:1])
    assert re.findall(r'class="hm-axis"[^>]*>([^<]*)<', wide) == [
        "condition, against ctrl",
        "feature, best-ranked first",
    ]


@pytest.mark.parametrize("n_features", [1, 2, 5, 40])
def test_the_heatmaps_axis_titles_are_whole_inside_the_picture(n_features):
    """With few features the title up the side was cut at the bottom of the picture."""
    names = [f"f{i}" for i in range(n_features)]
    tests = pd.DataFrame({"feature": names, "condition": "drug", "control_condition": "ctrl"})
    tests = tests.assign(d=0.5, passes=False, confirmed=False, p_cells=0.5, status="ok", repeats=3)

    class Discovery:
        ranking = pd.DataFrame({"feature": names})

    Discovery.tests = tests
    Discovery.settings = {"repeat_col": "biological_repeat"}
    svg = heatmap(Discovery, ["drug"])
    width, height = map(int, re.search(r'viewBox="0 0 (\d+) (\d+)"', svg).groups())
    axes = re.findall(r'class="hm-axis" x="([\d.]+)" y="([\d.]+)"[^>]*>([^<]*)<', svg)
    assert len(axes) == 2
    for (x, y, title), along, room in zip(axes, (0, 1), (width, height), strict=True):
        middle, half = float((x, y)[along]), 7 * len(title) / 2  # 13 px, semi-bold
        assert half <= middle <= room - half, title


def test_files_past_the_budget_are_linked_the_others_are_carried(tmp_path):
    figures = tmp_path / "figures"
    figures.mkdir()
    (figures / "a.png").write_bytes(b"\x89PNG small")
    (figures / "b.csv").write_text("x\n1\n")
    (figures / "c.pdf").write_bytes(b"%PDF" + b"0" * 5000)
    files = page_files(tmp_path, {"report_short.txt": "text"}, [], budget=1000)
    assert base64.b64decode(files["figures/a.png"][1]) == b"\x89PNG small"
    assert base64.b64decode(files["figures/b.csv"][1]) == b"x\n1\n"
    assert files["figures/c.pdf"][1] == LINKED and files["figures/c.pdf"][2] == 5004
    assert files["report_short.txt"][1]
    said = files_answer(files, [])
    assert "The largest (" in said and "opens from the figures folder" in said
    everything = page_files(tmp_path, {}, [])
    assert all(entry[1] != LINKED for entry in everything.values())
    # Only what is true of every folder: no zip, and the tests' table is in the page alone.
    for given in (files, everything):
        assert "zip" not in files_answer(given, []) + files_body(given, "")


def test_plotly_strings_escape_only_what_html_reads():
    script = PLOTLY_SCRIPT
    assert "'&quot;'" not in script and "/[&<>]/g" in script


def test_the_runtime_estimate_is_said_in_minutes():
    # As measured on 4 cores: about 13 min and 50 min (stress runs, 2026-10-02 and -05).
    assert 9 * 60 <= rough_runtime(300, 3) <= 14 * 60
    assert 40 * 60 <= rough_runtime(100, 41) <= 55 * 60
    assert rough_runtime(100, 41, n_jobs=1) > rough_runtime(100, 41, n_jobs=4)


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    objects, fovs = _tables()
    setup = _setup()
    folder = tmp_path_factory.mktemp("scale")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup)
        path = html_report(result, objects, fovs, folder)
    return path.read_text(), folder


def test_the_page_of_16_conditions_is_written_with_grey_maps_and_a_search(page):
    text, _ = page
    data = json.loads(re.search(r'id="embedding-data">(.*?)</script>', text).group(1))
    assert len(data["conditions"]) == 16 and data["colours"][0] == COLOURS[0]
    assert data["colours"].count(GREY) >= 4 and data["grey"] == GREY
    assert 'class="find"' in text and 'id="embedding-conditions"' in text
    assert "are in colour; the other" in text
    # Each part of a split feature figure colours its own conditions, the control blue.
    specs = json.loads(re.search(r'id="feature-data">(.*?)</script>', text).group(1))
    for spec in specs:
        colours = [c["colour"] for c in spec["views"][spec["current"]]["conditions"]]
        assert colours == list(COLOURS[: len(colours)])
    # Each PNG once, by its button; none is shown.
    files = json.loads(re.search(r'id="files-data">(.*?)</script>', text).group(1))
    pngs = [name for name in files if name.endswith(".png")]
    assert pngs and all(base64.b64decode(files[name][1]).startswith(b"\x89PNG") for name in pngs)
    for name in pngs:
        assert text.count(f'data-file="{name}"') >= 1
    assert "<img" not in re.sub(r"<script.*?</script>", "", text, flags=re.DOTALL)


def test_static_pngs_of_wide_figures_are_drawn_at_most_3000_pixels(page):
    from PIL import Image

    _, folder = page
    widths = [Image.open(path).size[0] for path in (folder / "figures").glob("*.png")]
    assert widths and max(widths) <= 3000


def test_the_colour_menu_says_when_it_offers_only_the_best_ranked_features():
    from morphocoverage.workflows._html_map_controls import colour_menu

    data = {"populations": [], "features": [f"f{i}" for i in range(60)]}
    assert "the 60 best-ranked of 300 features" in colour_menu(data, 300)
    assert "best-ranked of" not in colour_menu(data, 60)


def test_long_condition_names_are_cut_in_the_static_matrices():
    long = "siRNA_pool_against_CCT8_targeting_exon_3_batch_2026_03_15_plate_A_well_B07_4471"
    objects, fovs = _tables(conditions=["ctrl", long, "c01"], features=("area",), fields=1)
    (figure,) = plots(objects, fovs, _setup(("area",)))["area"]
    labels = [t.get_text().split("\n")[0] for ax in figure.axes for t in ax.get_xticklabels()]
    labels += [t.get_text() for ax in figure.axes for t in ax.get_yticklabels()]
    assert long not in labels and shortened(long, 24) in labels and shortened(long, 30) in labels
    assert long in set(figure.pairwise["second"]) | set(figure.pairwise["first"])


def test_a_map_tells_apart_fields_of_one_name_and_the_selection_can_be_saved():
    # Two wells each with a field 1, and a field "1" in text: three fields, not one (#398).
    rng = np.random.default_rng(0)
    fovs = pd.DataFrame(
        {
            "condition": "ctrl",
            "biological_repeat": "r1",
            "technical_repeat": ["A", "B", "B"],
            "position_id": pd.Series([1, 1, "1"], dtype=object),
        }
    )
    objects = fovs.loc[fovs.index.repeat(5)].reset_index(drop=True)
    objects[["area", "speed", "aspect"]] = rng.normal(size=(15, 3))
    embedding = embed(objects, fovs, features=["area", "speed", "aspect"], umap=False)
    drawn = _set(embedding, "pc", {"ctrl": 0}, "raw")
    assert drawn["field_cols"] == ["condition", "biological_repeat", "technical_repeat", "field"]
    assert drawn["fov"] == [0] * 5 + [1] * 5 + [2] * 5
    texts = [field[:-1] for field in drawn["fields"]]
    assert texts[0] != texts[1] and texts[1] == texts[2]
    keys = [json.loads(field[-1]) for field in drawn["fields"]]
    assert keys[1][-1] == ["1", "int"] and keys[2][-1] == ["1", "str"]
    assert drawn["labels"][0] == "r1 · A · 1"  # the hover names the well
    assert "fields[set.fov[i]]" in MAP_SCRIPT and "Save these points (CSV)" in MAP_SCRIPT


def test_the_maps_arrow_labels_are_moved_apart_before_they_are_read():
    """Labels of arrows that end close together covered one another on the interactive map (the
    static map moves its own, ``plots_embedding._spread_labels``)."""
    drawn = MAP_SCRIPT.index(
        "Plotly.react(node, traces, layout, config);\n      mapLegend(set);\n      // Raised"
    )
    assert MAP_SCRIPT.index("spread(annotations); i += 1") > drawn
    assert "function spread(annotations)" in MAP_SCRIPT and "yshift" in MAP_SCRIPT


def _screen(conditions=20, n_features=4, d=np.nan):
    """The discovery of a screen with one well per condition and repeat."""
    rows = [
        {"feature": f"f{f}", "condition": f"c{c:02d}", "change": 1 + c / 10, "confirmed": c > 14}
        for f in range(n_features)
        for c in range(conditions)
    ]
    tests = pd.DataFrame(rows).assign(
        control_condition="ctrl", d=d, p_cells=np.nan, p_paired=0.01, paired_values="normalised",
        passes=False, status=TOO_FEW, repeats=4, normalised=False, balanced=False,
    )  # fmt: skip
    ranking = pd.DataFrame({"feature": [f"f{f}" for f in range(n_features)]})
    return FeatureDiscovery(tests, ranking, {"repeat_col": "biological_repeat"})


def test_without_a_d_the_heatmap_shows_the_fold_changes():
    """A screen has no d, and the page had no heatmap."""
    names = [f"c{i:02d}" for i in range(20)]
    page = heatmap(_screen(), names, "wells")
    rows = re.findall(r'class="hm-row"[^>]*>([^<]*)<', page)
    # The reproducible ones first, each group by its largest change.
    assert rows == ["ctrl", *reversed(names[15:]), *reversed(names[:15])]
    assert "f0, c19: ×2.90; p, repeats 0.010" in page and "×2.90 ✓</text>" in page
    assert "×1.00</text>" in page and "Cohen's d of" not in page and "●" not in page
    # Twice the control is in full colour, as a d of the cap is.
    full = re.search(r'fill="(#\w+)"/><text[^>]*>×2.90', page).group(1)
    assert full == _colour(D_CAP)[0] == re.search(r'fill="(#\w+)"/><text[^>]*>×2.00', page).group(1)
    assert "The colour is full from ×2 or ×0.5" in page
    # A difference in the unit of the feature has its number, and no colour.
    raw = _screen()
    raw.tests["paired_values"] = "raw"
    page = heatmap(raw, names, "wells")
    assert ">+2.9 ✓</text>" in page and FOLD["raw"] in page
    assert set(re.findall(r'fill="(#\w+)"/><text', page)) == {_colour(np.nan)[0]}
    # With one d the heatmap is that of d.
    assert "Colour, and number where it fits: Cohen's d" in heatmap(_screen(d=0.5), names, "wells")


def test_the_clustered_heatmap_can_have_the_conditions_as_rows():
    from morphocoverage.sampling_unit._condition_similarity import feature_tree
    from morphocoverage.workflows._html_similar import Clusters

    names = [f"f{i}" for i in range(4)]
    tree = feature_tree(np.random.default_rng(0).normal(size=(60, 4)), 0)
    clusters = Clusters(names, tree, None, "ctrl")
    page = heatmap(_screen(), [f"c{i:02d}" for i in range(20)], "wells", "", clusters)
    data = json.loads(re.search(r'class="hm-data">(.*?)</script>', page, re.DOTALL).group(1))
    assert data["features"][0] == "c19" and data["conditions"] == names
    assert data["rows"] == data["down"] == [None, *range(20)]
    assert sorted(data["cols"]) == [0, 1, 2, 3]
    assert np.shape(data["d"]) == np.shape(data["text"]) == (20, 4)
    assert data["text"][0] == ["×2.90 ✓"] * 4
    assert not data["tree"] and len(data["above"]) == 3 and not data["cuts"]
    assert data["across"] == [1, 2, 3]
    assert ">Columns<" in page
