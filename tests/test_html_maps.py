"""The maps of the HTML page (``workflows._html_maps`` and its parts)."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _helpers_embedding import _cells
from _helpers_feature_tables import KEY

from morphocoverage import embedding
from morphocoverage._parallel import at_once
from morphocoverage.embedding import Embedding, embed
from morphocoverage.workflows import (
    Setup,
    _html_figures,
    _html_map_spaces,
    _html_maps,
    html_report,
    report,
)
from morphocoverage.workflows._feature_space import attached, space_names
from morphocoverage.workflows._file_names import unique_name
from morphocoverage.workflows._html_data import embedding_data, write_csv
from morphocoverage.workflows._html_figures import feature_figures
from morphocoverage.workflows._html_map_spaces import _maps, _with_umaps, started_umaps
from morphocoverage.workflows._html_map_text import combined_words, share_lines
from morphocoverage.workflows._html_maps import _set, _tables, embeddings
from morphocoverage.workflows._html_next import _declare_code, _membership_code
from morphocoverage.workflows._source import verify_rows, verify_source
from morphocoverage.workflows.answers import limits


def _finished(setup, tables, fovs):
    maps, placed = _maps(setup, tables, fovs, (), [])
    return _with_umaps(setup, maps, started_umaps(placed, at_once, 1)())


def test_an_embedding_only_combined_space_has_its_centred_map():
    objects, fovs, table = _cells()
    halves = {"D1": table[[*KEY, *(f"e{j}" for j in range(6))]]}
    halves["D2"] = table[[*KEY, *(f"e{j}" for j in range(6, 12))]]
    setup = Setup(control={"condition": "ctrl"}, normalize="control_mean", observation_unit="cell")
    merged, setup, _ = attached(objects, fovs, setup, halves)
    tables, _ = _tables(setup, merged, fovs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        maps = _finished(setup, tables, fovs)
    assert set(maps["centred"]) == {"Combined", "D1", "D2"}


def _grouped_cells():
    """Two conditions in three repeats, a quarter of every field's cells a group apart: the
    report always finds groups. A second table holds the same cells."""
    rng = np.random.default_rng(0)
    fovs = pd.DataFrame(
        [
            {"condition": c, "biological_repeat": r, "repeat_group": r, "position_id": f"{c}{r}{f}"}
            for r in ("r1", "r2", "r3")
            for c in ("ctrl", "drug")
            for f in range(4)
        ]
    )
    objects = fovs.loc[fovs.index.repeat(25)].reset_index(drop=True)
    objects["label_id"] = objects.groupby("position_id").cumcount() + 1
    apart = (objects["label_id"] % 4 == 0).to_numpy()
    for name, (one, other) in {"area": (20, 40), "speed": (5, 15), "aspect": (3, 9)}.items():
        objects[name] = rng.normal(np.where(apart, other, one), 1)
    table = objects[["condition", "biological_repeat", "position_id", "label_id"]].copy()
    for j in range(4):
        table[f"e{j}"] = rng.normal(np.where(apart, 5, 0), 1)
    return objects, fovs, table


@pytest.fixture(scope="module")
def labelled_twice(tmp_path_factory):
    """The report, its page and its maps' data on one table, its rows labelled once each and
    as concatenated without ``ignore_index``."""
    objects, fovs, table = _grouped_cells()
    setup = Setup(
        readout="area",
        features=("area", "speed", "aspect"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    runs = {}
    for name, index in (("one label a row", range(600)), ("repeated", [*range(200)] * 3)):
        given = objects.set_axis(index)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = report(given, fovs, setup, feature_tables={"DINO": table})
            folder = tmp_path_factory.mktemp("page")
            page = html_report(result, given, fovs, folder, feature_tables={"DINO": table})
        data = re.search(r'id="embedding-data">(.*?)</script>', page.read_text("utf-8")).group(1)
        runs[name] = (given, result, json.loads(data)["sets"])
    return runs


def test_a_table_with_repeated_row_labels_is_reported_as_without(labelled_twice):
    """The report stopped ("cannot reindex on an axis with duplicate labels") as soon as it
    found a group of cells."""
    (_, own, _), (_, repeated, _) = labelled_twice.values()
    assert own.results["populations"].populations.names
    assert repeated.summary() == own.summary()
    assert repeated.settings == {**own.settings, "rows_by_position": True}


def test_repeated_row_labels_neither_multiply_nor_mix_the_points():
    """A feature table's map drew each observation once for every row of its label, with the
    other rows' feature values (#480)."""
    objects, fovs, table = _grouped_cells()
    declared = Setup(readout="area", features=("area", "speed"), observation_unit="cell")
    drawn = []
    for index in (range(600), [*range(200)] * 3):
        merged, setup, _ = attached(objects.set_axis(index), fovs, declared, {"DINO": table})
        tables, _ = _tables(setup, merged, fovs)
        drawn.append(_finished(setup, tables, fovs)["raw"])
    own, repeated = drawn
    assert {"DINO", "Combined"} <= set(own) == set(repeated)
    assert {len(found.points) for view in drawn for found in view.values()} == {600}
    for name in own:
        pd.testing.assert_frame_equal(repeated[name].points, own[name].points)


def test_the_page_draws_repeated_row_labels_as_it_draws_others(labelled_twice):
    (_, _, own), (_, _, repeated) = labelled_twice.values()
    assert repeated == own  # every map, its points' groups and row numbers among it


def test_the_pages_code_labels_the_groups_own_cells_with_repeated_row_labels(labelled_twice):
    given, result, _ = labelled_twice["repeated"]
    found = result.results["populations"].populations
    name = found.names[-1]
    # Found by its clustering alone: labelled from the result.
    code = _declare_code(_membership_code(name, by_position=True), name, 0.25, name)
    scope = {"result": result, "objects": given}
    labelling = code[code.index("objects = ") : code.index("setup = ")]
    exec(labelling, scope)  # noqa: S102 - the page's own code, as a reader runs it
    expected = found.membership(name).reindex(range(600)).eq(1)
    assert 0 < expected.sum() < 600
    assert scope["objects"][name].tolist() == expected.tolist()


def test_the_combined_map_says_each_tables_share_of_each_axis():
    shares = {"named features": [0.42, 0.9], "DINOv2": [0.58, 0.1]}
    assert share_lines(shares, (0.3, 0.2)) == [
        "PC1: named features 42%, DINOv2 58%.",
        "PC2: named features 90%, DINOv2 10%.",
    ]


def _signed_tables():
    """Two conditions in three repeats; ``speed`` is negative, so it cannot be normalised."""
    rng = np.random.default_rng(0)
    rows = []
    for repeat in ("r1", "r2", "r3"):
        for condition, shift in (("ctrl", 0.0), ("drug", 2.0)):
            for field in range(4):
                for label in range(5):
                    rows.append(
                        {
                            "condition": condition,
                            "biological_repeat": repeat,
                            "repeat_group": repeat,
                            "image_file": f"{condition}_{repeat}_{field}.tif",
                            "label_id": label + 1,
                            "area": rng.normal(20 + shift, 2),
                            "speed": rng.normal(-5, 1),
                            "aspect": rng.normal(2, 0.2),
                        }
                    )
    objects = pd.DataFrame(rows)
    return objects, objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()


@pytest.fixture(scope="module")
def signed_report():
    objects, fovs = _signed_tables()
    setup = Setup(
        readout="area",
        features=("area", "speed", "aspect"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    return report(objects, fovs, setup), objects, fovs


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_umaps_are_started_apart_and_are_those_of_embed(tmp_path, monkeypatch):
    """Never more than ``UMAPS_BESIDE`` pieces, each map with its own coordinates."""
    objects, fovs, table = _grouped_cells()
    declared = Setup(readout="area", features=("area", "speed", "aspect"), observation_unit="cell")
    result = report(objects, fovs, declared, feature_tables={"DINO": table})
    merged, setup, _ = attached(objects, fovs, declared, {"DINO": table})
    started = []

    def start(function, *args):
        started.append((function.__name__, args))
        return at_once(function, *args)

    monkeypatch.setattr(_html_map_spaces, "UMAPS_BESIDE", 2)
    monkeypatch.setattr(embedding, "_MADE", {})  # none of the groups' maps to show again
    markup, *_ = embeddings(result, merged, fovs, tmp_path, start, workers=5)()
    assert [name for name, _ in started] == ["_ready", "_coordinates", "_coordinates", "_section"]
    assert [len(args[0]) for name, args in started if name == "_coordinates"] == [2, 2]
    started.clear()
    # Fewer workers than that: each UMAP apart, for the worker that joins later; the same maps.
    apart, *_ = embeddings(result, merged, fovs, tmp_path, start, workers=1)()
    assert [len(args[0]) for name, args in started if name == "_coordinates"] == [1, 1, 1, 1]
    assert _embedding_data(apart) == _embedding_data(markup)
    sets = _embedding_data(markup)["sets"]["raw"]
    for name, (columns, blocks) in space_names(setup).items():
        alone = embed(merged, fovs, features=columns, blocks=blocks, **setup.common)
        assert sorted(sets[name]["UMAP"]["x"]) == sorted(round(v, 4) for v in alone.points["umap1"])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_340_a_negative_control_mean_leaves_the_raw_views_and_says_why(signed_report, tmp_path):
    result, objects, fovs = signed_report
    markup, _, details, *_ = embeddings(result, objects, fovs, tmp_path)()
    data = json.loads(re.search(r'id="embedding-data">(.*?)</script>', markup).group(1))
    assert data["values"] == ["raw"]
    assert "not shown: in repeat r1, the control mean is negative for speed" in details
    _, specs = feature_figures(result, objects, fovs, tmp_path)
    assert all(list(spec["views"]) == ["raw"] for spec in specs)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_340_an_unexpected_error_of_a_view_is_not_hidden(signed_report, tmp_path, monkeypatch):
    result, objects, fovs = signed_report
    monkeypatch.setattr(_html_maps, "control_mean_problem", lambda *a, **k: None)
    monkeypatch.setattr(_html_figures, "normalisation_problem", lambda *a, **k: None)

    def broken(*args, **kwargs):
        raise ValueError("an unrelated error")

    monkeypatch.setattr(_html_maps, "normalize_to_control", broken)
    with pytest.raises(ValueError, match="an unrelated error"):
        embeddings(result, objects, fovs, tmp_path)()
    drawn = _html_figures.plots
    monkeypatch.setattr(
        _html_figures,
        "plots",
        lambda o, f, view, **k: broken() if view.normalize else drawn(o, f, view, **k),
    )
    with pytest.raises(ValueError, match="an unrelated error"):
        feature_figures(result, objects, fovs, tmp_path)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_75_the_page_counts_the_pcs_that_hold_90_percent(signed_report, tmp_path):
    result, objects, fovs = signed_report
    markup, *_ = embeddings(result, objects, fovs, tmp_path)()
    data = json.loads(re.search(r'id="embedding-data">(.*?)</script>', markup).group(1))
    caption = data["sets"]["raw"]["PCA"]["caption"]
    k = result.results["populations"].populations.settings["components"]
    assert f"values searched for groups, {k} PCs hold 90% of the variance" in caption
    assert caption.count("strongest loadings: ") == 2


def _embedding(points: pd.DataFrame) -> Embedding:
    settings = {
        "features": ["a", "b"],
        "umap_points": len(points),
        "n_neighbors": 5,
        "min_dist": 0.1,
        "fov_col": "field",
        "fov_key": [c for c in ("condition", "biological_repeat", "field") if c in points],
    }
    loadings = pd.DataFrame({"feature": ["a", "b"], "pc1": [0.6, -0.8], "pc2": [0.8, 0.6]})
    return Embedding(points, loadings.assign(top=False), (0.7, 0.3), settings)


def test_a_map_without_points_is_none_and_one_without_conditions_draws_them_alike():
    empty = pd.DataFrame({"pc1": [np.nan], "pc2": [np.nan], "field": ["f1"]})
    assert _set(_embedding(empty), "pc", {}, "raw") is None
    points = pd.DataFrame(
        {
            "pc1": [1.0, -2.0],
            "pc2": [0.5, 1.5],
            "umap1": [0.1, 0.2],
            "umap2": [0.3, 0.4],
            "field": ["f1", "f2"],
            "observation": [0, 1],
        }
    )
    drawn = _set(_embedding(points), "umap", {}, "raw", line="Neighbours: none.")
    assert drawn == {
        "about": "2 features",
        "x": [0.1, 0.2],
        "y": [0.3, 0.4],
        "cond": [0, 0],
        "labels": ["f1", "f2"],
        "fov": [0, 1],
        "field_cols": ["field"],
        "fields": [["f1", '[["f1", "str"]]'], ["f2", '[["f2", "str"]]']],
        "caption": (
            "UMAP of 2 standardised features (raw values), 2 observations (n_neighbors 5, "
            "min_dist 0.1); its axes have no units.\nNeighbours: none."
        ),
        "xlabel": "UMAP 1",
        "ylabel": "UMAP 2",
        "arrows": [],
        "obs": [0, 1],
        "z": {},
    }
    pca = _set(_embedding(points), "pc", {}, "raw")
    assert pca["cond"] == [0, 0]
    assert pca["arrows"] == [["a", 1.2, 1.6], ["b", -1.6, 1.2]]
    assert pca["caption"] == (
        "PCA of 2 standardised features (raw values): PC1 70% and PC2 30% of the variance; "
        "arrows: the 2 largest loadings.\n"
        "PC1, strongest loadings: b -0.80, a +0.60; a feature with + is higher to the right.\n"
        "PC2, strongest loadings: a +0.80, b +0.60; a feature with + is higher towards the top."
    )


def test_tables_whose_names_make_one_file_name_write_two(tmp_path):
    """Tables "A B" and "A_B" wrote one CSV, both links opening the second's data (#478), and
    "Area" and "area" are one file on Windows and macOS (#356)."""
    table = _grouped_cells()[2]
    maps = {}
    for name in ("A B", "A_B", "a_b"):
        points = table.assign(pc1=0.0, pc2=0.0)
        loadings = pd.DataFrame({"feature": [name], "pc1": [1.0], "pc2": [0.0], "top": [True]})
        maps[name] = SimpleNamespace(points=points, loadings=loadings)
    files = [tmp_path / Path(path).name for path, _ in embedding_data(maps, tmp_path)]
    assert len({str(path).casefold() for path in files}) == 6
    held = [pd.read_csv(p)["feature"].item() for p in files if "pca_loadings" in p.name]
    assert held == ["A B", "A_B", "a_b"]
    taken: set[str] = set()
    assert [_html_figures.file_stem(name, taken) for name in ("Area", "area")] == ["Area", "area_2"]


def test_the_page_refuses_feature_tables_the_report_was_not_run_on(labelled_twice, tmp_path):
    """The page drew its maps and data from whatever feature table it was given, beside answers
    computed from another (#359)."""
    objects, result, _ = labelled_twice["one label a row"]
    _, fovs, table = _grouped_cells()
    with pytest.raises(ValueError, match="feature_tables are not the tables"):
        html_report(
            result, objects, fovs, tmp_path, feature_tables={"DINO": table.assign(e0=table.e0 + 9)}
        )
    assert not (tmp_path / "report.html").exists()


def _few_vary(columns: dict[str, np.ndarray | float], table_columns: tuple[str, ...] = ()):
    """The grouped cells with ``columns`` replaced and the table's ``table_columns`` constant,
    and their Setup of three features."""
    objects, fovs, table = _grouped_cells()
    setup = Setup(
        readout="area",
        features=("area", "speed", "aspect"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    return objects.assign(**columns), fovs, table.assign(**dict.fromkeys(table_columns, 1.0)), setup


NO_MAP = limits.TEXT.answers["overall"]


def _cannot_tell(page: str) -> str:
    """The visible text of the card "What can this report not tell?", where the sections
    left out are explained (without its glossary tips)."""
    card = page[page.index('<section class="card" id="limits">') :].split("</section>")[0]
    text = re.sub(r"<[^>]+>", "", re.sub(r'<span class="tip"[^>]*>.*?</span>', "", card))
    return " ".join(text.split())


def _embedding_data(markup: str) -> dict:
    return json.loads(re.search(r'id="embedding-data">(.*?)</script>', markup).group(1))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_page_has_no_map_when_fewer_than_three_features_vary(tmp_path):
    """Three features declared, one constant: the page stopped ("an embedding needs at least
    3 features that vary")."""
    objects, fovs, _, setup = _few_vary({"aspect": 1.0})
    result = report(objects, fovs, setup)
    page = html_report(result, objects, fovs, tmp_path).read_text("utf-8")
    assert 'id="embedding-data"' not in page
    assert "Which cells are alike?" not in page
    assert NO_MAP in _cannot_tell(page)
    assert 'id="conditions"' in page
    assert not [*(tmp_path / "figures").glob("pca*"), *(tmp_path / "figures").glob("umap*")]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    ("columns", "table_columns", "mapped", "missing"),
    [
        ({"aspect": 1.0}, (), ["Combined", "DINO"], "Named features"),
        ({}, ("e0", "e1"), ["Combined", "Named features"], "DINO"),
        ({"aspect": 1.0}, ("e0", "e1"), ["Combined"], "Named features and DINO"),
    ],
)
def test_a_feature_table_of_too_few_varying_columns_has_no_map_and_is_named(
    tmp_path, columns, table_columns, mapped, missing
):
    objects, fovs, table, setup = _few_vary(columns, table_columns)
    tables = {"DINO": table}
    result = report(objects, fovs, setup, feature_tables=tables)
    page = html_report(result, objects, fovs, tmp_path, feature_tables=tables).read_text("utf-8")
    data = _embedding_data(page)
    assert data.get("tables", ["Combined"]) == mapped
    assert f"No map of {missing}: fewer than 3 features vary there." in page
    assert NO_MAP not in _cannot_tell(page)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_no_map_at_all_when_the_combined_space_varies_too_little(tmp_path):
    objects, fovs, table, setup = _few_vary(
        {"aspect": 1.0, "speed": 1.0}, ("e0", "e1", "e2")
    )  # area and e3 only
    tables = {"DINO": table}
    result = report(objects, fovs, setup, feature_tables=tables)
    page = html_report(result, objects, fovs, tmp_path, feature_tables=tables).read_text("utf-8")
    assert 'id="embedding-data"' not in page
    assert NO_MAP in _cannot_tell(page)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_feature_constant_once_normalised_leaves_the_raw_map_and_says_why(tmp_path):
    """A feature with one value per repeat varies on the raw values only."""
    objects, fovs, _, setup = _few_vary({})
    objects["aspect"] = objects["biological_repeat"].map({"r1": 1.0, "r2": 2.0, "r3": 3.0})
    markup, _, details, *_ = embeddings(report(objects, fovs, setup), objects, fovs, tmp_path)()
    assert _embedding_data(markup)["values"] == ["raw"]
    assert "they are not shown: fewer than 3 features vary once normalised." in details


@pytest.mark.parametrize("which", ["one label a row", "repeated"])
def test_the_page_refuses_the_reports_table_with_its_rows_under_other_labels(
    labelled_twice, which, tmp_path
):
    """The same rows sorted and labelled anew passed the check of the tables, and the page gave
    each group of cells to other cells (#359; ChatGPT review ke)."""
    given, result, _ = labelled_twice[which]
    fovs, table = _grouped_cells()[1:]
    found = result.results["populations"].populations
    if which == "one label a row":
        verify_rows(result.rows, given.iloc[::-1])  # each label moves with its row
    for other in (given.iloc[::-1].reset_index(drop=True), given.set_axis(range(1, 601))):
        verify_source(result.source, other, fovs)  # the values are the report's
        assert (
            not found.labels.reindex(other.index)
            .eq(found.labels.set_axis(range(600)).iloc[::-1].reset_index(drop=True))
            .all()
        )
        with pytest.raises(ValueError, match="its rows have other labels"):
            html_report(result, other, fovs, tmp_path, feature_tables={"DINO": table})
    assert not (tmp_path / "report.html").exists()


def test_a_feature_named_as_a_map_or_a_table_of_the_page_keeps_its_own_file(tmp_path):
    """The PCA overwrote the figure of a feature called ``pca_raw`` (ChatGPT review ke)."""
    objects, fovs, _ = _grouped_cells()
    names = {"area": "pca_raw", "speed": "tests_across"}
    setup = Setup(
        readout="pca_raw",
        features=("pca_raw", "tests_across", "aspect"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    objects = objects.rename(columns=names)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup)
        blocks, _ = feature_figures(result, objects, fovs, tmp_path)
        drawn = (tmp_path / "pca_raw.png").read_bytes()
        static = embeddings(result, objects, fovs, tmp_path)().markup
    assert (tmp_path / "pca_raw.png").read_bytes() == drawn
    assert any("figures/pca_raw.png" in block for block in blocks)
    assert "figures/pca_raw_2.png" in static and "figures/pca_raw_2.pdf" in static
    held = pd.DataFrame({"a": [1]})
    (tmp_path / "Tests_across_repeats.csv").write_text("kept")
    assert write_csv(held, tmp_path, "tests_across_repeats.csv").endswith("repeats_2.csv")
    assert (tmp_path / "Tests_across_repeats.csv").read_text() == "kept"


def test_two_spellings_of_one_accent_are_two_files():
    taken: set[str] = set()
    names = [unique_name(name, taken) for name in ("\u00e9", "e\u0301", "\u00c9")]
    assert names == ["\u00e9", "e\u0301_2", "\u00c9_3"]


def test_a_feature_left_out_never_decides_whether_the_maps_are_normalised(tmp_path):
    """A feature often missing is not read by the maps (#769), but without a control value in
    one repeat it still took the normalised maps away. The raw maps and their separation stay."""
    objects, fovs, _ = _grouped_cells()
    gone = objects["condition"].eq("ctrl") & objects["biological_repeat"].eq("r1")
    every = ("area", "speed", "aspect", "texture")
    setup = Setup(
        readout="area",
        features=every,
        unnamed_features=every,
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    csv, sets = [], []
    for texture in (objects["area"].where(~gone), objects["area"].where(~gone, 1.0)):
        folder = tmp_path / str(len(sets))
        folder.mkdir()
        given = objects.assign(texture=texture)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            read = setup if not sets else replace(setup, features=every[:3], unnamed_features=())
            result = report(given, fovs, read)
            markup, *_ = embeddings(result, given, fovs, folder)()
        assert list(result.setup.left_out_features or {}) == (["texture"] if not sets else [])
        sets.append(set(_embedding_data(markup)["sets"]))
        csv.append((folder / "separation.csv").read_text())
    assert sets == [{"raw", "normalised"}] * 2  # as without the feature
    assert csv[0] == csv[1]


def test_a_feature_named_population_is_drawn_beside_the_groups_found(tmp_path):
    """The page wrote the groups found over the feature, then refused it as not numeric."""
    objects, fovs, _ = _grouped_cells()
    drawn, menus = {}, {}
    both = {"speed": "population", "aspect": "population (groups found)"}
    for name, names in (("speed", {}), ("population", {"speed": "population"}), ("both", both)):
        given = objects.rename(columns=names)
        setup = Setup(
            readout="area",
            features=tuple(names.get(f, f) for f in ("area", "speed", "aspect")),
            control={"condition": "ctrl"},
            observation_unit="cell",
        )
        folder = tmp_path / name
        folder.mkdir()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = report(given, fovs, setup)
            markup, *_ = embeddings(result, given, fovs, folder)()
        assert result.results["populations"].populations.names
        drawn[name] = _embedding_data(markup)["sets"]["raw"]["PCA"]
        menu = markup.split('class="colour-by">')[1].split("</select>")[0]
        menus[name] = re.findall(r'<option value="([^"]*)">([^<]*)<', menu)
        assert len({value for value, _ in menus[name]}) == len(menus[name]) == 5
    assert drawn["population"]["pop"] == drawn["speed"]["pop"] == drawn["both"]["pop"]
    # The groups and the feature are two entries of the menu, with a value each.
    assert ("@population", "group") in menus["speed"]
    assert ("@population", "group") in menus["population"]
    assert ("population", "population") in menus["population"]
    assert set(drawn["speed"]["pop"]) > {0}
    assert drawn["population"]["z"]["population"] == drawn["speed"]["z"]["speed"]


def test_the_combined_caption_counts_the_features_of_every_explainable_table():
    # Before, "0 named features and 798 columns of 4 other tables".
    columns = {"shape": 20, "texture": 10, "DINOv2": 768}
    words = combined_words(columns, ("shape", "texture"))
    assert words.startswith("30 named features and 768 columns of the table DINOv2,")
    alone = combined_words({"shape": 20, "texture": 10}, ("shape", "texture"))
    assert alone.startswith("30 named features of 2 tables, standardised")
    assert combined_words({"named features": 17, "DINOv2": 768}).startswith("17 named")


def test_above_the_limit_both_maps_show_the_same_observations_and_say_so(monkeypatch, tmp_path):
    """The page carried every observation of the PCA: 90 MB for a million."""
    monkeypatch.setattr(embed, "__kwdefaults__", {**embed.__kwdefaults__, "max_points": 200})
    objects, fovs, _ = _grouped_cells()
    setup = Setup(
        readout="area",
        features=("area", "speed", "aspect"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        page = html_report(report(objects, fovs, setup), objects, fovs, tmp_path)
    data = json.loads(
        re.search(r'id="embedding-data">(.*?)</script>', page.read_text("utf-8")).group(1)
    )
    maps = data["sets"]["raw"]
    assert maps["PCA"]["all"] == maps["UMAP"]["all"] == 600
    assert len(maps["PCA"]["x"]) == len(maps["UMAP"]["x"]) == 200
    assert maps["PCA"]["obs"] == maps["UMAP"]["obs"]
    assert maps["PCA"]["least"] == maps["UMAP"]["least"] == 50  # of 200, for two conditions
    written = page.read_text("utf-8")
    assert (
        "drawn at random from 600 (the same share of each condition, but at least 50 of" in written
    )
    assert "outside.textContent = partShown(set, data.merged_words.sample)" in written
    assert "at least {least} cells of it" in data["merged_words"]["sample"]
