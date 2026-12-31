"""The pictures of the observations behind a result, on drawn images (``_helpers_pictures``)."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from _helpers_entry import SET, SETTINGS, certain_identity, feature_output
from _helpers_pictures import drawn_run, outlines
from morphobricks_preprocessing import MANIFEST_FILENAME

from morphocoverage.workflows import Setup, _html_pictures, entry, html_report, report
from morphocoverage.workflows._cell_choice import choose, chosen_in
from morphocoverage.workflows._cell_images import (
    CellImages,
    NoPictures,
    _refuse_kinds,
    open_run,
    recorded_images,
    with_images,
)
from morphocoverage.workflows._cell_pictures import Pictures, edges, take_pictures

SETUP = Setup("area", features=["area", "DNA__mean"], control={"condition": "ctrl"}, n_jobs=1)
FILES = "figures/pictures.csv"


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    """The drawn images, their tables and the report on them."""
    images, objects, fovs = drawn_run(tmp_path_factory.mktemp("drawn"))
    setup = dataclasses.replace(SETUP, observation_unit="nucleus")
    return images, objects, fovs, report(objects, fovs, setup)


def _page(drawn, folder: Path, images: CellImages | None = None, **changed) -> str:
    """The page with the drawn images, some of its parts ``changed``."""
    given, objects, fovs, result = drawn
    if images is None and changed.pop("shown", True):
        images = given
    held = with_images(result, images)
    return html_report(held, objects, fovs, folder).read_text(encoding="utf-8")


def _section(page: str) -> str:
    return re.search(r'<section class="card" id="pictures">.*?</section>', page, re.DOTALL)[0]


def test_the_observations_are_the_closest_to_the_median_and_the_percentiles() -> None:
    """Equal distances (3 and 5 from 4) go by the field's name, then by the outline's number."""
    values = [9.0, 3.0, 5.0, 3.0, 5.0, 1.0, 4.0]
    fields = ["b", "b", "b", "a", "a", "a", "c"]
    table = pd.DataFrame({"value": values, "position_id": fields, "label_id": range(7)})
    chosen = chosen_in(table.assign(technical_repeat="single"))
    typical = chosen[chosen["view"] == "typical"]
    assert typical["label_id"].tolist() == [6, 3, 4] and set(typical["aimed_at"]) == {4.0}
    spread = chosen[chosen["view"] == "range"].set_index("chosen_as")
    assert spread["value"].to_dict() == {"low": 3.0, "middle": 4.0, "high": 5.0}
    # 10% of the values are below 2.2: 3 is closer than 1. 90% are below 6.6: 5 is closer than 9.
    assert spread["aimed_at"].round(1).to_dict() == {"low": 2.2, "middle": 4.0, "high": 6.6}


def test_the_outline_is_the_border_of_the_pixels_of_one_number() -> None:
    mask = np.zeros((6, 7), bool)
    mask[1:5, 2:6] = True
    assert sorted(edges(mask)) == [(2, 1, 2, 5), (2, 1, 6, 1), (2, 5, 6, 5), (6, 1, 6, 5)]
    mask[2, 3] = False  # a hole has its own border
    assert len(edges(mask)) == 8
    assert edges(np.zeros((3, 3), bool)) == []


def test_the_page_shows_the_observations_of_its_list(drawn, tmp_path) -> None:
    section = _section(_page(drawn, tmp_path))
    assert "What do the nuclei behind a result look like?" in section
    assert not re.search(r"\bcells?\b", re.sub(r"<[^>]*>", " ", section))
    listed = pd.read_csv(tmp_path / FILES)
    assert listed["picture"].all() and section.count("<image ") == len(listed)
    # Three close to the median and three across the range, in 2 conditions and 3 repeats.
    assert (listed.groupby(["feature", "view"]).size() == 18).all()
    objects = drawn[1]
    for (condition, repeat), rows in listed[listed["feature"] == "area"].groupby(
        ["condition", "biological_repeat"]
    ):
        mine = objects[
            (objects["condition"] == condition) & (objects["biological_repeat"] == repeat)
        ]
        typical = rows[rows["view"] == "typical"]
        apart = (mine["area"] - mine["area"].median()).abs().sort_values()
        shown = (typical["value"] - mine["area"].median()).abs()
        assert shown.tolist() == pytest.approx(apart.head(3).tolist())
        assert (typical["in_group"] == len(mine)).all()


def test_each_outline_and_scale_is_of_the_observation_measured(drawn, tmp_path) -> None:
    """The border drawn holds as many pixels as the area of the table, also where a neighbour
    touches it and where the image ends."""
    section = _section(_page(drawn, tmp_path))
    listed = pd.read_csv(tmp_path / FILES)
    shots = re.findall(
        r'<svg viewBox="0 0 (\S+) (\S+)".*?label_id (\d+): .*?<path d="(.*?)"', section
    )
    assert len(shots) == len(listed)
    areas = {}
    for (condition, repeat, position, label), rows in listed.groupby(
        ["condition", "biological_repeat", "position_id", "label_id"]
    ):
        drawn_in = outlines(condition, repeat, int(position[-1]))
        areas.setdefault(label, set()).add(int((drawn_in == label).sum()))
        assert len(rows)
    for _, _, label, path in shots:
        lines = [
            (int(x), int(y), way, int(n))
            for x, y, way, n in re.findall(r"M(\d+) (\d+)([hv])(\d+)", path)
        ]
        wide = {n for *_, way, n in lines if way == "h"}
        high = {n for *_, way, n in lines if way == "v"}
        assert len(lines) == 4 and high == {8} and len(wide) == 1
        assert 8 * wide.pop() in areas[int(label)]
    # Every picture of one view has one width: 1.2 times the longest side of its largest rectangle.
    # The page and the list have the same order: feature, view, repeat, condition.
    order = {c: i for i, c in enumerate(("ctrl", "drug"))}
    listed["at"] = listed["condition"].map(order)
    listed["view_at"] = listed["view"].map({"typical": 0, "range": 1})
    features = listed["feature"].drop_duplicates().tolist()
    listed["feature_at"] = listed["feature"].map(features.index)
    keys = ["feature_at", "view_at", "biological_repeat", "at", "place"]
    listed = listed.sort_values(keys).assign(shot=[float(w) for w, *_ in shots])
    listed["long"] = [max(int(n) for n in re.findall(r"[hv](\d+)", path)) for *_, path in shots]
    for _, rows in listed.groupby(["feature", "view"]):
        assert set(rows["shot"]) == {round(1.2 * rows["long"].max())}


def test_the_channel_and_the_brightness_follow_the_rules(drawn, tmp_path) -> None:
    section = _section(_page(drawn, tmp_path))
    listed = pd.read_csv(tmp_path / FILES)
    # The name of DNA__mean holds its channel; area has none, and DNA is where the nuclei stand out.
    assert set(listed["channel"]) == {"DNA"}
    limits = listed.groupby(["feature", "biological_repeat"])[["black", "white"]].nunique()
    assert (limits == 1).all(axis=None)
    # Under each view of each feature: its own scale bar.
    assert len(re.findall("White bar: [12] µm. Channel: DNA.", section)) == 4


def test_black_and_white_come_from_inside_the_outlines(tmp_path) -> None:
    """A bright neighbour, and what is around the outlines, change nothing; both are drawn white."""
    images, objects, fovs = drawn_run(tmp_path)
    shown, _ = choose(report(objects, fovs, SETUP), objects, objects)
    bright = shown[[s.feature for s in shown].index("DNA__mean")]
    (made,) = take_pictures(open_run(images), [bright], paired=True)
    for repeat, rows in bright.cells.groupby("shown_repeat"):
        inside = []
        for row in rows.itertuples():
            path = Path(row.condition, row.biological_repeat, row.position_id)
            pixels = tifffile.imread(tmp_path / "experiment" / f"{path}.ome.tif")[0]
            labels = outlines(row.condition, row.biological_repeat, int(row.position_id[-1]))
            inside.append(pixels[labels == row.label_id])
        low, high = np.percentile(np.concatenate(inside), [1, 99.8])
        assert made.limits[repeat] == pytest.approx((low, high))
        assert low > 500  # what is around the outlines is about 110


def test_one_legend_serves_the_section(drawn, tmp_path) -> None:
    section = _section(_page(drawn, tmp_path))
    assert section.count("<summary>Legend</summary>") == 1
    legend = section.split("<summary>Legend</summary>")[1].split("</details>")[0]
    # The text for a paper of each figure to download is in it.
    for feature in ("area", "DNA__mean"):
        assert f"Examples of nuclei for {feature}:" in legend and f"Range of {feature}:" in legend
    assert "each is shown once" in legend and legend.count("For a figure legend") == 1


def test_a_feature_that_nearly_repeats_one_shown_is_skipped(drawn, tmp_path) -> None:
    """The groups are those of the heatmap's clustered order; the section names what it skips."""
    images, objects, fovs, _ = drawn
    noise = np.random.default_rng(3).normal(0, 1, len(objects))
    objects = objects.assign(perimeter=2 * objects["area"] ** 0.5, other=noise)
    names = ["area", "perimeter", "DNA__mean", "other"]
    result = report(objects, fovs, dataclasses.replace(SETUP, features=names))
    ranked = result.discovery.top(4)
    shown, skipped = choose(result, objects, objects)
    first, second = sorted(("area", "perimeter"), key=ranked.index)
    assert skipped[second] == first and second not in [s.feature for s in shown]
    section = _section(_page((images, objects, fovs, result), tmp_path))
    assert "Skipped, as nearly the same as a feature shown" in section
    assert f"{second} (like {first})" in section and f"<h3>{second}</h3>" not in section


def test_the_conditions_have_one_order_and_the_control_is_first() -> None:
    """By name after the control, whatever the size of the difference."""
    rows = [
        (name, repeat, i, 5.0 + size + i / 10, 5.0 - (size == 1) * 9 + i / 7)
        for name, size in (("a", 1), ("b", 9), ("ctrl", 0), ("d", 5))
        for repeat in ("r1", "r2", "r3")
        for i in range(8)
    ]
    columns = ["condition", "biological_repeat", "label_id", "area", "other"]
    objects = pd.DataFrame(rows, columns=columns)
    objects["repeat_group"] = objects["biological_repeat"]
    objects = objects.assign(technical_repeat="single", position_id="f1")
    fovs = objects.drop(columns=["label_id", "area", "other"]).drop_duplicates()
    setup = dataclasses.replace(SETUP, features=["area", "other"])
    shown, _ = choose(report(objects, fovs, setup), objects, objects)
    assert len(shown) == 2
    assert all(list(s.conditions) == ["ctrl", "a", "b", "d"] for s in shown)


def test_one_or_two_observations_are_shown_once_each(drawn, tmp_path) -> None:
    images, objects, fovs, _ = drawn
    table = pd.DataFrame({"value": [1.0, 9.0], "position_id": "a", "label_id": [1, 2]})
    table = table.assign(technical_repeat="single")
    for n, names in ((1, ["middle"]), (2, ["low", "high"])):
        chosen = chosen_in(table.head(n))
        spread = chosen[chosen["view"] == "range"]
        assert spread["chosen_as"].tolist() == names and spread["label_id"].is_unique
        assert (chosen["view"] == "typical").sum() == n
    # Three equal values: three observations, not the same one three times.
    same = pd.concat([table, table.assign(label_id=[3, 4])]).assign(value=5.0)
    assert chosen_in(same).groupby("view")["label_id"].nunique().tolist() == [3, 3]
    few = (objects["condition"] == "drug") & (objects["biological_repeat"] == "r2")
    objects = objects[
        ~few | (objects["label_id"].isin([12, 13]) & (objects["position_id"] == "img0"))
    ]
    section = _section(_page((images, objects, fovs, report(objects, fovs, SETUP)), tmp_path))
    assert "only 2 here" in section and "only 3 here" not in section


def test_the_static_figure_names_low_middle_and_high(drawn) -> None:
    images, objects, _, result = drawn
    shown, _ = choose(result, objects, objects)
    pictures = take_pictures(open_run(images), shown, paired=True)[0]
    for view, named in (("range", 6), ("typical", 0)):
        figure = _html_pictures._figure(pictures, view, paired=True)
        texts = [t.get_text().split("\n")[0] for t in figure.axes[0].texts]
        assert [texts.count(name) for name in ("low", "middle", "high")] == [named] * 3
        plt.close(figure)


def test_conditions_with_other_repeats_share_one_black_and_white(drawn) -> None:
    """Different patients for each condition: no repeat holds both, so one scale for all."""
    images, objects, _, result = drawn
    shown, _ = choose(result, objects, objects)
    (one, *_), (each, *_) = (take_pictures(open_run(images), shown, p) for p in (False, True))
    assert len(set(one.limits.values())) == 1 < len(each.limits) == len(one.limits)


def _without_date(page: str) -> str:
    return re.sub(r"Generated [^<]*", "", page)


def test_without_images_the_page_is_the_same_as_before(drawn, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")  # the date inside each PDF
    before = _page(drawn, tmp_path / "a", shown=False)
    result = drawn[3]
    assert with_images(result, None) is result and "pictures" not in before
    after = _page(drawn, tmp_path / "b")
    menu = re.search(r'<a href="#pictures">.*?</a>', after)[0]
    # With them, one section and one line of the menu are added; the other sections stay.
    cards = re.compile(r'<section class="card" id="(\w[\w-]*)">.*?</section>', re.DOTALL)
    kept = {m[1]: m[0] for m in cards.finditer(after) if m[1] not in ("pictures", "files")}
    assert menu and kept == {m[1]: m[0] for m in cards.finditer(before) if m[1] != "files"}
    assert _without_date(before) == _without_date(_page(drawn, tmp_path / "c", shown=False))


def test_a_missing_or_changed_file_leaves_an_empty_place(tmp_path) -> None:
    images, objects, fovs = drawn_run(tmp_path / "run")
    drawn = images, objects, fovs, report(objects, fovs, SETUP)
    (tmp_path / "run/experiment/ctrl/r1/img0.ome.tif").unlink()
    mask = tmp_path / "run/masks/drug/r2/img1_nuclei.tif"
    held = tifffile.imread(mask)  # the same size, other numbers
    tifffile.imwrite(mask, np.where(held == 11, 12, held), metadata={"axes": "YX"})
    section = _section(_page(drawn, tmp_path / "out"))
    listed = pd.read_csv(tmp_path / "out" / FILES)
    keys = listed[["condition", "biological_repeat", "position_id"]].agg("/".join, axis=1)
    assert (listed["picture"] == ~keys.isin(["ctrl/r1/img0", "drug/r2/img1"])).all()
    empty = int((~listed["picture"]).sum())
    assert empty and section.count("no picture</div>") == empty
    assert f"{empty} of the {len(listed)} pictures are empty" in section


def test_a_file_copied_with_a_new_date_is_still_the_one_measured(tmp_path) -> None:
    images, *_ = drawn_run(tmp_path)
    for path in (tmp_path / "masks").rglob("*.tif"):
        path.write_bytes(path.read_bytes())
    assert all(field.unchanged() for field in open_run(images).values())


def _why(drawn, folder: Path, **changes) -> str:
    images = dataclasses.replace(drawn[0], **changes)
    section = _section(_page(drawn, folder, images))
    assert "<svg" not in section and "This assumes" not in section
    return section


def test_one_line_says_why_there_are_no_pictures(drawn, tmp_path) -> None:
    gone = _why(drawn, tmp_path, run_folder=tmp_path / "gone")
    assert "the images of these nuclei were not found" in gone and str(tmp_path / "gone") in gone
    again = _why(drawn, tmp_path, manifest_sha256="0" * 64)
    assert "prepared again after the nuclei were measured" in again
    assert "made their outline numbers itself" in _why(drawn, tmp_path, numbered=False)
    # Images without any outline of the type measured.
    assert "none of the images or outlines could be read" in _why(drawn, tmp_path, mask="cells")


def test_a_table_without_outline_numbers_has_no_pictures(drawn, tmp_path) -> None:
    images, objects, fovs, _ = drawn
    objects = objects.drop(columns="label_id")
    held = with_images(report(objects, fovs, SETUP), images)
    page = html_report(held, objects, fovs, tmp_path).read_text(encoding="utf-8")
    assert "the table has no outline number" in _section(page)


@pytest.mark.parametrize(
    ("change", "key"),
    [
        ({"z_count": 5}, "stack"),
        ({"t_count": 5}, "stack"),
        ({"roles": ("Y", "X", "S")}, "colour"),
        ({"inventory_sha256": "0"}, "zarr"),
    ],
)
def test_films_stacks_and_colour_images_are_refused(drawn, change, key) -> None:
    entry_of = next(iter(open_run(drawn[0]).values())).entry
    _refuse_kinds([entry_of])
    with pytest.raises(NoPictures) as why:
        _refuse_kinds([entry_of, dataclasses.replace(entry_of, **change)])
    assert why.value.key == key and key in _html_pictures.TEXT.why


def _named(folder: Path, run: Path) -> None:
    """The feature output at ``folder`` names the images of ``run``, as MorphoFeature does."""
    path = folder / MANIFEST_FILENAME
    held = json.loads(path.read_text(encoding="utf-8"))
    mask = {"object_sets": [SET], "source_type": "nuclei", "representation": "instances"}
    held["inputs"] = {"preprocessing_run": {"folder": str(run)}, "masks": {"masks": [mask]}}
    path.write_text(json.dumps(held), encoding="utf-8")


def test_a_feature_output_names_its_images(tmp_path) -> None:
    source = feature_output(tmp_path)
    assert recorded_images(source, SET) is None  # it names none
    _named(source, tmp_path / "run")
    assert recorded_images(source, SET) == CellImages(tmp_path / "run", "nuclei")
    assert recorded_images(source, SET, "none") is None
    assert recorded_images(source, SET, str(tmp_path / "moved")).run_folder == tmp_path / "moved"
    assert recorded_images(source, "Other") is None


def test_the_entry_says_why_or_is_asked_for_none(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(entry, "brick_identity", certain_identity)
    source = feature_output(tmp_path)
    _named(source, tmp_path / "run")
    settings = {"entry": {**SETTINGS["entry"], "n_jobs": 1}}
    page = entry.run_folder(source, tmp_path / "a", settings=settings).output / "report.html"
    assert '<p class="answer">No pictures: ' in _section(page.read_text(encoding="utf-8"))
    settings["entry"]["images"] = "none"
    page = entry.run_folder(source, tmp_path / "b", settings=settings).output / "report.html"
    assert 'id="pictures"' not in page.read_text(encoding="utf-8")


def test_the_section_stops_at_its_size(drawn, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(_html_pictures, "MOST_BYTES", 1)
    section = _section(_page(drawn, tmp_path))
    assert pd.read_csv(tmp_path / FILES)["feature"].nunique() == 1  # the first one always
    assert "Not shown: " in section
    # The feature left out leaves no file behind: two views of one feature, PDF and PNG.
    assert len(list((tmp_path / "figures").glob("pictures_*"))) == 4


def test_the_size_counts_the_files_to_download(drawn, tmp_path, monkeypatch) -> None:
    """More than both features' markup, less than their markup and files."""
    section = _section(_page(drawn, tmp_path / "a"))
    files = sum(p.stat().st_size for p in (tmp_path / "a/figures").glob("pictures_*"))
    monkeypatch.setattr(_html_pictures, "MOST_BYTES", len(section) + files // 2)
    _page(drawn, tmp_path / "b")
    assert pd.read_csv(tmp_path / "a" / FILES)["feature"].nunique() == 2
    assert pd.read_csv(tmp_path / "b" / FILES)["feature"].nunique() == 1


def test_every_condition_of_an_unpaired_design_is_shown() -> None:
    """Ten patients in each condition, named after it: the first eight of each are shown."""
    rows = [
        (name, f"{name}{patient}", i, 5.0 + 4 * (name == "drug") + patient / 50 + i / 10)
        for name in ("ctrl", "drug")
        for patient in range(10)
        for i in range(8)
    ]
    objects = pd.DataFrame(rows, columns=["condition", "biological_repeat", "label_id", "area"])
    objects["repeat_group"] = objects["biological_repeat"]
    objects = objects.assign(technical_repeat="single", position_id="f1")
    fovs = objects.drop(columns=["label_id", "area"]).drop_duplicates()
    setup = dataclasses.replace(SETUP, features=["area"], design="unpaired")
    (shown,), _ = choose(report(objects, fovs, setup), objects, objects)
    assert list(shown.conditions) == ["ctrl", "drug"]
    assert shown.repeats == [f"{name}{i}" for name in ("ctrl", "drug") for i in range(8)]
    assert shown.left_out == ["ctrl8", "ctrl9", "drug8", "drug9"]
    # The static figure starts each line at the left: eight repeats wide, not sixteen.
    pictures = Pictures(shown, [None] * len(shown.cells), width={"typical": 10.0})
    figure = _html_pictures._figure(pictures, "typical", paired=False)
    names = {t.get_text(): t.get_position() for t in figure.axes[0].texts}
    assert names["ctrl0"][0] == names["drug0"][0] == 0 and names["ctrl0"][1] < names["drug0"][1]
    assert max(x for x, _ in names.values()) < 8 * 3.3
    plt.close(figure)
