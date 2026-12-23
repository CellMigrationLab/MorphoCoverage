"""A repeat that rests on very few observations still counts in full, and the report says so
where the conditions are compared and in the plan (``sampling_unit._few_observations``, #787):
words only, on the published CCT8 cells (CC BY 4.0, data/lab/cct8_cdm_morphology)."""

from __future__ import annotations

import html
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit.contrast import condition_contrast
from morphocoverage.workflows import Setup, html_report, report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "lab"))
import catalog

DATA = catalog.load("cct8_cdm_morphology")
IN_FULL = "but counted in full, like every other repeat, in"


def _cut(kept: int, *conditions: str) -> pd.DataFrame:
    """The cells, with only ``kept`` of each of ``conditions`` in repeat 3."""
    objects = DATA.objects
    small = (objects["biological_repeat"] == "3") & objects["condition"].isin(conditions)
    few = objects[small].groupby("condition").head(kept)
    return pd.concat([objects[~small], few]).reset_index(drop=True)


def _text(objects: pd.DataFrame, unit: str = "cell", full: bool = False, **settings) -> str:
    contrast = condition_contrast(
        objects,
        DATA.fovs[DATA.fovs["biological_repeat"].isin(objects["biological_repeat"])],
        feature="Area",
        control=DATA.control,
        observation_unit=unit,
        n_permutations=99,
        **settings,
    )
    return " ".join(contrast.summary(detail="full" if full else "short").split())


@pytest.mark.parametrize("full", [False, True])
def test_a_condition_with_few_observations_is_named_in_the_test_and_in_the_plan(full):
    text = _text(_cut(2, "siCCT8#8"), "nucleus", full)
    says = "siCCT8#8 has 2 nuclei in biological repeat 3: its average there is uncertain"
    assert text.count(says) == 2
    # The one sentence on very small repeats, extended.
    assert f"the other 2 biological repeats. {says}, {IN_FULL} the test across repeats." in text
    assert f"{says}, {IN_FULL} this plan. siCCT8#8 also counts as a condition in the plan" in text


def test_a_repeat_of_one_observation_does_not_count_in_the_repeats_needed_and_said_so():
    text = _text(_cut(1, "siCCT8#8"))
    assert "siCCT8#8 has 1 cell in biological repeat 3" in text
    assert (
        "counted in full in the change shown; this repeat does not count in the number of "
        "repeats needed." in text
    )


def test_the_repeats_needed_are_those_without_the_repeat_of_one_observation():
    # What the sentence says: the plan's effect and variation leave the repeat out, the change
    # shown does not.
    def plan(objects):
        contrast = condition_contrast(
            objects,
            DATA.fovs,
            feature="Area",
            control=DATA.control,
            observation_unit="cell",
            n_permutations=99,
        )
        return contrast.plan.set_index("condition").loc["siCCT8#8"]

    one = plan(_cut(1, "siCCT8#8"))
    none = plan(_cut(0, "siCCT8#8"))
    assert one["repeats_needed"] == none["repeats_needed"]
    assert one["change"] != none["change"]


def test_a_small_control_is_named_once_for_its_conditions():
    text = _text(_cut(2, "siCTRL"))
    assert text.count("siCTRL has 2 cells in biological repeat 3") == 2
    assert "also count" not in text  # the control is not one of the conditions planned


def test_one_value_per_repeat_even_repeats_and_two_repeats_are_never_warned():
    objects = DATA.objects
    one = objects.groupby(["condition", "biological_repeat"]).head(1)
    two = objects[objects["biological_repeat"].isin(["1", "2"])]
    single = objects[objects["biological_repeat"] == "1"]
    for table in (one, objects, two, single):
        assert "uncertain, but counted" not in _text(table.reset_index(drop=True))


def test_no_number_changes_with_the_words(monkeypatch):
    objects = _cut(2, "siCCT8#8")
    said = _text(objects)
    for module in ("cells_text.few_in_test", "repeat_plan_text.few_in_plan"):
        monkeypatch.setattr(f"morphocoverage.sampling_unit.{module}", lambda *a, **k: "")
    silent = _text(objects)
    without = re.sub(r"siCCT8#8 has 2 cells .*?(across repeats\.|for the others\.) ?", "", said)
    assert without == silent


def test_the_page_says_it_in_the_comparison_and_under_the_plan(tmp_path):
    objects = _cut(2, "siCCT8#8")
    # Round is reproducible across repeats already; the plan is Area's.
    setup = Setup(
        readout="Area", features=["Area", "Round"], control=DATA.control, observation_unit="cell"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, DATA.fovs, setup)
        page = html_report(result, objects, DATA.fovs, tmp_path).read_text(encoding="utf-8")
    says = html.escape("siCCT8#8 has 2 cells in biological repeat 3: its average there is")
    assert says in page
    assert f"<p>{says} uncertain, {IN_FULL} this plan." in page


def test_it_is_said_too_where_the_exploratory_test_is_not_run(tmp_path):
    # 1, 1, 1 and 9 lanes: too few in a typical repeat, so the test across repeats decides alone.
    rng = np.random.default_rng(4)
    held = {(c, r): 1 if c == "siA" and r != "4" else 9 for c in ("ctrl", "siA") for r in "1234"}
    fovs = pd.DataFrame(
        [{"condition": c, "biological_repeat": r, "image_file": f"{c}_{r}.tif"} for c, r in held]
    )
    fovs["repeat_group"] = fovs["biological_repeat"]
    objects = fovs.loc[fovs.index.repeat(list(held.values()))].drop(columns="repeat_group")
    objects = objects.reset_index(drop=True)
    objects["label_id"] = range(len(objects))
    objects["area"] = rng.normal(10, 1, len(objects)) + 5 * objects["condition"].eq("siA")
    objects["length"] = rng.normal(10, 1, len(objects))
    settings = {"control": {"condition": "ctrl"}, "observation_unit": "lane"}
    setup = Setup(readout="area", features=["area", "length"], **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        contrast = condition_contrast(objects, fovs, feature="area", n_permutations=99, **settings)
        result = report(objects, fovs, setup)
        page = html_report(result, objects, fovs, tmp_path).read_text(encoding="utf-8")
    says = "siA has 1 lane in biological repeat 1"
    for text in (" ".join(contrast.summary(detail="short").split()), page):
        assert "decides alone" in text and says in text
        assert f"{IN_FULL} the test across repeats." in text
        # The plan of siA shows no change, so nothing is said to count in it.
        assert "in the change shown" not in text and f"{IN_FULL} this plan" not in text
    plan = contrast.plan.set_index("condition").loc["siA"]
    assert np.isnan(plan["change"])
