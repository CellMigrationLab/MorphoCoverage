"""With several controls, a condition listed under none of them is described and never compared:
the readings and the page say so (the data check: ``test_data_check``)."""

import re

import pytest
from _helpers_sampling_unit import _flat
from ecm_design import tables

from morphocoverage.sampling_unit.contrast import condition_contrast
from morphocoverage.sampling_unit.reading_text import readings_parts
from morphocoverage.workflows import Setup, html_report, report

FAST = {"n_permutations": 99, "n_draws": 10, "object_counts": ()}
OWN = [
    ("VEC_SiCol6a1", "VEC_SiNC"),
    ("VEC_SiFBN2", "VEC_SiNC"),
    ("THBS5_SiCol6a1", "THBS5_SiNC"),
    ("THBS5_SiFBN2", "THBS5_SiNC"),
    ("THBS5", "VEC"),
    ("VEC_SiNC", "VEC"),
    ("THBS5_SiNC", "THBS5"),
]


@pytest.fixture(scope="module")
def ecm():
    return tables(effects={"THBS5_SiCol6a1": 0.4})


def test_a_condition_under_none_of_the_controls_is_said_not_compared(ecm):
    """It was described everywhere and compared nowhere, without a word (#832)."""
    objects, fovs = ecm
    pairs = [("THBS5", "VEC"), ("VEC_SiCol6a1", "VEC_SiNC")]
    contrast = condition_contrast(objects, fovs, feature="area", comparisons=pairs, **FAST)
    named = {name for pair in pairs for name in pair}
    alone = [c for c in fovs["condition"].drop_duplicates() if c not in named]
    assert sorted(contrast.settings["undeclared"]) == sorted(alone) and alone
    said = _flat(readings_parts(contrast))
    assert "Described, not compared (under none of the controls declared):" in said
    assert all(name in said for name in alone)
    every = condition_contrast(objects, fovs, feature="area", comparisons=OWN, **FAST)
    assert every.settings["undeclared"] == []
    assert "Described, not compared" not in _flat(readings_parts(every))


@pytest.mark.parametrize("features", [("area",), ("area", "order")])
def test_the_page_names_them_too_and_never_a_control_that_lists_none(ecm, tmp_path, features):
    """The page left the sentence out, and a control with an empty list was named as if it
    were under none of the controls."""
    objects, fovs = ecm
    kept = fovs["condition"].isin(["VEC", "THBS5", "THBS5_SiNC", "VEC_SiNC"])
    fovs = fovs[kept]
    objects = objects[objects["condition"].isin(fovs["condition"])]
    setup = Setup(
        readout="area",
        features=features,
        control={"condition": {"VEC": ["THBS5"], "VEC_SiNC": []}},
        observation_unit="cell",
    )
    found = report(objects, fovs, setup)
    assert found.results["contrast"].settings["undeclared"] == ["THBS5_SiNC"]
    said = "Not compared: it is under none of the controls that you named."
    page = html_report(found, objects, fovs, tmp_path).read_text(encoding="utf-8")
    section = page[page.index('id="conditions"') :]
    assert f"THBS5_SiNC{said}" in " ".join(re.sub(r"<[^>]+>", "", section).split())
    assert f"THBS5_SiNC: {said}" in " ".join(found.summary(detail="short").split())
