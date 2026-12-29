"""One observation per field (one cell per image): the field questions run on the rows as
fields; only the ideas within a field are not applicable (owner, 2026-10-06, plan v2)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import morphocoverage.workflows._one_per_field as one_module
from morphocoverage._style import CAUTION
from morphocoverage.sampling_unit.variability import ONE_PER_FIELD
from morphocoverage.strategies.support_novelty import per_field
from morphocoverage.workflows import Setup, default_novelty, report
from morphocoverage.workflows._one_per_field import (
    one_per_field,
    one_per_field_reasons,
)
from morphocoverage.workflows._said import words_of
from morphocoverage.workflows._setup_parts import NoveltyDimensionWarning

LAB = Path(__file__).resolve().parents[1] / "data" / "lab"
sys.path.insert(0, str(LAB))
import catalog


@pytest.fixture(scope="module")
def cdm():
    data = catalog.load("cct8_cdm_morphology")
    features = tuple(data.feature_cols[:3])
    setup = Setup(
        readout="Area",
        features=features,
        control=data.control,
        novelty=default_novelty(features),
        observation_unit="cell",
    )
    return data, setup, report(*data.tables, setup)


def test_one_cell_per_field_is_recognized(cdm):
    data, setup, _ = cdm
    assert one_per_field(*data.tables, setup)
    tracks = catalog.load("cct7_cct8_glioma_cdm_tracks")
    track_setup = Setup(readout="Mean Speed", observation_unit="track")
    assert not one_per_field(*tracks.tables, track_setup)


def test_the_field_questions_run_on_the_rows_as_fields(cdm):
    _, _, result = cdm
    # The spread over fields and the unusual images run; the clustering within fields and
    # the count rule with whole fields (the same draws as random cells) do not.
    assert set(result.results["variability"].groups["status"]) == {ONE_PER_FIELD}
    assert result.results["unusual"].settings["words"] == "images"
    for name in ("object_rules", "clustering"):
        assert name not in result.results
    short = result.summary()
    glance = short.split("What is in the dataset")[0]
    assert "✅ Why count fields, and not only cells? — each field holds one of the cells" in glance
    foundation = short.split("Why count fields, and not only cells?")[2].split(
        "Would I see a known effect?"
    )[0]
    assert "a mean from whole fields is a mean of as many random cells (design effect 1)" in (
        " ".join(foundation.split())
    )
    assert CAUTION not in foundation
    profile = short.split("What limits my sampling?")[2].split("Any issues with your")[0]
    profile = " ".join(profile.split())
    assert "Unusual images (exploratory, farther from the siCTRL reference" in profile
    assert "cluster in a few fields is not applicable: each field holds one cell" in profile


def test_new_is_judged_across_fields(cdm):
    _, setup, result = cdm
    # A new state needs 3 similar cells in one field: on fields of one cell, a cell no other
    # field holds within the radius, a state seen once (owner, 2026-10-06).
    field = per_field(setup.novelty)
    assert (field.min_novel_observations, field.min_other_fovs) == (1, 1)
    assert "enough" not in one_per_field_reasons(setup)
    assert "controls" not in one_per_field_reasons(setup)
    enough = " ".join(result.summary().split("Did I image enough?")[2].split())
    assert "nothing new (≤5%)" in enough
    assert "'New': a cell that no other field shows" in enough
    declaration = " ".join(result.summary().split("What this acquisition was asked")[1].split())
    # Unusual images and novelty labelled once, together (plan v2: one label a section).
    assert "new phenotypes (new: a cell that no other field shows), both exploratory" in (
        declaration
    )
    assert "exploratory) and new phenotypes" not in declaration
    assert "unusual images (against the control" in declaration


def test_the_contrast_shows_one_d_when_fields_and_cells_coincide(cdm):
    _, _, result = cdm
    full = result.summary(detail="full")
    within = full.split("Within each repeat (exploratory):")[1].split("\n  Planning")[0]
    assert "d on cells" in within and "d on fields" not in within


def test_only_the_setups_own_repeated_warning_is_silenced(monkeypatch):
    """Remaking the Setup for fields of one observation ignored every warning, whatever its
    kind (#658): only the one the user already saw is left out."""
    features = ("area", "perimeter")
    setup = Setup(
        readout="area",
        features=features,
        novelty=default_novelty(features),
        observation_unit="cell",
    )
    made = one_module.replace

    def make_and_warn(*args, **kwargs):
        warnings.warn("judged on many features", NoveltyDimensionWarning, stacklevel=2)
        warnings.warn("this will be removed", FutureWarning, stacklevel=2)
        return made(*args, **kwargs)

    monkeypatch.setattr(one_module, "replace", make_and_warn)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        one_module.field_setup(setup)
    assert [str(w.message) for w in caught] == ["this will be removed"]


def test_a_row_that_is_the_field_is_called_a_field_and_counted_once():
    draw = np.random.default_rng(1)
    named = [
        (c, r, f"{c}{r}{i}") for c in ("ctrl", "drug") for r in ("1", "2", "3") for i in "abcd"
    ]
    fovs = pd.DataFrame(named, columns=["condition", "biological_repeat", "position_id"])
    rows = fovs.assign(speed=draw.normal(10, 1, 24), flow=draw.normal(5, 1, 24))
    control = {"condition": "ctrl"}
    setup = Setup(
        readout="speed", features=("speed", "flow"), control=control, observation_unit="fov"
    )
    result = report(rows, fovs, setup)
    assert words_of(result.results, setup, {}).many == "fields"
    for text in (result.summary(), result.summary(detail="full")):
        said = " ".join(text.split())
        assert "24 fields" in said and "24 fields in 24" not in said
        assert "holds one" not in said and "fields and fields" not in said
        assert " fovs per" not in said and "with fovs" not in said
