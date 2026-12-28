"""Warnings the owner decided on 26 December 2026: the positive control judged on the features
first, specks named first, a group in one image no result, repeats judged against their fields."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from morphocoverage._style import Status
from morphocoverage.sampling_unit._discovery_tests import field_error, near_identical
from morphocoverage.workflows import PositiveControl, Setup, default_novelty
from morphocoverage.workflows._entry_measured import specks_note
from morphocoverage.workflows._html_next import _chosen_population, not_rare
from morphocoverage.workflows._population_context import group_words
from morphocoverage.workflows._populations import PopulationsResult, _found_words, _group_parts
from morphocoverage.workflows._positive_measures import measures_answer

KEY = ["position_id", "label_id"]
SETUP = Setup(
    readout="area",
    features=("area", "length"),
    novelty=default_novelty(("area", "length")),
    control={"condition": "ctrl"},
    positive=PositiveControl({"condition": "drug"}, fovs_seen=5),
)


def _discovery(confirmed):
    n = len(confirmed)
    return SimpleNamespace(
        tests=pd.DataFrame(
            {
                "feature": [f"f{i}" for i in range(n)] * 2,
                "condition": ["drug"] * n + ["other"] * n,
                "p_paired": 0.01,
                "confirmed": [*confirmed, *([True] * n)],
                "d": np.arange(1.0, 2 * n + 1),
            }
        )
    )


def _contrast(resolved):
    table = pd.DataFrame({"condition": ["drug", "other"], "d_low": 0.1, "assessable": True}).assign(
        resolved=[resolved, True]
    )
    return SimpleNamespace(table=table, settings={"feature": "area"})


def test_the_features_answer_for_the_positive_control_first():
    status, said = measures_answer({"discovery": _discovery([True, False, True])}, SETUP)
    assert status is Status.OK
    assert (
        "yes, the features see drug: 2 of 3 features reproducible across repeats (f2 and f0)"
        in (said)
    )
    # Not across repeats, but plain in one: said as such, never green.
    only = {"discovery": _discovery([False]), "contrast": _contrast(True)}
    status, said = measures_answer(only, SETUP)
    assert status is Status.CAUTION and "within single repeats: 1 of 1 feature (area)" in said
    status, said = measures_answer({"contrast": _contrast(False)}, SETUP)
    assert (status, said) == (Status.CAUTION, "no feature shows drug here")
    assert measures_answer({}, SETUP) is None


def _cells(specks, without=None, cells=90):
    """``cells`` cells with a nucleus and ``specks`` far smaller ones, ``without`` a nucleus."""
    without = specks if without is None else without
    n = cells + specks
    table = pd.DataFrame({"position_id": "p", "label_id": np.arange(n)})
    table["Cells__area"] = [100.0] * cells + [1.0] * specks
    nucleus = np.r_[np.ones(n - without), np.full(without, np.nan)]
    return {"shape": table, "inside": table[KEY].assign(DNA__nucleus__mean_intensity=nucleus)}


def test_specks_without_a_nucleus_are_named_first():
    note = specks_note(_cells(10), "Cells", KEY, "cell")
    assert note is not None and "10 of 100 cells are far smaller than the others" in note
    assert "have no nucleus" in note and "Clean the masks" in note


@pytest.mark.parametrize(
    "tables",
    [
        _cells(0),
        _cells(10, without=4),  # most of the small ones have a nucleus: small cells
        _cells(1, cells=400),  # one piece in 401 cells changes nothing
        {"shape": _cells(10)["shape"]},  # the table does not know which cell has a nucleus
        {"inside": _cells(10)["inside"]},  # nor how large it is
    ],
)
def test_no_warning_without_specks_or_when_the_table_cannot_tell(tables):
    assert specks_note(tables, "Cells", KEY, "cell") is None


def _groups(fields):
    names = [f"G{i}" for i in range(1, len(fields) + 1)]
    table = pd.DataFrame(
        {"population": names, "kind": "group", "fields": fields, "share": 0.01, "observations": 9}
    ).assign(purity=0.95)
    populations = SimpleNamespace(
        table=table,
        settings={"observation_unit": "cell", "purity": 0.91},
        names=names,
        of_kind=lambda kind: names if kind == "group" else [],
    )
    context = {
        n: {"one_image": f == 1, "mostly": ("a", 1.0), "few": []}
        for n, f in zip(names, fields, strict=True)
    }
    return PopulationsResult(populations, None, None, None, context)


def test_a_group_in_one_image_is_not_a_result():
    result = _groups([1, 6, 1])
    assert _group_parts(result, "G1", "cells") == ["all in one image: not a result"]
    assert "its shift, not a subpopulation" in group_words(result.context["G2"], "cells")
    said = (
        "3 groups of cells (exploratory): 1 stands clearly apart, "
        "2 each all in one image (not a result)"
    )
    assert _found_words(result) == said
    assert _chosen_population(result).name == "G2"  # never "first validate" one image
    assert "all in one image" in not_rare(result, "G1", 0.01, "cells")
    alone = _groups([1])
    assert _found_words(alone) == "1 group of cells (exploratory): all in one image (not a result)"
    assert _chosen_population(alone) is None


def test_the_error_of_a_mean_comes_from_its_fields():
    rng = np.random.default_rng(3)
    means = []
    for _ in range(400):
        well = [rng.normal(rng.normal(0, 1), 0.1, 5) for _ in range(8)]
        means.append((np.mean(np.concatenate(well)), field_error([well])))
    seen, said = np.std([m for m, _ in means]), np.sqrt(np.mean([e**2 for _, e in means]))
    assert said == pytest.approx(seen, rel=0.1)
    assert np.isnan(field_error([[np.ones(3)]]))


def test_a_measure_that_hardly_varies_is_no_false_alarm():
    """The limit follows each test's own fields, not the other features."""
    tests = pd.DataFrame(
        {
            "repeats": [3, 3, 3, 4],
            "repeat_sd": [0.002, 0.002, 0.3, 0.0001],
            "fields_sd": [0.003, 0.05, 0.2, 0.1],
        }
    )
    assert near_identical(tests).tolist() == [False, True, False, False]
    assert not near_identical(tests.assign(fields_sd=np.nan)).any()


def test_equal_repeats_are_flagged_by_chance_one_time_in_a_hundred():
    rng = np.random.default_rng(1)
    sd = np.std(rng.normal(0, 1, (20000, 3)), axis=1, ddof=1)
    tests = pd.DataFrame({"repeats": 3, "repeat_sd": sd, "fields_sd": 1.0})
    assert near_identical(tests).mean() == pytest.approx(0.01, abs=0.003)
