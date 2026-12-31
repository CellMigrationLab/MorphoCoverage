"""“Are there distinct groups of cells?” groups read against the conditions (owner, 2026-10-06,
audit 10: A7, A8, C3, C4, A13): population enrichment is exploratory (⚠️, "more common
(exploratory)", never "reproducible across repeats" or ✅); a group mostly of one condition is its
shift, not a subpopulation; a group is described against the control it is compared with, on
values normalised to each own control when the experiments have their own controls; the most
different condition is ranked by effect when no q exists; a trend needs 6 repeats and below 3
nothing is tested; a rule on a feature with few values is said; the page suggests the rare target
only for a rare group that is not one condition."""

from __future__ import annotations

import sys
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit.populations import Populations
from morphocoverage.workflows import Setup, report
from morphocoverage.workflows._html_groups import _about
from morphocoverage.workflows._html_next import declare_group
from morphocoverage.workflows._missing_features import read_together, with_left_out
from morphocoverage.workflows._normalised import not_assessed_note
from morphocoverage.workflows._population_context import (
    EXPERIMENTS_DIFFER,
    NOT_NORMALISED,
    compared_values,
    few_valued,
)
from morphocoverage.workflows._populations import (
    PopulationsResult,
    _group_parts,
    enriched,
    populations_in_report,
    with_populations,
)
from morphocoverage.workflows.answers import groups
from morphocoverage.workflows.answers.words import Words

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"


def _flat(text: str) -> str:
    return " ".join(text.split())


def _run(name: str):
    sys.path.insert(0, str(SCENARIOS))
    try:
        import make_scenarios
    finally:
        sys.path.remove(str(SCENARIOS))
    loaded = make_scenarios.load(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(
            loaded.objects, loaded.fovs, Setup(**loaded.setup), feature_tables=loaded.feature_tables
        )
    return loaded, result


@pytest.fixture(scope="module")
def e16():
    """Two experiments, each with its own control, 2-fold apart in intensity; a1 more than
    doubles the area against cA."""
    return _run("e16_acquisition_block")


@pytest.fixture(scope="module")
def a07():
    """One control; condition a shifted 0.8 on the log scale, no subpopulation planted."""
    return _run("a07_tagged_one_norm_cells_tech_tol")


def _section(result) -> str:
    text = result.document.sections["populations"]
    return _flat(text)


def test_a_group_of_one_condition_is_its_shift_and_exploratory(a07):
    loaded, result = a07
    assert result.document.statuses["populations"].marker == "⚠️"
    text = _section(result)
    assert "mostly a, 100% of its cells: the difference between" in text
    assert "reproducible across repeats" not in text
    assert "more common in a (exploratory; 94% vs 0% in " in text
    # The page gives no code that declares a whole condition as the rare phenotype.
    assert declare_group(result, loaded.fovs, loaded.objects) == ""


def test_groups_are_found_on_normalised_values_and_described_against_their_control(e16):
    _, result = e16
    text = _section(result)
    assert EXPERIMENTS_DIFFER in text
    populations = result.results["populations"]
    assert populations.normalised and populations.against
    table = populations.populations.table.set_index("population")
    group = table.loc["G1"]
    # a1's cells against cA's: higher, as “Do the features differ between conditions?” reads them
    # (before: "low area" against every cell of two experiments pooled).
    assert all(d > 0 for _, d in group["defining"])
    assert "mostly a1" in text
    assert "Defined by: each group's cells against those of the control they are compared" in text


def _negative_control(objects: pd.DataFrame) -> pd.DataFrame:
    """e16 with cB's intensity negated in its first repeat: a control mean below zero."""
    changed = objects.copy()
    first = changed["biological_repeat"].iloc[0]
    rows = (changed["condition"] == "cB") & (changed["biological_repeat"] == first)
    changed.loc[rows, "intensity_mean"] = -changed.loc[rows, "intensity_mean"]
    return changed


def test_values_that_cannot_be_normalised_are_said_not_swallowed(e16):
    # Audit 12 (B10): a control mean that is not positive leaves the values as given, and
    # the report says so; before, any ValueError was caught and nothing was said.
    loaded, result = e16
    setup = Setup(**loaded.setup)
    objects = _negative_control(loaded.objects)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values, read, found = compared_values(objects, loaded.fovs, setup, objects)
    why = found["not_normalised"]
    assert values is objects and read is setup and not found["normalised"]
    assert why is not None and why.startswith("for the control cB, in repeat ")
    assert "negative for intensity_mean" in why
    found = replace(result.results["populations"], not_normalised=why)
    document = with_populations(result.document, found, setup)
    assert f"{NOT_NORMALISED}: {_flat(why)}." in _section(replace(result, document=document))


def test_another_problem_of_the_tables_is_not_swallowed(e16):
    # Only the documented case falls back: a table without a declared feature still raises.
    loaded, _ = e16
    raw = loaded.objects.drop(columns="length")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="length"):
            compared_values(loaded.objects, loaded.fovs, Setup(**loaded.setup), raw)


def _with_texture(loaded, empty) -> tuple[pd.DataFrame, Setup]:
    """e16 with a feature ``texture``, taken whole and never named, without a value for the
    cells ``empty``; the Setup says whether the 1% rule leaves it out."""
    rng = np.random.default_rng(3)
    objects = loaded.objects.assign(texture=rng.normal(10, 1, len(loaded.objects)))
    objects.loc[empty, "texture"] = np.nan
    fields = dict(loaded.setup)
    fields["features"] = (*fields["features"], "texture")
    return objects, with_left_out(objects, Setup(**fields, unnamed_features=("texture",)))


def _quiet(function, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args)


def _first_repeat_of_cB(loaded) -> pd.Series:
    objects = loaded.objects
    first = objects["biological_repeat"].iloc[0]
    return (objects["condition"] == "cB") & (objects["biological_repeat"] == first)


def test_a_left_out_feature_never_decides_how_the_groups_values_are_read(e16):
    # #783: texture, empty for one control in one repeat, is left out by the 1% rule; before,
    # it still sent the groups back to the raw values, whose groups, p and q are others.
    loaded, _ = e16
    objects, setup = _with_texture(loaded, _first_repeat_of_cB(loaded))
    assert list(setup.left_out_features) == ["texture"]
    found = _quiet(populations_in_report, objects, loaded.fovs, setup, objects)
    plain = Setup(**loaded.setup)
    without = _quiet(populations_in_report, loaded.objects, loaded.fovs, plain, loaded.objects)
    assert found.normalised and found.not_normalised is None and without.normalised
    assert len(without.enrichment)
    pd.testing.assert_frame_equal(found.enrichment, without.enrichment)
    pd.testing.assert_frame_equal(found.populations.table, without.populations.table)
    pd.testing.assert_series_equal(found.populations.labels, without.populations.labels)
    assert found.context == without.context


def test_a_left_out_feature_that_can_be_normalised_still_describes_the_groups(e16):
    # Beside texture, which cannot be: the result is that of the table without texture alone.
    loaded, _ = e16
    grain = np.random.default_rng(9).normal(10, 1, len(loaded.objects))
    grain += 6 * loaded.objects["condition"].eq("a1").to_numpy()
    grain[::20] = np.nan
    given = SimpleNamespace(objects=loaded.objects.assign(grain=grain), setup=dict(loaded.setup))
    given.setup["features"] = (*given.setup["features"], "grain")
    objects, setup = _with_texture(given, _first_repeat_of_cB(loaded))
    fields = {**given.setup, "unnamed_features": ("texture", "grain")}
    alone = with_left_out(given.objects, Setup(**fields | {"unnamed_features": ("grain",)}))
    fields["features"] = setup.features
    setup = with_left_out(objects, Setup(**fields))
    assert set(setup.left_out_features) == {"texture", "grain"}
    assert set(alone.left_out_features) == {"grain"}
    found = _quiet(populations_in_report, objects, loaded.fovs, setup, objects)
    without = _quiet(populations_in_report, given.objects, loaded.fovs, alone, given.objects)
    assert found.normalised and without.normalised
    pd.testing.assert_frame_equal(found.populations.table, without.populations.table)
    pd.testing.assert_frame_equal(found.enrichment, without.enrichment)
    described = " ".join(found.populations.table["defined_by"])
    assert "grain" in described and "texture" not in described


def test_a_kept_feature_without_a_control_mean_still_leaves_the_values_as_given(e16):
    # Only a left-out feature is not asked: beside one, a feature the groups read still is.
    loaded, _ = e16
    objects, setup = _with_texture(loaded, _first_repeat_of_cB(loaded))
    objects = _negative_control(objects)
    values, read, found = _quiet(compared_values, objects, loaded.fovs, setup, objects)
    assert values is objects and read is setup and not found["normalised"]
    assert "negative for intensity_mean" in found["not_normalised"]


def test_a_feature_with_one_value_everywhere_never_decides_how_the_values_are_read(e16):
    # 0 in every cell, nothing missing: its control mean is 0, and the grouping ignores it.
    loaded, _ = e16
    objects = loaded.objects.assign(texture=0.0)
    plain = Setup(**loaded.setup)
    setup = Setup(**{**loaded.setup, "features": (*loaded.setup["features"], "texture")})
    found = _quiet(populations_in_report, objects, loaded.fovs, setup, objects)
    without = _quiet(populations_in_report, loaded.objects, loaded.fovs, plain, loaded.objects)
    assert found.normalised and found.not_normalised is None
    pd.testing.assert_frame_equal(found.enrichment, without.enrichment)
    pd.testing.assert_series_equal(found.populations.labels, without.populations.labels)
    note = _quiet(not_assessed_note, setup, objects, loaded.fovs)
    assert note == "Not assessed by the maps and the populations: texture (0 in every cell)."
    # One cell off 0 and it varies: the groups read it, so it decides as any feature.
    objects.loc[objects.index[objects["condition"].eq("a1")][0], "texture"] = 1.0
    read = _quiet(compared_values, objects, loaded.fovs, setup, objects)[2]
    assert not read["normalised"] and "zero for texture" in read["not_normalised"]


def test_a_left_out_feature_that_can_be_normalised_is_normalised_as_before(e16):
    # Empty for some cells of every group, each control mean defined: nothing changes.
    loaded, _ = e16
    objects, setup = _with_texture(loaded, loaded.objects.index[::20])
    assert list(setup.left_out_features) == ["texture"]
    values, read, found = _quiet(compared_values, objects, loaded.fovs, setup, objects)
    assert found["normalised"] and "texture" in read.columns
    assert "texture" not in read_together(read).columns
    assert not np.allclose(values["texture"].dropna(), objects["texture"].dropna())


def _result(tests: list[dict]) -> PopulationsResult:
    table = pd.DataFrame(
        [
            {
                "population": "G1",
                "kind": "group",
                "observations": 40,
                "share": 0.04,
                "purity": 0.95,
                "defining": [("area", 1.2)],
                "defined_by": "high area (d +1.2)",
                "rule": "",
            }
        ]
    )
    populations = Populations(
        pd.Series(dtype=object), table, {"observation_unit": "cell", "purity": 0.91}
    )
    columns = ["feature", "condition", "repeats", "higher", "lower", "d", "p_paired"]
    enrichment = pd.DataFrame(
        tests, columns=[*columns, "share", "control_share", "middle", "found", "expected"]
    )
    return PopulationsResult(populations, enrichment, None, "ctrl")


def _test(condition: str, repeats: int, higher: int, d: float, p: float = np.nan) -> dict:
    return {
        "feature": "G1",
        "condition": condition,
        "repeats": repeats,
        "higher": higher,
        "lower": repeats - higher,
        "d": d,
        "p_paired": p,
        "share": 0.1,
        "control_share": 0.02,
        "middle": "r1 and r2",
        "found": 10,
        "expected": 2.0,
    }


def test_the_most_different_condition_is_ranked_by_effect_without_a_p():
    # Two repeats: no p; the condition of the largest effect leads, not the first row.
    result = _result([_test("LATS1", 2, 2, 0.1), _test("YAP", 2, 2, 4.0)])
    assert enriched(result, "G1").startswith("YAP: higher in 2 of 2")
    assert enriched(result, "G1").endswith("not tested")
    shares = "10% vs 2.0%, the mean of r1 and r2"
    assert _group_parts(result, "G1", "cells")[-1] == (
        f"YAP higher in both repeats ({shares}), not tested"
    )


def test_a_trend_needs_six_repeats():
    three = _result([_test("drug", 3, 3, 1.0, p=0.2) | {"middle": "r2"}])
    assert _group_parts(three, "G1", "cells") == [  # as in the table, and no trend
        f"most different share in {enriched(three, 'G1')}"
    ]
    six = _result([_test("drug", 6, 6, 1.0, p=0.2)])
    assert _group_parts(six, "G1", "cells") == [
        "drug higher in every repeat, not significant (10% vs 2.0%, the mean of r1 and r2, p 0.20)"
    ]


def test_a_rule_on_a_feature_with_few_values_is_said():
    marked = pd.DataFrame({"count": [0.0] * 95 + [1.0] * 5, "area": np.linspace(1, 2, 100)})
    row = {"rule_terms": (("count", ">", 0.5), ("area", "<=", 1.5))}
    assert few_valued(row, marked) == ["count"]


def _tested(repeats, conditions=("drug",)):
    """The tests of a group for each of ``repeats``; no p below 3 repeats."""
    rows = [
        {"feature": f"G{i}", "condition": c, "repeats": n, "p_paired": 0.2 if n >= 3 else np.nan}
        for i, n in enumerate(repeats, start=1)
        for c in conditions
    ]
    return pd.DataFrame(rows)


def test_the_page_says_how_many_groups_were_compared():
    """With many groups, some p of 0.05 or less come by chance: the page gives the number."""

    def about(tests):
        found = SimpleNamespace(
            populations=SimpleNamespace(settings={}, table=pd.DataFrame({"repeats": [3]})),
            context={},
            enrichment=tests,
        )
        return _about(found, Words(), False)

    said = about(_tested([3] * 19 + [2], ("drug", "dose")))
    assert "Compared with the control here: 19 groups, 38 comparisons in all." in said
    assert "about 1 comparison in 20 still has p ≤ 0.05, by chance" in said
    assert "19 groups, 19 comparisons" in about(_tested([3] * 19))
    # Without a p, nothing was compared.
    assert "Compared with" not in about(_tested([2, 2])) and "Compared with" not in about(None)


def test_the_table_of_groups_says_only_what_is_true_of_it():
    def about(repeats, spaces, one_image, fields, tests=None, few=False):
        found = SimpleNamespace(
            populations=SimpleNamespace(
                settings={"spaces": spaces}, table=pd.DataFrame({"repeats": repeats})
            ),
            context={"G1": {"one_image": one_image}},
            enrichment=None if tests is None else _tested(tests),
        )
        return _about(found, Words(fields=fields), few)

    assert about([1], [], False, False) == groups.TEXT.table
    assert about([1], [], False, False, [1]) == groups.TEXT.table
    everything = about([1, 3], ["Named features", "Combined"], True, True, [3], True)
    for sentence in (
        groups.TEXT.several,
        groups.TEXT.one_repeat,
        groups.TEXT.one_image,
        groups.TEXT.images,
    ):
        assert sentence in everything
    assert groups.TEXT.middle in everything and groups.TEXT.too_few in everything
