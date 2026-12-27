"""Tables without fields of view (workflows.measurements): the declared design decides the
test, and no figure names a field or an image."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text
from scipy import stats

from morphocoverage._plain_words import MEASUREMENT_COLUMN, plain
from morphocoverage.embedding import embed
from morphocoverage.plots_pairwise import PAIR_NOTE, PAIR_NOTE_SEVERAL, PAIRED_NOTE
from morphocoverage.sampling_unit.discovery import feature_discovery
from morphocoverage.sampling_unit.populations import find_populations
from morphocoverage.workflows import Setup, report
from morphocoverage.workflows.measurements import (
    TEST_COLUMNS,
    compare_measurements,
    measurement_figures,
    measurement_tables,
    normalize_measurements,
)

MICROSCOPY = re.compile(r"\b\w*(?:field|imag|well|cell|fov)\w*", re.IGNORECASE)


def _mice(repeats=4, rows=8, shift=2.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    made = []
    for treatment, effect in (("vehicle", 0.0), ("drug", shift)):
        for day in range(1, repeats + 1):
            for _ in range(rows * (3 if day == 1 else 1)):
                weight = 20 + effect + 0.5 * day + rng.normal()
                made.append((treatment, day, weight, rng.normal(), rng.normal(5)))
    return pd.DataFrame(made, columns=["Treatment", "Day", "weight", "score", "t"])


def _declared(table: pd.DataFrame, design: str, features=("weight",), **changes):
    repeat = None if design == "independent" else "Day"
    given = {"condition": "Treatment", "design": design, "repeat": repeat, "unit": "mouse"}
    return measurement_tables(table, features=features, **{**given, **changes})


def _words(figure) -> str:
    return " ".join(" ".join(t.get_text() for t in figure.findobj(Text)).split())


def _sides(table: pd.DataFrame, by_day: bool) -> list[np.ndarray]:
    held = [table[table["Treatment"] == c] for c in ("drug", "vehicle")]
    return [np.log(s.groupby("Day")["weight"].mean() if by_day else s["weight"]) for s in held]


@pytest.mark.parametrize("design", ["paired", "unpaired", "independent"])
def test_the_design_decides_the_test(design):
    table = _mice()
    found = compare_measurements(_declared(table, design), "vehicle").tests
    assert list(found.columns) == TEST_COLUMNS and len(found) == 1
    row = found.iloc[0]
    sides = _sides(table, by_day=design != "independent")
    if design == "paired":
        expected = stats.ttest_rel(*sides)
    else:
        expected = stats.ttest_ind(*sides, equal_var=False)
    assert row["p"] == pytest.approx(expected.pvalue)
    assert row["effect"] == pytest.approx(np.exp(sides[0].mean() - sides[1].mean()))
    assert row["ci_low"] < row["effect"] < row["ci_high"]
    assert (row["n"], row["replicate"]) == (
        (48, "mouse") if design == "independent" else (4, "repeat")
    )


def _report(table: pd.DataFrame, design: str):
    """The report of the same table under its own column names."""
    named = table.rename(columns={"Treatment": "condition", "Day": "biological_repeat"})
    repeat = named["biological_repeat"].astype(str)
    if design == "unpaired":
        repeat = named["condition"] + ": " + repeat
    setup = Setup(
        readout="weight",
        features=("weight", "score"),
        control={"condition": "vehicle"},
        design=design,
        observation_unit="mouse",
        n_jobs=1,
    )
    return report(named.drop(columns="t").assign(repeat_group=repeat), None, setup)


def _as_the_report_reads(table: pd.DataFrame, design: str) -> tuple:
    """The report's discovery of the table, and its unpaired test."""
    found = _report(table, design)
    return found.discovery.tests, found.results.get("unpaired")


@pytest.mark.parametrize("design", ["paired", "unpaired"])
def test_tables_with_repeats_show_what_the_report_shows(design):
    """One route: the d, p, q, interval and evidence of the report, none computed here."""
    table = _mice(shift=0.8)
    found = compare_measurements(_declared(table, design, ["weight", "score"]), "vehicle")
    theirs, welch = _as_the_report_reads(table, design)
    for column in ("d", "p_cells", "q_cells", "evidence_level", "evidence_note"):
        assert found.discovery.tests[column].tolist() == theirs[column].tolist()
    for column in ("d", "evidence_level", "evidence_note"):
        assert found.tests[column].tolist() == theirs[column].tolist()
    paired = {"p": "p_paired", "q": "q_paired", "effect": "change", "n": "repeats"}
    unpaired = {"p": "p", "q": "q", "effect": "effect", "n": "n_condition"}
    across = theirs if design == "paired" else welch.tests
    for mine, column in (paired if design == "paired" else unpaired).items():
        assert found.tests[mine].tolist() == pytest.approx(across[column].tolist())
    for column in ("ci_low", "ci_high"):
        assert found.tests[column].tolist() == pytest.approx(across[column].tolist())


def test_q_is_adjusted_within_each_sub_experiment():
    """Two drugs, each with a control of its own days: two families, as in the report."""
    second = _mice(shift=0.3, seed=1)
    second["Day"] += 10
    second["Treatment"] = second["Treatment"].replace("drug", "other")
    table = pd.concat([_mice(shift=0.3), second], ignore_index=True)
    tests = compare_measurements(_declared(table, "paired"), "vehicle").tests
    assert len(tests) == 2 and tests["q"].tolist() == pytest.approx(tests["p"].tolist())


@pytest.mark.parametrize("unit", ["cell", "neuron", "mouse"])
def test_rows_declared_independent_are_trusted_whatever_they_are_called(unit):
    measured = _declared(_mice(), "independent", unit=unit)
    found = compare_measurements(measured, "vehicle")
    assert np.isfinite(found.tests.loc[0, "p"]) and found.discovery is None
    (figure,) = measurement_figures(measured, control="vehicle")["weight"]
    assert f"Each {unit} is an independent sample, as the user declared." in _words(figure)


def test_only_rows_declared_independent_are_called_so():
    for design in ("paired", "unpaired"):
        (figure,) = measurement_figures(_declared(_mice(), design), control="vehicle")["weight"]
        assert "independent sample" not in _words(figure)


def test_the_figure_and_the_table_use_the_declared_scale():
    for scale in ("ratio", "difference"):
        measured = _declared(_mice(shift=0.4), "paired", scales={"weight": scale})
        row = compare_measurements(measured, "vehicle").tests.iloc[0]
        (figure,) = measurement_figures(measured, control="vehicle")["weight"]
        assert figure.pairwise.loc[0, "p_paired"] == pytest.approx(row["p"])
        assert row["values"] == {"ratio": "fold change", "difference": "difference"}[scale]
    with pytest.raises(ValueError, match="scales names 'mass'"):
        _declared(_mice(), "paired", scales={"mass": "ratio"})


@pytest.mark.parametrize(
    ("values", "words"),
    [(lambda v: v.astype(str), "'weight' is not numeric"), (lambda v: v / 0, "infinite")],
)
def test_a_column_without_numbers_is_refused_in_the_words_of_the_table(values, words):
    table = _mice()
    table["weight"] = values(table["weight"])
    with pytest.raises(ValueError, match=words) as refused:
        _declared(table, "paired")
    assert not MICROSCOPY.search(str(refused.value))


def test_what_a_repeat_shares_without_fields_is_its_conditions():
    """Owner, 23 and 24 December 2026; the report of a table without fields says the same."""
    plain_words = "the mice of one repeat share that repeat's conditions"
    fields, measured = "culture, staining and imaging", "describes the mice measured"
    table = _mice()
    for design in ("paired", "unpaired"):
        found = compare_measurements(_declared(table, design), "vehicle").discovery
        said = " ".join(found.summary(detail="full").split())
        assert plain_words in said and measured in said and fields not in said
    named = table.rename(columns={"Treatment": "condition", "Day": "biological_repeat"})
    named = named.drop(columns="t").assign(repeat_group=named["biological_repeat"])
    setup = Setup(
        readout="weight",
        features=("weight", "score"),
        control={"condition": "vehicle"},
        observation_unit="mouse",
        n_jobs=1,
    )
    said = " ".join(report(named, None, setup).summary(detail="full").split())
    assert plain_words in said and measured in said and fields not in said
    fovs = named.assign(position_id=[f"site {i}" for i in range(len(named))])
    said = " ".join(
        report(fovs, fovs.drop(columns=["weight", "score"]), setup).summary(detail="full").split()
    )
    assert fields in said and plain_words not in said and measured not in said


def _one_day(units: int = 200) -> pd.DataFrame:
    """Two conditions of one day, 20 cells a field, two features."""
    rng = np.random.default_rng(1)
    made = [
        (condition, f"{condition} {i // 20}", rng.normal(mean, 2), rng.normal())
        for condition, mean in (("control", 10), ("treated", 11))
        for i in range(units)
    ]
    return pd.DataFrame(made, columns=["condition", "fov_id", "area", "score"])


def test_the_cells_of_one_day_are_compared_as_with_fields():
    table, features = _one_day(), ["area", "score"]
    measured = measurement_tables(table, features=features, condition="condition", unit="cell")
    found = compare_measurements(measured, "control")

    def with_fields(fields):
        # The same cells as a microscopy table: fields, and one biological repeat.
        cells = table.assign(biological_repeat="day 1", repeat_group="day 1", fov_id=fields)
        keys = ["condition", "biological_repeat", "repeat_group", "fov_id"]
        return feature_discovery(
            cells,
            cells[keys].drop_duplicates(),
            features=features,
            control={"condition": "control"},
            fov_col="fov_id",
            group_cols=["condition", "biological_repeat"],
            observation_unit="cell",
        ).tests

    # Fields named as the rows are: the same shuffles, so the same p and q.
    exact = with_fields(measured.fovs[MEASUREMENT_COLUMN].to_numpy())
    same = {"d": "d", "p": "p_cells", "q": "q_cells", "effect": "change", "n": "observations"}
    same |= {c: c for c in ("status", "evidence_level", "evidence_note")}
    for mine, theirs in same.items():
        assert found.tests[mine].tolist() == exact[theirs].tolist()
    # Fields of 20 cells order the cells otherwise: p to the error of 9,999 shuffles.
    fielded = with_fields(table["fov_id"])
    for mine, error in {"d": 1e-9, "effect": 1e-9, "p": 0.02, "q": 0.02}.items():
        assert found.tests[mine].tolist() == pytest.approx(fielded[same[mine]].tolist(), abs=error)
    assert found.tests["evidence_level"].tolist() == fielded["evidence_level"].tolist()

    area = found.tests.iloc[0]
    assert (area["evidence_level"], area["n"], area["status"]) == ("exploratory", 200, "ok")
    assert area["evidence_note"] == "t test not assessed: few_repeats" and area["q"] <= 0.05
    said = " ".join(found.discovery.summary(detail="full").split())
    assert "hether a difference is reproducible is tested on the biological repeats" in said


@pytest.mark.parametrize("unit", ["neuron", "fibroblast", "patch", "nuclei", "row"])
def test_the_comparison_does_not_depend_on_the_name_of_the_rows(unit):
    def tested(name):
        measured = measurement_tables(
            _one_day(40), features=["area"], condition="condition", unit=name
        )
        return compare_measurements(measured, "control").tests

    pd.testing.assert_frame_equal(tested(unit), tested("cell"))


def test_the_figure_of_one_day_speaks_of_no_repeat():
    measured = measurement_tables(
        _one_day(40), features=["area"], condition="condition", unit="cell"
    )
    (figure,) = measurement_figures(measured, control="control")["area"]
    words = _words(figure)
    assert plain(PAIR_NOTE, "cells") in words and "independent sample" not in words
    assert "side by side" not in words and plain(PAIRED_NOTE, "cells") not in words
    assert len(figure.axes) == 2


def test_the_paired_matrix_shows_the_adjusted_p_of_the_table():
    table = pd.concat([_mice(), _mice(shift=0.5, seed=1).replace("drug", "dose")])
    table = table.drop_duplicates(["Treatment", "Day", "weight"])
    measured = _declared(table, "paired", ["weight", "score"])
    found = compare_measurements(measured, "vehicle")
    drawn = measurement_figures(measured, control="vehicle", discovery=found.discovery)
    for feature, (figure,) in drawn.items():
        pairs = figure.pairwise.set_index(["first", "second"])["q_paired"]
        rows = found.tests[found.tests["feature"] == feature].set_index("condition")["q"]
        for condition in ("drug", "dose"):
            pair = next(p for p in pairs.index if set(p) == {condition, "vehicle"})
            assert pairs[pair] == pytest.approx(rows[condition])
        treated = next(p for p in pairs.index if "vehicle" not in p)
        assert np.isnan(pairs[treated])
    (alone,) = measurement_figures(measured, control="vehicle")["weight"]
    assert alone.pairwise["q_paired"].isna().all()
    with pytest.raises(TypeError, match=r"compare_measurements\(...\).discovery"):
        measurement_figures(measured, control="vehicle", discovery=found)


@pytest.mark.filterwarnings("error::FutureWarning", "error::DeprecationWarning")
@pytest.mark.parametrize("design", ["paired", "unpaired", None])
def test_the_table_is_filled_without_a_warning_of_pandas(design):
    given = {"repeat": None} if design is None else {}
    tests = compare_measurements(_declared(_mice(), design, **given), "vehicle").tests
    assert tests["test"].map(type).eq(str).all() and tests["replicate"].map(type).eq(str).all()


def test_a_batch_effect_is_not_an_effect_across_repeats():
    # Rows of one repeat share its deviation: many rows, no reproducible difference.
    rng = np.random.default_rng(3)
    passed = []
    for seed in range(200):
        table = _mice(rows=10, shift=0.0, seed=seed)
        batch = table.groupby(["Treatment", "Day"])["weight"].transform(lambda x: rng.normal(0, 2))
        table["weight"] += batch
        passed += [compare_measurements(_declared(table, "paired"), "vehicle").tests.loc[0, "p"]]
    assert np.mean(np.array(passed) <= 0.05) < 0.11


def test_the_q_adjusts_over_every_feature_and_condition():
    measured = _declared(_mice(), "paired", ["weight", "score", "t"])
    found = compare_measurements(measured, "vehicle").tests
    assert found["q"].to_numpy() == pytest.approx(stats.false_discovery_control(found["p"]))
    assert list(found["values"]) == ["fold change", "difference", "fold change"]


@pytest.mark.parametrize("design", ["paired", "unpaired"])
def test_too_few_repeats_describe_and_do_not_test(design):
    row = compare_measurements(_declared(_mice(repeats=2), design), "vehicle").tests.iloc[0]
    assert np.isnan(row["p"]) and re.match("not (tested|assessed)", row["status"])
    assert row["n"] == 2
    assert np.isfinite(row["d"]) and not MICROSCOPY.search(row["status"])


CELL_LEVEL = {"d": "d", "p": "p_cells", "q": "q_cells", "n": "observations"}


def _same(mine: pd.DataFrame, theirs: pd.DataFrame, names: dict[str, str]) -> None:
    keys = ["feature", "condition"]
    mine, theirs = mine.set_index(keys), theirs.set_index(keys)
    assert set(mine.index) == set(theirs.index) and len(mine)
    for column, theirs_named in names.items():
        expected = theirs.loc[mine.index, theirs_named].tolist()
        assert mine[column].tolist() == pytest.approx(expected, nan_ok=True), column


def _on_other_days(name: str, shift: float = 0.8) -> pd.DataFrame:
    """A drug whose four repeats are all on days without the control."""
    table = _mice(shift=shift, seed=5)
    drug = table[table["Treatment"] == "drug"]
    return drug.assign(Treatment=name, Day=drug["Day"] + 10)


def test_repeats_that_pair_nothing_get_the_exploratory_comparison_of_the_report():
    """Owner, 12 December 2026: no repeat holds a condition and the control."""
    table = _mice(shift=0.8)
    table.loc[table["Treatment"] == "drug", "Day"] += 10
    measured = _declared(table, "paired", ["weight", "score"])
    tests = compare_measurements(measured, "vehicle").tests
    theirs, _ = _as_the_report_reads(table, "paired")
    _same(tests, theirs, CELL_LEVEL | {"effect": "change"})
    assert tests["evidence_level"].tolist() == theirs["evidence_level"].tolist()
    assert tests["evidence_note"].tolist() == theirs["evidence_note"].tolist()
    assert tests.loc[0, "evidence_level"] == "exploratory" and np.isfinite(tests.loc[0, "d"])
    assert tests.loc[0, "replicate"] == "no repeat shared with the control"
    # No pair is drawn from different repeats, as under the report's figures.
    (figure,) = measurement_figures(measured, control="vehicle")["weight"]
    assert figure.pairwise.empty and len(figure.axes) == 1


def test_a_condition_sharing_no_repeat_with_the_control_gets_the_report_s_comparison():
    """Owner, 23 December 2026: beside a condition that is paired, which keeps its numbers."""
    table = pd.concat([_mice(shift=0.8), _on_other_days("other")], ignore_index=True)
    found = compare_measurements(_declared(table, "paired", ["weight", "score"]), "vehicle")
    results = _report(table, "paired").results
    alone = found.tests["condition"] == "other"
    unshared = results["unshared"].tests
    _same(found.tests[alone], unshared, CELL_LEVEL)
    assert (
        found.tests[alone]["evidence_level"].tolist()
        == unshared.set_index("feature").loc[["weight", "score"], "evidence_level"].tolist()
    )
    assert found.tests.loc[alone, "evidence_level"].iloc[0] == "exploratory"
    paired = {"p": "p_paired", "q": "q_paired", "d": "d", "n": "repeats"}
    _same(found.tests[~alone], results["discovery"].tests, paired)
    assert set(found.tests.loc[~alone, "test"]) == {"paired t-test"}
    assert set(found.tests.loc[alone, "test"]) == {"randomization test on Cohen's d"}


@pytest.mark.parametrize("design", ["paired", None, "unpaired", "independent"])
def test_a_feature_without_a_value_in_a_condition_keeps_a_row_that_says_so(design):
    table = pd.concat([_mice(), _on_other_days("other").assign(Day=1)], ignore_index=True)
    table.loc[table["Treatment"] == "drug", "score"] = np.nan
    repeat = "Day" if design in ("paired", "unpaired") else None
    measured = _declared(table, design, ["weight", "score"], repeat=repeat)
    tests = compare_measurements(measured, "vehicle").tests
    named = list(zip(tests["feature"], tests["condition"], strict=True))
    assert named == [(f, c) for f in ("weight", "score") for c in ("drug", "other")]
    row = tests.iloc[2]
    assert np.isnan(row["p"]) and re.match("not (tested|assessed)", row["status"])
    if design in ("paired", None):
        assert row["status"] == "not tested: no value in drug"


@pytest.mark.parametrize("features", [["weight", "score"], ["score", "weight"], ["score"]])
@pytest.mark.parametrize("repeats", ["shared", "some shared", "none shared"])
@pytest.mark.parametrize("design", ["paired", None, "unpaired", "independent"])
def test_a_feature_with_one_value_everywhere_keeps_a_row_without_a_p(design, repeats, features):
    table = _mice(shift=0.8)
    if repeats == "none shared":
        table.loc[table["Treatment"] == "drug", "Day"] += 10
    if repeats == "some shared":
        table = pd.concat([table, _on_other_days("other")], ignore_index=True)
    repeat = "Day" if design in ("paired", "unpaired") else None

    def compared() -> pd.DataFrame:
        measured = _declared(table, design, features, repeat=repeat)
        return compare_measurements(measured, "vehicle").tests

    # Without such a feature, the numbers of replicates are whole numbers.
    assert {str(compared()[n].dtype) for n in ("n", "control_n")} == {"int64"}
    table["score"] = 3.0
    tests = compared()
    assert len(tests) == len(features) * (table["Treatment"].nunique() - 1)
    flat = tests["feature"] == "score"
    assert tests.loc[flat, ["d", "p", "q"]].isna().all(axis=None)
    assert tests.loc[flat, "status"].str.contains("one value|not tested|not assessed").all()
    assert np.isfinite(tests.loc[~flat, ["n", "control_n", "d", "p"]].to_numpy(dtype=float)).all()
    assert tests[["control", "test", "replicate", "status"]].notna().all(axis=None)


def test_conditions_named_by_numbers_keep_their_results():
    table = _mice()
    table["Treatment"] = table["Treatment"].map({"vehicle": 0, "drug": 1})
    for design in ("paired", "unpaired", "independent"):
        assert np.isfinite(compare_measurements(_declared(table, design), 0).tests.loc[0, "p"])


@pytest.mark.parametrize("design", ["paired", "unpaired", "independent"])
@pytest.mark.parametrize("normalised", [False, True])
def test_no_figure_names_a_field_or_an_image(design, normalised):
    measured = _declared(_mice(), design)
    if normalised:
        measured = normalize_measurements(measured, "vehicle")
    (figure,) = measurement_figures(measured, control="vehicle")["weight"]
    words = " ".join(text.get_text() for text in figure.findobj(Text))
    assert "mice" in words and not MICROSCOPY.findall(words)
    assert ("across repeats" in figure.caption) == (design != "independent")
    assert hasattr(figure, "pairwise") == (design == "paired")
    assert len(figure.axes) == {"paired": 3, "unpaired": 1, "independent": 1}[design]


def test_the_notes_have_no_microscopy_words_left():
    for note in (PAIR_NOTE, PAIR_NOTE_SEVERAL, PAIRED_NOTE):
        assert MICROSCOPY.findall(plain(note, "mice")) == []
        assert plain(note, None) == note


def test_normalised_values_are_relative_to_the_control_of_their_repeat():
    table = _mice()
    control = table["Treatment"] == "vehicle"
    paired = normalize_measurements(_declared(table, "paired"), "vehicle").objects["weight"]
    assert paired[control].groupby(table["Day"]).mean().to_numpy() == pytest.approx(np.ones(4))
    whole = normalize_measurements(_declared(table, "independent"), "vehicle").objects["weight"]
    expected = table["weight"] / table.loc[control, "weight"].mean()
    assert whole.to_numpy() == pytest.approx(expected.to_numpy())


def test_a_feature_named_as_a_microscopy_coordinate_is_kept_under_another_name():
    measured = _declared(_mice(), "paired", ["weight", "t"])
    assert measured.renamed == {"t": "t (value)"} and measured.features == ("weight", "t (value)")


def test_a_table_without_conditions_is_plotted_and_not_compared():
    measured = measurement_tables(
        _mice(), features=["weight"], condition=None, design="independent", unit="mouse"
    )
    (figure,) = measurement_figures(measured)["weight"]
    assert figure.axes[0].get_xticklabels()[0].get_text() == "96 mice"
    with pytest.raises(ValueError, match="not a condition"):
        compare_measurements(measured, "vehicle")


def test_the_tables_feed_the_maps_and_the_populations():
    measured = _declared(_mice(), "paired", ["weight", "score", "t"])
    given = {"features": measured.features, **measured.common}
    assert len(embed(measured.objects, measured.fovs, umap=False, **given).points) == 96
    found = find_populations(measured.objects, measured.fovs, **given)
    assert list(found.labels.index) == list(measured.objects.index)
    assert measured.fovs[MEASUREMENT_COLUMN].is_unique


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"design": "nested"}, "design must be one of"),
        ({"design": "paired", "repeat": None}, "needs the column"),
        ({"design": "independent"}, "takes no repeat"),
        ({"design": None}, "say the design"),
        ({"features": ["weight", "Day"]}, "both a feature"),
        ({"features": ["mass"]}, "no feature columns"),
        ({"condition": "Group"}, "no condition column"),
        ({"features": []}, "at least one"),
    ],
)
def test_a_declaration_the_table_does_not_carry_is_refused(changes, words):
    given = {"features": ["weight"], "condition": "Treatment", "design": "paired", "repeat": "Day"}
    with pytest.raises(ValueError, match=words):
        measurement_tables(_mice(), **{**given, **changes})


def test_a_repeated_column_is_refused():
    table = pd.concat([_mice(), _mice()[["weight"]]], axis=1)
    with pytest.raises(ValueError, match="several columns named 'weight'"):
        _declared(table, "paired")


def test_a_row_without_its_condition_is_refused():
    table = _mice()
    table.loc[0, "Treatment"] = None
    with pytest.raises(ValueError, match="1 row of the table hold"):
        _declared(table, "paired")
