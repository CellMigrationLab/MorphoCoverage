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
from morphocoverage.sampling_unit.populations import find_populations
from morphocoverage.workflows.measurements import (
    ROW_TEST_COLUMNS,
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


def _declared(table: pd.DataFrame, design: str, features=("weight",)):
    repeat = None if design == "replicates" else "Day"
    return measurement_tables(
        table, features=features, condition="Treatment", design=design, repeat=repeat, unit="mouse"
    )


def _sides(table: pd.DataFrame, by_day: bool) -> list[np.ndarray]:
    held = [table[table["Treatment"] == c] for c in ("drug", "vehicle")]
    return [np.log(s.groupby("Day")["weight"].mean() if by_day else s["weight"]) for s in held]


@pytest.mark.parametrize("design", ["paired", "unpaired", "replicates"])
def test_the_design_decides_the_test(design):
    table = _mice()
    found = compare_measurements(_declared(table, design), "vehicle").tests
    assert list(found.columns) == TEST_COLUMNS and len(found) == 1
    row = found.iloc[0]
    sides = _sides(table, by_day=design != "replicates")
    if design == "paired":
        expected = stats.ttest_rel(*sides)
    else:
        expected = stats.ttest_ind(*sides, equal_var=False)
    assert row["p"] == pytest.approx(expected.pvalue)
    assert row["effect"] == pytest.approx(np.exp(sides[0].mean() - sides[1].mean()))
    assert row["ci_low"] < row["effect"] < row["ci_high"]
    assert (row["n"], row["replicate"]) == (
        (48, "mouse") if design == "replicates" else (4, "repeat")
    )


def test_the_test_on_the_rows_is_balanced_and_for_paired_designs_only():
    rows = compare_measurements(_declared(_mice(), "paired"), "vehicle").row_tests
    assert list(rows.columns) == ROW_TEST_COLUMNS
    assert rows.loc[0, "balanced"] and rows.loc[0, "rows"] == 48 and rows.loc[0, "q"] <= 0.05
    for design in ("unpaired", "replicates"):
        assert compare_measurements(_declared(_mice(), design), "vehicle").row_tests.empty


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


def _cells(days: int, seed: int) -> pd.DataFrame:
    """200 cells a day and condition, no treatment effect, the days apart by 1 SD."""
    rng = np.random.default_rng(seed)
    made = [
        (condition, value)
        for condition in ("vehicle", "drug")
        for _ in range(days)
        for value in rng.normal(10 + rng.normal(), 1, 200)
    ]
    return pd.DataFrame(made, columns=["Treatment", "area"])


@pytest.mark.parametrize("unit", ["cells", "nucleus", "object"])
def test_cells_are_never_reported_as_replicates(unit):
    # Tested as replicates, most of these tables without an effect gave p <= 0.05.
    exploratory = []
    for seed in range(20):
        measured = measurement_tables(
            _cells(1 if seed == 0 else 3, seed),
            features=["area"],
            condition="Treatment",
            design="replicates",
            unit=unit,
        )
        found = compare_measurements(measured, "vehicle")
        row = found.tests.iloc[0]
        assert row["status"] == "not tested: no biological repeats declared"
        assert row[["p", "q", "ci_low", "ci_high"]].isna().all()
        assert (row["n"], row["control_n"], row["test"]) == (0, 0, "none")
        assert np.isfinite(row["effect"]) and np.isfinite(row["d"])
        assert found.row_tests.loc[0, "d"] == pytest.approx(row["d"])
        exploratory.append(found.row_tests.loc[0, "p"])
    assert np.mean(np.array(exploratory) <= 0.05) > 0.5  # why it cannot be reported
    (figure,) = measurement_figures(measured, control="vehicle")["area"]
    words = " ".join(" ".join(t.get_text() for t in figure.findobj(Text)).split())
    assert "no biological repeats declared" in words and "Exploratory" in words
    assert "answer the question" not in words and "the row tests table" in words
    assert "independent replicate" not in words and "the tests use means" not in words


def test_the_q_adjusts_over_every_feature_and_condition():
    measured = _declared(_mice(), "paired", ["weight", "score", "t"])
    found = compare_measurements(measured, "vehicle").tests
    assert found["q"].to_numpy() == pytest.approx(stats.false_discovery_control(found["p"]))
    assert list(found["values"]) == ["fold change", "difference", "fold change"]


@pytest.mark.parametrize("design", ["paired", "unpaired"])
def test_too_few_repeats_describe_and_do_not_test(design):
    row = compare_measurements(_declared(_mice(repeats=2), design), "vehicle").tests.iloc[0]
    assert np.isnan(row["p"]) and row["status"].startswith("not tested") and row["n"] == 2
    assert np.isfinite(row["d"]) and not MICROSCOPY.search(row["status"])


def test_a_condition_without_the_control_in_its_repeats_is_not_tested():
    table = _mice()
    table.loc[table["Treatment"] == "drug", "Day"] += 10
    found = compare_measurements(_declared(table, "paired"), "vehicle")
    assert found.tests.loc[0, "status"] == "not tested: no repeat holds both conditions"
    assert found.row_tests.empty


@pytest.mark.parametrize("design", ["paired", "unpaired", "replicates"])
@pytest.mark.parametrize("normalised", [False, True])
def test_no_figure_names_a_field_or_an_image(design, normalised):
    measured = _declared(_mice(), design)
    if normalised:
        measured = normalize_measurements(measured, "vehicle")
    (figure,) = measurement_figures(measured, control="vehicle")["weight"]
    words = " ".join(text.get_text() for text in figure.findobj(Text))
    assert "mice" in words and not MICROSCOPY.findall(words)
    assert ("across repeats" in figure.caption) == (design != "replicates")
    assert hasattr(figure, "pairwise") == (design != "unpaired")
    assert len(figure.axes) == {"paired": 3, "unpaired": 1, "replicates": 2}[design]


def test_the_notes_have_no_microscopy_words_left():
    for note in (PAIR_NOTE, PAIR_NOTE_SEVERAL, PAIRED_NOTE):
        assert MICROSCOPY.findall(plain(note, "mice")) == []
        assert plain(note, None) == note


def test_normalised_values_are_relative_to_the_control_of_their_repeat():
    table = _mice()
    control = table["Treatment"] == "vehicle"
    paired = normalize_measurements(_declared(table, "paired"), "vehicle").objects["weight"]
    assert paired[control].groupby(table["Day"]).mean().to_numpy() == pytest.approx(np.ones(4))
    whole = normalize_measurements(_declared(table, "replicates"), "vehicle").objects["weight"]
    expected = table["weight"] / table.loc[control, "weight"].mean()
    assert whole.to_numpy() == pytest.approx(expected.to_numpy())


def test_a_feature_named_as_a_microscopy_coordinate_is_kept_under_another_name():
    measured = _declared(_mice(), "paired", ["weight", "t"])
    assert measured.renamed == {"t": "t (value)"} and measured.features == ("weight", "t (value)")


def test_a_table_without_conditions_is_plotted_and_not_compared():
    measured = measurement_tables(
        _mice(), features=["weight"], condition=None, design="replicates", unit="mouse"
    )
    (figure,) = measurement_figures(measured)["weight"]
    assert figure.axes[0].get_xticklabels()[0].get_text() == "all mice"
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
        ({"design": "replicates"}, "takes no repeat"),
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
