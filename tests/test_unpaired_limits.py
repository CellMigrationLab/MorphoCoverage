"""The declared unpaired design where its test is refused, has several controls or misses
repeats (Spec ADR 0017, UD3 to UD9): the marks agree with the evidence level, the design has one
test across biological repeats and no other p stands in for it, one individual in several folders
is never counted twice, and the words on the page are those of Welch's t-test, not the paired's.
"""

from __future__ import annotations

import html
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from morphocoverage import _unpaired_declared as words
from morphocoverage._condition_ids import PairingRefused
from morphocoverage._control import OWN
from morphocoverage._statistics_roles import (
    EVIDENCE_COLUMN,
    EVIDENCE_NOTE_COLUMN,
    OPPOSITE_NOTE,
    REPRODUCIBLE,
    TEST_ACROSS_COLUMN,
    across_column,
)
from morphocoverage._unpaired_declared import SPLIT_FOLDERS, SPLIT_FOLDERS_SHORT
from morphocoverage.data_check import check_designed_tables
from morphocoverage.glossary import GLOSSARY, glossary_terms
from morphocoverage.sampling_unit import unpaired_contrast
from morphocoverage.sampling_unit.unpaired_text import family_line, untested_lines
from morphocoverage.workflows import Setup, optimise, report
from morphocoverage.workflows._html_tests import figure_legends
from morphocoverage.workflows.html_report import html_report

CONTROL = {"condition": "healthy"}
TWO_CONTROLS = {"condition": {"healthyA": ["tumourA"], "healthyB": ["tumourB"]}}
COMMON = {"feature_cols": ["area"], "observation_unit": "cell"}


def _tables(repeats, *, fields=2, cells=8, seed=0):
    """Tables of ``repeats``: each ``(condition, folder, repeat group, log change, cells?)``; the
    area changed, the length not. The folders of one group share that individual's level."""
    rng = np.random.default_rng(seed)
    rows, cores, levels = [], [], {}
    for condition, folder, group, effect, imaged in repeats:
        level = levels.setdefault((condition, group), effect + rng.normal(0, 0.05))
        for core in range(fields):
            key = (condition, folder, group, f"{condition}_{folder}_{core}")
            cores.append(key)
            for _ in range(cells if imaged else 0):
                area = 100 * np.exp(level + rng.normal(0, 0.15))
                rows.append((*key, area, rng.normal(5, 0.5)))
    keys = ["condition", "biological_repeat", "repeat_group", "position_id"]
    return pd.DataFrame(rows, columns=[*keys, "area", "length"]), pd.DataFrame(cores, columns=keys)


def _own(conditions, n=4, empty=()):
    """``n`` repeats of each condition, each its own individual (``empty``: without cells)."""
    return [
        (c, f"{c}_{i}", f"{c}_{i}", effect, f"{c}_{i}" not in empty)
        for c, effect in conditions.items()
        for i in range(n)
    ]


def _report(tables, **fields):
    given = {"features": ("area", "length"), "control": CONTROL, "observation_unit": "cell"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(*tables, Setup("area", design="unpaired", **{**given, **fields}))


def _page(found, tables, folder):
    """The page's text, its tooltips and glossary included, without scripts or styles."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = html_report(found, *tables, folder)
    page = re.sub(r"<(script|style)\b.*?</\1>", " ", path.read_text("utf-8"), flags=re.DOTALL)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def _full(found):
    return " ".join(found.summary(detail="full").split())


FOLDERS = [
    (c, f"{c}_{i}{part}", f"{c}_{i}", effect, True)
    for c, effect in {"healthy": 0.0, "tumour": 0.6}.items()
    for i in range(2)
    for part in "ab"
]


@pytest.fixture(scope="module")
def several():
    """Two controls, each with its own condition: healthyA with tumourA, healthyB with tumourB."""
    conditions = {"healthyA": 0.0, "tumourA": 0.6, "healthyB": 0.0, "tumourB": 0.6}
    tables = _tables(_own(conditions))
    return _report(
        tables, control={"condition": {"healthyA": ["tumourA"], "healthyB": ["tumourB"]}}
    )


@pytest.fixture(scope="module")
def folders():
    """Two individuals a side, each in two folders: four folders are not four repeats."""
    tables = _tables(FOLDERS)
    return tables, _report(tables)


@pytest.fixture(scope="module")
def missing():
    """Five individuals a side, the last tumour one imaged without any cell."""
    tables = _tables(_own({"healthy": 0.0, "tumour": 0.6}, 5, empty=("tumour_4",)))
    return tables, _report(tables)


# --- UD8 with several controls: each screened comparison finds its own test ---


def test_with_several_controls_each_comparison_reads_its_own_unpaired_test(several):
    tests = several.discovery.tests.set_index(["feature", "condition"])
    welch = several.results["unpaired"].tests.set_index(["feature", "comparison"])
    assert set(tests.index) == set(welch.index)  # the screen names the comparison by its label
    for label in ("tumourA vs healthyA", "tumourB vs healthyB"):
        row = tests.loc[("area", label)]
        assert row["q_unpaired"] == welch.loc[("area", label), "q"] <= 0.05
        assert row["evidence_level"] == "reproducible" and bool(row["confirmed"])
    assert "None" not in " ".join(several.discovery.tests["evidence_note"])


def test_with_several_controls_a_refused_comparison_gives_its_code():
    """tumourA shares an individual with its control; tumourB does not."""
    repeats = _own({"healthyA": 0.0, "tumourA": 0.6, "healthyB": 0.0, "tumourB": 0.6})
    repeats[4] = ("tumourA", "healthyA_0", "healthyA_0", 0.6, True)
    tests = _report(_tables(repeats), control=TWO_CONTROLS).discovery.tests
    found = tests[tests["feature"] == "area"].set_index("condition")["evidence_note"]
    assert found["tumourA vs healthyA"] == (
        "unpaired test not assessed: unpaired_repeat_in_both_arms"
    )
    assert found["tumourB vs healthyB"] == ""


# --- one individual in several folders ---


def test_the_folders_of_one_individual_are_merged_never_given_a_repeat_group_each(folders):
    tables, found = folders
    settings = found.results["unpaired"].settings
    assert settings["refused"] == "repeat_group_merged"
    assert "merge them" in settings["why"]
    (warning,) = check_designed_tables(*tables, "unpaired", control=CONTROL, **COMMON).warnings
    assert "repeat_group_merged" in warning.title and "merge them" in warning.fix
    for said in (_full(found), warning.fix):
        assert "its own repeat group" not in said


def test_the_test_alone_and_optimise_give_the_same_advice(folders):
    tables, _ = folders
    common = {"control": CONTROL, "observation_unit": "cell"}
    setup = Setup("area", design="unpaired", **common)
    with pytest.raises(PairingRefused, match="merge them") as alone:
        unpaired_contrast(*tables, features=["area"], **common)
    with pytest.raises(PairingRefused, match="merge them") as planned:
        optimise(*tables, setup, fov_counts=[1], reservoir_fraction=0.5)
    for refused in (alone.value, planned.value):
        assert refused.code == "repeat_group_merged"
        assert "its own repeat group" not in str(refused)
    paired = Setup("area", **common)  # the paired design keeps its own advice
    with pytest.raises(PairingRefused, match="give each folder its own repeat group"):
        optimise(*tables, paired, fov_counts=[1], reservoir_fraction=0.5)


def test_the_advice_given_for_several_folders_counts_each_individual_once():
    tables = _tables(FOLDERS)
    for table in tables:
        table["biological_repeat"] = table["repeat_group"]
    common = {"features": ["area"], "control": CONTROL, "observation_unit": "cell"}
    (row,) = unpaired_contrast(*tables, **common).tests.to_dict("records")
    assert (row["n_condition"], row["n_control"]) == (2, 2) and row["code"] == "few_repeats_per_arm"


def test_a_refused_unpaired_test_is_never_said_to_be_a_paired_test_skipped(folders, tmp_path):
    tables, found = folders
    said = _full(found) + _page(found, tables, tmp_path)
    assert "paired test across repeats was skipped" not in said
    assert "was skipped" not in found.document.headlines["conditions"]
    assert "could not be paired" not in said
    assert "tested differ" not in found.document.headlines["conditions"]


def test_folders_of_one_individual_are_never_presented_as_independent(folders, several, tmp_path):
    """Two individuals a side, each in two folders: wherever the report counts or resamples the
    folders, it says that they are not independent (#737); with valid repeats it says nothing."""
    tables, found = folders
    for detail in ("short", "full"):
        texts = found.document.short if detail == "short" else found.document.sections
        for key in ("enough", "conditions"):
            assert SPLIT_FOLDERS in " ".join(texts[key].split()), (detail, key)
    # The page: the two cards, and the legend that counts "4 repeat folders per condition".
    page = _page(found, tables, tmp_path)
    assert page.count(SPLIT_FOLDERS) >= 2
    legend = figure_legends(found, *tables)["area"]
    assert "4 repeat folders per condition" in legend and SPLIT_FOLDERS_SHORT in legend
    assert SPLIT_FOLDERS not in _full(several)
    assert all(SPLIT_FOLDERS_SHORT not in text for text in figure_legends(several).values())


def test_the_screens_csvs_say_which_test_across_repeats_was_not_run(folders, missing, tmp_path):
    """#727: read apart from the page, a False or an empty q is not taken for a negative test.
    Refused: Welch's t-test and why; run: named; the paired design's files keep their columns."""
    for name, (tables, found), said in (
        ("refused", folders, "Welch's t-test not run: repeat_group_merged"),
        ("run", missing, "Welch's t-test"),
    ):
        _page(found, tables, tmp_path / name)
        for file in ("tests_cell_level.csv", "heatmap_d.csv"):
            table = pd.read_csv(tmp_path / name / "figures" / file)
            assert set(table[TEST_ACROSS_COLUMN]) == {said}, (name, file)
    rows = pd.DataFrame({"feature": ["area"], "condition": ["tumour"]})
    assert across_column(rows, None) == {}
    said = {TEST_ACROSS_COLUMN: ["paired t-test not run: W_REFERENCE_UNPAIRED"]}
    assert across_column(rows, "W_REFERENCE_UNPAIRED") == said


def test_two_levels_that_point_opposite_ways_are_reported():
    """One patient with most cells goes down, the eight others go up: the pooled cells and the
    repeat means both pass, in opposite directions, and the report says so (#738). The label
    and the marks are unchanged."""
    rng = np.random.default_rng(0)
    rows = []
    for condition in ("healthy", "tumour"):
        for i in range(9):
            large = condition == "tumour" and i == 8
            level = 0.0 if condition == "healthy" else (-0.3 if large else 0.4)
            for _ in range(600 if large else 10):
                name = f"{condition}_{i}"
                area = 100 * np.exp(level + rng.normal(0, 0.1))
                rows.append((condition, name, name, f"{name}_0", area, rng.normal(5, 0.5)))
    keys = ["condition", "biological_repeat", "repeat_group", "position_id"]
    objects = pd.DataFrame(rows, columns=[*keys, "area", "length"])
    found = _report((objects, objects[keys].drop_duplicates(ignore_index=True)))
    row = found.discovery.tests.set_index("feature").loc["area"]
    effect = found.results["unpaired"].tests.set_index("feature").loc["area", "effect"]
    assert row["d"] < 0 and effect > 1  # the pooled cells go down, the repeat means up
    assert (row[EVIDENCE_COLUMN], row[EVIDENCE_NOTE_COLUMN]) == (REPRODUCIBLE, OPPOSITE_NOTE)
    assert "both pass, but in opposite directions: area (tumour)" in _full(found)


# --- one test across biological repeats (owner question 2) ---


@pytest.mark.parametrize("case", ["folders", "missing"])
def test_no_randomization_over_whole_repeats_stands_beside_or_instead_of_welch(case, request):
    _, found = request.getfixturevalue(case)
    contrasts = [found.results["contrast"], *found.results["enough_features"].contrasts.values()]
    for contrast in contrasts:
        assert contrast.table[["p_value", "p_bonferroni", "p_floor"]].isna().all(axis=None)
        assert set(contrast.table["status"]) == {words.ONE_TEST}
        assert contrast.table["d_objects"].notna().all()  # the description stays
    assert "ranking" not in found.results
    full = _full(found)
    assert "Ranking within repeats" not in full and "distinct assignments" not in full
    assert "the unpaired design has one test across biological repeats" in full


def test_with_wells_no_randomization_over_them_stands_in_for_the_biological_repeats():
    tables = _tables(_own({"healthy": 0.0, "tumour": 0.6}))
    for table in tables:
        table["technical_repeat"] = "w" + table["position_id"].str[-1]
    found = _report(tables)
    assert found.results["contrast"].table["p_value"].isna().all()
    assert "Randomization tests over" not in _full(found)


# --- the design's evidence, read from valid repeat groups alone ---


def test_the_designs_evidence_is_never_read_from_folder_names(folders, missing):
    assert folders[1].settings["design_evidence"] == ""
    assert missing[1].settings["design_evidence"] == "W_REFERENCE_UNPAIRED"


def test_without_any_repeat_column_the_repeats_cannot_be_counted():
    tables = _tables(_own({"healthy": 0.0, "tumour": 0.6}))
    bare = tuple(t.drop(columns=["biological_repeat", "repeat_group"]) for t in tables)
    found = _report(bare)
    assert found.results["unpaired"].settings["refused"] == "unpaired_without_repeat_group"
    assert "folder_repeats" not in found.settings  # no column, so no folder name was read
    titles = " ".join(
        w.title
        for w in check_designed_tables(*bare, "unpaired", control=CONTROL, **COMMON).warnings
    )
    assert "unpaired_without_repeat_group" in titles


# --- what "reproducible" means on the page, and the marks that say it ---


def test_the_page_defines_reproducible_by_welchs_test(missing, tmp_path):
    tables, found = missing
    page = _page(found, tables, tmp_path)
    assert (
        "✓ also differs between these biological repeats: Welch's t-test on the biological-repeat"
        in page
    )
    assert "Welch's t-test on the biological repeat means: a difference" in page
    for paired in (
        "reproducible across repeats: the paired t-test",
        "Paired t-test on the biological repeat means: reproducibility",
        "the fold change the paired t-test compares",
        "the screen and the paired t-test both pass",
        "the paired t-test cannot run",
    ):
        assert paired not in page, paired
    assert (
        "a candidate differs between these biological repeats when the unpaired test also gives"
        in (_full(found))
    )


def test_the_marks_and_the_columns_agree_with_the_evidence_level(missing, tmp_path):
    tables, found = missing
    tests, ranking = found.discovery.tests, found.discovery.ranking.set_index("feature")
    assert list(tests["confirmed"]) == list(tests["evidence_level"] == "reproducible")
    assert found.discovery.confirmed() == ["area"] and bool(ranking.loc["area", "confirmed"])
    q = found.results["unpaired"].tests.set_index("feature")["q"]
    assert ranking.loc["area", "q_unpaired"] == q["area"]
    page = _page(found, tables, tmp_path)
    assert re.search(r"[+-]\d\.\d\d ✓", page)  # the heatmap's square
    (written,) = tmp_path.rglob("heatmap_d.csv")
    heatmap = pd.read_csv(written).set_index("feature")
    assert bool(heatmap.loc["area", "significant_across_repeats"])
    assert heatmap.loc["area", "q_unpaired"] == pytest.approx(q["area"], rel=1e-4)


def test_the_glossary_of_a_paired_page_is_unchanged():
    assert glossary_terms() is GLOSSARY
    changed = {t.name for t in GLOSSARY} - {
        t.name for t in set(GLOSSARY) & set(glossary_terms(unpaired=True))
    }
    assert changed == {
        "Unpaired design",
        "Paired t-test on the repeat means",
        "Treating cells as replicates",
        "Candidate and reproducible across repeats",
    }
    for term in glossary_terms(unpaired=True):
        if term.name in changed:
            assert "Welch" in term.meaning


def test_two_groups_of_individuals_differ_between_these_repeats_never_reproducible(missing):
    """Owner, 16 Dec 2026: each individual measured once, so a difference found by Welch's
    t-test differs between these biological repeats; it is never called reproducible (the
    column value ``reproducible`` stays, so that the files read the same)."""
    _, found = missing
    names = {term.name for term in glossary_terms(unpaired=True)}
    assert "Candidate and differs between these biological repeats" in names
    assert not any("reproducible" in name.lower() for name in names)
    text = _full(found)
    assert "A change with q ≤ 0.05 differs between these biological repeats" in text
    for claim in ("is reproducible across", "reproducible across these", "is reproducible when"):
        assert claim not in text, claim


# --- the correction family and q ---


def test_the_comparisons_corrected_together_are_named_and_q_is_defined(several):
    said = family_line(several.results["unpaired"])
    assert "p corrected for testing several comparisons at once" in said
    assert "share a control or a biological repeat" in said
    assert "2 comparisons (2 features; tumourA vs healthyA)" in said
    assert "and, apart, 2 comparisons (2 features; tumourB vs healthyB)" in said
    assert said in _full(several).replace("  ", " ")


def test_conditions_sharing_a_control_are_said_to_be_corrected_together():
    tables = _tables(_own({"healthy": 0.0, "tumour": 0.6, "rare": 0.3}))
    common = {"features": ["area", "length"], "control": CONTROL, "observation_unit": "cell"}
    said = family_line(unpaired_contrast(*tables, **common))
    assert "4 comparisons (2 features; rare vs healthy and tumour vs healthy)" in said
    assert "apart" not in said


def _main_tested(result):
    tests = result.tests
    return tests[(tests["kind"] == OWN) & tests["p"].notna()]


def test_q_is_benjamini_hochberg_over_every_p_of_the_shared_control_family():
    """One family for the conditions that share a control (owner, 16 Dec 2026): q is
    Benjamini-Hochberg over all its p at once, never per comparison."""
    tables = _tables(_own({"healthy": 0.0, "tumour": 0.6, "rare": 0.3}))
    common = {"features": ["area", "length"], "control": CONTROL, "observation_unit": "cell"}
    tested = _main_tested(unpaired_contrast(*tables, **common))
    assert len(tested) == 4 and tested["family"].nunique() == 1
    expected = stats.false_discovery_control(tested["p"].to_numpy(float), method="bh")
    assert tested["q"].to_numpy(float) == pytest.approx(expected, rel=1e-12)


def test_two_disjoint_controls_are_two_families_each_corrected_on_its_own(several):
    tested = _main_tested(several.results["unpaired"])
    assert tested["family"].nunique() == 2
    for _, family in tested.groupby("family"):
        assert len(family) == 2  # its two features
        expected = stats.false_discovery_control(family["p"].to_numpy(float), method="bh")
        assert family["q"].to_numpy(float) == pytest.approx(expected, rel=1e-12)


def test_the_page_calls_the_corrected_p_by_one_name(missing, tmp_path):
    tables, found = missing
    page = _page(found, tables, tmp_path)
    block = page[page.index("Each biological repeat counts once, by the mean") :]
    block = block[: block.index("Biological repeat means (CSV)")]
    assert " df p adjusted p " in block and "Adjusted p: p corrected" in block
    assert not re.search(r"\bq\b", block)


# --- a biological repeat imaged without a value ---


def test_a_repeat_imaged_without_cells_is_named_beside_n(missing, tmp_path):
    tables, found = missing
    row = found.results["unpaired"].tests.iloc[0]
    assert (row["n_condition"], row["n_control"]) == (4, 5)
    assert "1 biological repeat imaged without a value" in found.document.headlines["conditions"]
    for text in (_full(found), _page(found, tables, tmp_path)):
        assert "not counted in n: tumour_4 (tumour, 2 fields imaged)" in text
        assert "may itself be a result" in text


def test_nothing_is_said_of_missing_values_when_every_repeat_has_some(several):
    assert "without a value" not in _full(several)


# --- what is said of the comparisons that are not assessed ---


def test_repeat_means_that_do_not_vary_still_give_the_change_seen():
    tables = _tables(_own({"healthy": 0.0, "tumour": 0.6}, 3))
    tables[0]["area"] = tables[0]["condition"].map({"healthy": 100.0, "tumour": 150.0})
    common = {"features": ["area"], "control": CONTROL, "observation_unit": "cell"}
    (line,) = untested_lines(unpaired_contrast(*tables, **common))
    assert "no_variance" in line and "described only: area ×1.50" in line


def test_without_a_control_no_test_is_promised():
    tables = _tables(_own({"healthy": 0.0, "tumour": 0.6}))
    setup = Setup("area", design="unpaired", observation_unit="cell")
    check = check_designed_tables(*tables, "unpaired", **COMMON)
    for said in (setup.declaration(), check.understood):
        assert words.DESIGN_WITHOUT_CONTROL in said and words.DESIGN_LINE not in said
    (with_control,) = [s for s in _setup_lines() if "Design:" in s]
    assert with_control == words.DESIGN_LINE


def _setup_lines():
    return Setup("area", design="unpaired", observation_unit="cell", control=CONTROL).declaration()


def test_confirmed_biological_repeats_are_not_called_folders(folders, missing):
    assert "biological repeats" in _full(missing[1])
    assert "repeat folder" not in _full(missing[1])
    assert "repeat folder" in _full(folders[1])  # folders there: two of them are one repeat
    for _, found in (folders, missing):
        assert "more repeat folders" not in found.summary() + _full(found)


# --- the data check ---


@pytest.mark.parametrize("other", ["TUMOUR_0", "tumour_0 ", "tumour _0"])
def test_nearly_identical_names_of_repeats_are_warned_of(other):
    repeats = _own({"healthy": 0.0, "tumour": 0.6})
    repeats[0] = ("healthy", "f", other, 0.0, True)
    found = check_designed_tables(*_tables(repeats), "unpaired", control=CONTROL, **COMMON)
    (warning,) = found.warnings
    assert "nearly identical names" in warning.title
    assert repr(other) in warning.fix and "'tumour_0'" in warning.fix


def test_a_number_and_its_text_are_nearly_identical_names():
    repeats = _own({"healthy": 0.0, "tumour": 0.6})
    repeats[0] = ("healthy", "f", 1, 0.0, True)
    repeats[4] = ("tumour", "g", "1", 0.6, True)
    found = check_designed_tables(*_tables(repeats), "unpaired", control=CONTROL, **COMMON)
    assert any("nearly identical names" in w.title for w in found.warnings)


def test_different_names_are_not_warned_of():
    tables = _tables(_own({"healthy": 0.0, "tumour": 0.6}))
    assert not check_designed_tables(*tables, "unpaired", control=CONTROL, **COMMON).warnings


def test_a_shared_repeat_is_warned_of_with_a_list_of_controls():
    repeats = _own({"healthyA": 0.0, "tumourA": 0.6, "healthyB": 0.0, "tumourB": 0.6})
    repeats[4] = ("tumourA", "healthyA_0", "healthyA_0", 0.6, True)
    controls = {"condition": ("healthyA", "healthyB")}  # as a Setup pools several controls
    (warning,) = check_designed_tables(
        *_tables(repeats), "unpaired", control=controls, **COMMON
    ).warnings
    assert "1 biological repeat holds both a condition and one of the controls" in warning.title
    assert "healthyA_0" in warning.where
