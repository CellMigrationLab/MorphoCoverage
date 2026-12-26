"""Too few values for the exploratory test, from the table to every place that reads it: the
discovery, the reading, the page, the pairs and the unpaired design (``contrast_cells``)."""

from __future__ import annotations

import html
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from _helpers_html import _tables

from morphocoverage._statistics_roles import (
    DESCRIBED_ONLY,
    NOT_REPRODUCIBLE,
    REPRODUCIBLE,
    SCREEN_NOT_RUN,
)
from morphocoverage._too_few import TOO_FEW
from morphocoverage._unpaired_declared import DECLARE_UNPAIRED
from morphocoverage.plots_pairwise import (
    DIFFERENT_REPEATS,
    FEW_NOTE,
    PAIR_NOTE,
    pair_note,
    pairwise_contrasts,
)
from morphocoverage.sampling_unit import condition_contrast, feature_discovery
from morphocoverage.workflows import Setup, html_report, report
from morphocoverage.workflows._html_enough import enough_body
from morphocoverage.workflows._html_figures import _legend

FEATURES = ("band", "loading", "ratio")
EFFECTS = {"band": {"siA": 0.45}, "loading": {}, "ratio": {"siA": 0.6}}
CONDITIONS = ("siCTRL", "siA", "siB")


def _blot(repeats, conditions=CONDITIONS, each=lambda condition, repeat: 1, unpaired=False):
    """A made-up western blot: ``each`` values per condition and repeat, one band an image."""
    rng = np.random.default_rng(3)
    rows = []
    for r in range(1, repeats + 1):
        batch = rng.lognormal(0, 0.1 if unpaired else 0.3, len(FEATURES))
        for c in conditions:
            for k in range(each(c, r)):
                values = {
                    f: 100 * b * EFFECTS[f].get(c, 1) * rng.lognormal(0, 0.06)
                    for f, b in zip(FEATURES, batch, strict=True)
                }
                repeat = f"{c}{r}" if unpaired else f"R{r}"
                where = {"condition": c, "biological_repeat": repeat, "repeat_group": repeat}
                rows.append({**where, "image_file": f"{c}_{r}_{k}", "label_id": 1, **values})
    return pd.DataFrame(rows)


def _fields(table):
    keys = ["condition", "biological_repeat", "repeat_group", "image_file"]
    return table[[k for k in keys if k in table]].drop_duplicates()


def _pairs(table):
    return pairwise_contrasts(table, _fields(table), feature="band")


def _report(table, folder=None, control="siCTRL", **fields):
    setup = Setup(
        **{"features": list(FEATURES), "readout": "band", **fields},
        observation_unit="blot",
        control={"condition": control},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fovs = _fields(table)
        result = report(table, fovs, setup)
        page = html_report(result, table, fovs, folder).read_text() if folder else ""
    page = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.DOTALL)
    return result, _flat(html.unescape(re.sub(r"<[^>]+>", " ", page)))


def _flat(text):
    return " ".join(text.split())


@pytest.fixture(scope="module")
def blot(tmp_path_factory):
    folder = tmp_path_factory.mktemp("blot")
    return (*_report(_blot(4), folder), folder)


def test_the_reproducibility_test_alone_labels_a_blot(blot):
    discovery = blot[0].discovery
    tests = discovery.tests.set_index(["feature", "condition"])
    assert tests["status"].eq(TOO_FEW).all() and not tests["passes"].any()
    assert tests[["d", "p_cells", "q_cells", "d_repeat_mean"]].isna().all(axis=None)
    level = tests["evidence_level"]
    assert level[("band", "siA")] == level[("ratio", "siA")] == REPRODUCIBLE
    assert (level.drop([("band", "siA"), ("ratio", "siA")]) == NOT_REPRODUCIBLE).all()
    notes = tests["evidence_note"]
    assert notes[("band", "siA")] == SCREEN_NOT_RUN
    assert notes[("loading", "siA")] == f"{SCREEN_NOT_RUN}; t test not significant"


def test_features_without_a_d_are_ranked_by_the_paired_q_then_p(blot):
    discovery = blot[0].discovery
    paired = discovery.tests[discovery.tests["confirmed"]].sort_values(["q_paired", "p_paired"])
    assert discovery.top() == discovery.confirmed() == paired["feature"].tolist()
    assert len(discovery.top()) == 2
    assert discovery.ranking["score"].isna().all()
    assert discovery.ranking["direction"].iloc[0] == "4 of 4 lower"


def test_no_d_and_no_empty_number_is_shown_for_a_blot(blot):
    result, page, folder = blot
    contrast = result.results["contrast"]
    assert contrast.table[["d_objects", "d_fields", "effect_full"]].isna().all(axis=None)
    assert contrast.repeats[["d_mean", "d_min", "d_max"]].isna().all(axis=None)
    text = _flat(result.summary())
    for shown in (text, page):
        assert "blot-level screen (exploratory) was not run" in shown
        assert "nan" not in re.findall(r"\w+", shown)
        assert not re.search(r"\bd [+-]\d", shown)
    assert "The paired t-test on the repeat means decides alone" in text
    assert "2 of 3 features reproducible across repeats" in page
    cells = pd.read_csv(folder / "figures" / "tests_cell_level.csv")
    assert cells["version"].eq("not run: too few values").all() and cells["d"].isna().all()
    pairs = pd.read_csv(folder / "figures" / "band_pairs.csv")
    assert pairs["status"].eq(TOO_FEW).all() and pairs[["d", "p", "q"]].isna().all(axis=None)


@pytest.mark.parametrize("repeats", [1, 2])
def test_one_or_two_repeats_are_described_with_what_would_allow_a_test(repeats):
    result, _ = _report(_blot(repeats))
    assert not result.discovery.tests["confirmed"].any() and result.discovery.top() == []
    assert result.discovery.tests["evidence_level"].eq(DESCRIBED_ONLY).all()
    text = _flat(result.summary())
    assert "The values are described. With 3 biological repeats, a test on the repeat" in text
    assert not re.search(r"Cohen's d [+-]\d", text)


def test_one_small_repeat_among_larger_ones_keeps_the_exploratory_test():
    small = _blot(4, each=lambda c, r: 1 if (c, r) == ("siA", 3) else 8)
    discovery = _report(small)[0].discovery
    assert discovery.tests["status"].eq("ok").all() and "band" in discovery.top()
    assert discovery.ranking["score"].notna().any()


def test_a_skipped_condition_beside_a_tested_one_is_named():
    mixed = _blot(4, each=lambda c, r: 1 if c == "siB" else 6)
    result, _ = _report(mixed)
    status = result.discovery.tests.set_index("condition")["status"]
    assert status["siB"].eq(TOO_FEW).all() and status["siA"].eq("ok").all()
    text = _flat(result.summary())
    assert "was not run for siB: it needs at least 2 blots in a typical repeat" in text


def test_a_mouse_per_row_is_decided_by_welchs_test_when_declared_unpaired():
    mice = _blot(5, unpaired=True)
    declared = _report(mice, design="unpaired")[0].discovery
    tests = declared.tests.set_index(["feature", "condition"])
    assert tests["status"].eq(TOO_FEW).all() and tests["d"].isna().all()
    assert tests.loc[("band", "siA"), "evidence_level"] == REPRODUCIBLE
    assert tests.loc[("loading", "siA"), "evidence_level"] == NOT_REPRODUCIBLE
    reproducible = declared.tests[declared.tests["confirmed"]]
    assert declared.top() == list(dict.fromkeys(reproducible.sort_values("q_unpaired")["feature"]))
    undeclared = _report(mice)[0].discovery
    assert undeclared.tests["status"].eq(TOO_FEW).all() and undeclared.top() == []
    assert undeclared.tests["evidence_level"].eq(DESCRIBED_ONLY).all()
    two = _report(_blot(2, unpaired=True), design="unpaired")[0].discovery.tests
    assert two["evidence_level"].eq(DESCRIBED_ONLY).all()


def test_each_control_is_counted_with_its_own_conditions():
    table = _blot(
        4, ("siCTRL", "siA", "DMSO", "siB"), lambda c, r: 6 if c in ("DMSO", "siB") else 1
    )
    controls = {"siCTRL": ["siA"], "DMSO": ["siB"]}
    tests = _report(table, control=controls)[0].discovery.tests.set_index("condition")
    assert tests.loc["siA vs siCTRL", "status"].eq(TOO_FEW).all()
    assert tests.loc["siB vs DMSO", "status"].eq("ok").all()


def test_a_pair_below_the_limits_has_no_d_and_the_note_says_so():
    pairs = _pairs(_blot(4))
    assert pairs["status"].eq(TOO_FEW).all() and pairs["d"].isna().all()
    assert "5 in total" in pair_note(pairs)
    enough = _pairs(_blot(4, each=lambda c, r: 3))
    assert enough["d"].notna().all() and "5 in total" not in pair_note(enough)
    apart = _pairs(_blot(4, unpaired=True))
    assert apart["status"].eq(DIFFERENT_REPEATS).all() and apart["d"].isna().all()


def _cells_and_images(treated, control):
    """One feature with a condition's and its control's cells per repeat: a negative number is
    that many cells without a value, 0 an empty field."""
    rng = np.random.default_rng(5)
    rows, images = [], []
    for c, sizes in (("siCTRL", control), ("siA", treated)):
        for r, n in enumerate(sizes, start=1):
            where = {"condition": c, "biological_repeat": f"R{r}", "repeat_group": f"R{r}"}
            images.append({**where, "image_file": f"{c}_{r}"})
            for k in range(abs(n)):
                value = np.nan if n < 0 else rng.normal(60 if c == "siA" else 100, 3)
                rows.append({**images[-1], "label_id": k, "area": value})
    return pd.DataFrame(rows), pd.DataFrame(images)


def _both_answers(treated, control):
    """The contrast's row and the discovery's test (``None``: never compared) of siA."""
    table, fovs = _cells_and_images(treated, control)
    shared = {
        "group_cols": ["repeat_group", "condition"],
        "control": {"condition": "siCTRL"},
        "repeat_col": "repeat_group",
        "n_permutations": 99,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        contrast = condition_contrast(table, fovs, feature="area", n_draws=2, **shared)
        tests = feature_discovery(table, fovs, features=["area"], **shared).tests
    return contrast.cells.iloc[0], tests.iloc[0] if len(tests) else None


@pytest.mark.parametrize(
    ("treated", "control", "few", "repeats"),
    [
        ((-12, -12, 12), (12, 12, 12), False, None),
        ((0, 0, 12), (12, 12, 12), False, None),
        ((20, 20, -20, -20, -20), (20,) * 5, False, None),
        ((0, 2, 2, 1), (6,) * 4, False, None),
        ((1, 1, 1, 0, -1), (1,) * 5, True, 3),
        ((1, 1, 0, 0), (1,) * 4, True, 2),
    ],
)
def test_only_repeats_where_both_sides_hold_a_value_are_counted(treated, control, few, repeats):
    cells, test = _both_answers(treated, control)
    assert bool(cells["too_few_values"]) is few
    assert (test["status"] == TOO_FEW) is few
    if few:
        assert cells["repeats"] == test["repeats"] == repeats


def test_the_contrast_and_the_discovery_agree_with_missing_values():
    rng = np.random.default_rng(11)
    seen = {True: 0, False: 0}
    for _ in range(60):
        repeats = int(rng.integers(1, 6))
        treated, control = rng.choice([-2, 0, 1, 2, 2, 5, 6], size=(2, repeats)).tolist()
        if max(treated) <= 0 or max(control) <= 0:
            continue
        cells, test = _both_answers(treated, control)
        few = bool(cells["too_few_values"])
        seen[few] += 1
        if cells["repeats"] == 0:  # no repeat holds a value of both
            assert few
            if test is not None:  # the discovery then compares over the whole table (#793)
                held = [[n for n in side if n > 0] for side in (treated, control)]
                under = any(sum(n) < 5 or np.median(n) < 2 for n in held)
                assert under == (test["status"] == TOO_FEW), (treated, control)
            continue
        assert few == (test["status"] == TOO_FEW), (treated, control)
        assert not few or cells["repeats"] == test["repeats"], (treated, control)
    assert min(seen.values()) >= 10


def test_did_i_image_enough_does_not_cite_a_screen_that_was_not_run(tmp_path):
    result, page = _report(_blot(5, unpaired=True), tmp_path)
    for shown in (_flat(result.summary()), page):
        assert "over the whole table" in shown
        assert "(the exploratory screen)" not in shown
    more = _blot(5, each=lambda c, r: 6, unpaired=True)
    assert "over the whole table (the exploratory screen)" in _flat(_report(more)[0].summary())


def test_a_constant_feature_does_not_make_the_screen_of_a_blot_look_run(tmp_path):
    result, page = _report(_blot(4).assign(loading=1.0), tmp_path)
    statuses = set(result.discovery.tests["status"])
    assert TOO_FEW in statuses and len(statuses) == 2
    for shown in (_flat(result.summary()), page):
        assert "the exploratory blot-level screen not run (too few values)" in shown
        assert not re.search(r"\b0 candidates|not run for \d", shown)
        assert "Candidates come from" not in shown


def test_conditions_with_enough_and_too_few_repeats_are_decided_apart(tmp_path):
    table = _blot(4, each=lambda c, r: 0 if c == "siB" and r > 2 else 1)
    result, page = _report(table, tmp_path)
    for shown in (_flat(result.summary()), page):
        assert "For siA: the paired t-test on the repeat means decides alone." in shown
        assert "For siB: the values are described. With 3 biological repeats" in shown


def test_features_without_a_d_are_said_to_follow_the_candidates():
    table = _blot(4, each=lambda c, r: 6)
    follow = "then the features without a d, by the q of the paired t-test on the repeat means"
    assert follow not in _flat(_report(table)[0].summary())
    table.loc[~table["image_file"].str.endswith("_0"), "ratio"] = np.nan
    result = _report(table)[0]
    assert result.discovery.top() == ["band", "ratio"] and follow in _flat(result.summary())


STILL_RUN = "The randomization test over whole repeat folders still runs, because it shuffles"


def test_the_report_says_why_the_randomization_over_repeats_still_runs(tmp_path):
    result, page = _report(_blot(5, unpaired=True), tmp_path)
    assert result.results["contrast"].table["p_value"].notna().any()
    for shown in (_flat(result.summary()), _flat(result.summary(detail="full")), page):
        assert shown.count(STILL_RUN) == 1
    # Nothing to explain: too few repeats for that randomization, or Welch's test alone.
    assert STILL_RUN not in _flat(_report(_blot(2, unpaired=True))[0].summary())
    declared = _report(_blot(5, unpaired=True), design="unpaired")[0]
    assert STILL_RUN not in _flat(declared.summary())


def test_a_screen_that_was_not_run_is_never_said_to_run(tmp_path):
    result, page = _report(_blot(5, unpaired=True), tmp_path / "few")
    for shown in (_flat(result.summary()), _flat(result.summary(detail="full")), page):
        assert "only the exploratory screen runs" not in shown
        assert "Exploratory screen only" not in shown and "The screen is exploratory" not in shown
        assert "The candidates of the" not in shown
    assert "Described only (W_REFERENCE_UNPAIRED): the exploratory screen was not run" in page
    assert "which features to watch" not in page
    # How to declare that each row is its own animal; nothing was declared.
    for shown in (_flat(result.summary()), _flat(result.summary(detail="full")), page):
        assert DECLARE_UNPAIRED in shown and "You declared" not in shown
    # With enough values the screen runs, and its candidates are named.
    more = _blot(5, each=lambda c, r: 6, unpaired=True)
    result, page = _report(more, tmp_path / "enough")
    assert "Exploratory screen only (W_REFERENCE_UNPAIRED)" in page
    assert "they say which features to watch" in page
    # Without repeat_group too.
    absent = _report(_blot(5).drop(columns="repeat_group"))[0]
    assert "Described only (repeat_group_absent)" in _flat(absent.summary(detail="full"))


def test_several_controls_one_with_too_few_values(tmp_path):
    # Four groups of repeats: siA and its control hold 6 values each, siB and its own hold 1.
    controls = {"ctrlA": ["siA"], "ctrlB": ["siB"]}
    said = (
        "no repeat holds both a condition and its control, and 8 repeats lack the control "
        "declared for a condition they hold; only the exploratory screen can run."
    )
    for name, values in (("one", 6), ("both", 1)):
        table = _blot(
            4,
            conditions=("ctrlA", "siA", "ctrlB", "siB"),
            each=lambda c, r, values=values: values if c.endswith("A") else 1,
            unpaired=True,
        )
        result, page = _report(table, tmp_path / name, control=controls)
        cells = result.results["contrast"].cells.set_index("control_condition")
        assert cells["too_few_values"].to_dict() == {"ctrlA": values == 1, "ctrlB": True}
        assert cells["d_cells"].notna().to_dict() == {"ctrlA": values == 6, "ctrlB": False}
        # The data check names each condition's own control, and never says that it ran.
        assert said in _flat(result.summary(detail="full")) and said in page
        # One comparison was screened: the screen ran. None was: described only.
        assert ("Exploratory screen only (W_REFERENCE_UNPAIRED)" in page) == (values == 6)
        assert ("Described only (W_REFERENCE_UNPAIRED)" in page) == (values == 1)


def test_the_page_says_the_order_of_the_ranking(tmp_path):
    table = _many_candidates()
    features = [c for c in table if c.startswith("wide") or c in ("small", "ratio")]
    result, page = _report(table, tmp_path, readout="small", features=features)
    order = f"{result.discovery._ranked_by()}."
    assert order.startswith("Ranked with the features reproducible across repeats first")
    assert page.count("Ranked with the features reproducible across repeats first") >= 2
    assert "The best-ranked features Ranked with the features reproducible" in page


def test_a_paired_blot_has_no_randomization_to_explain(blot):
    assert STILL_RUN not in _flat(blot[0].summary()) and STILL_RUN not in blot[1]


def _many_candidates():
    """Six features with a large d that changes between repeats, one (``ratio``) reproducible
    with one value a repeat, and one (``small``) reproducible with a smaller d."""
    rng = np.random.default_rng(8)
    rows = []
    for r in range(1, 5):
        for c in ("siCTRL", "siA"):
            for k in range(12):
                treated = c == "siA"
                wide = (1, 5, 14, 30)[r - 1]
                values = {f"wide{i}": 50 + treated * wide + rng.normal() for i in range(6)}
                # The same spread of cells in every group: a small d, the same in each repeat.
                values["small"] = 50 + treated + (k - 5.5) / 4 + rng.normal(0, 0.05)
                values["ratio"] = 100 * (0.5 if treated else 1) * rng.lognormal(0, 0.03)
                if k:
                    values["ratio"] = np.nan
                where = {"condition": c, "biological_repeat": f"R{r}", "repeat_group": f"R{r}"}
                rows.append({**where, "image_file": f"{c}_{r}_{k}", "label_id": 1, **values})
    return pd.DataFrame(rows)


def test_reproducible_features_are_ranked_before_every_other_candidate():
    table = _many_candidates()
    wide = [f"wide{i}" for i in range(6)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = feature_discovery(
            table,
            _fields(table),
            features=[*wide, "small", "ratio"],
            control={"condition": "siCTRL"},
            n_permutations=499,
        )
    assert found.confirmed() == ["small", "ratio"] == found.top(2)
    ranking = found.ranking.set_index("feature")
    assert (ranking.loc[wide, "score"] > ranking.at["small", "score"]).all()
    others = ranking.loc[found.top(8)[2:], "score"]
    assert set(others.index) == set(wide) and others.is_monotonic_decreasing  # still by |d|
    said = _flat(found.summary())
    assert "Ranked with the features reproducible across repeats first, by the largest" in said
    assert "then the other candidates, by |d|" in said


def test_a_dash_first_seen_in_a_later_figure_is_explained_there():
    figure = plt.figure()
    first = _legend(figure, True, [], [PAIR_NOTE])
    later = _legend(figure, True, [PAIR_NOTE], [PAIR_NOTE, FEW_NOTE])
    again = _legend(figure, True, [PAIR_NOTE, FEW_NOTE], [FEW_NOTE])
    plt.close(figure)
    few = html.escape(FEW_NOTE)
    assert few not in first and few in later and few not in again
    assert html.escape(PAIR_NOTE) not in later and "as in the first figure above" in later


def test_a_rule_that_could_not_be_worked_out_is_said_with_its_reason():
    """It read "the rule of the last column: the nan", and "for all 1 features"."""
    objects, fovs = _tables()
    setup = Setup(
        readout="area",
        features=("area", "speed"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    objects.loc[objects["label_id"] == 1, "area"] = np.nan  # the readout, in every field
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        two = report(objects, fovs, setup)
        objects.loc[objects["label_id"] == 1, "speed"] = np.nan
        none = report(objects, fovs, setup)
    short = " ".join(two.document.short["enough"].split())
    assert "the rule of the last column: the mean-precision rule, per field" in short
    assert "could not be worked out" in short and "nan" not in short.split()
    headline = two.document.headlines["enough"]
    row = two.results["enough_features"].table.set_index("feature").loc["speed"]
    met, groups = int(row["precision_met"]), int(row["precision_groups"])
    assert f"; for speed, {met} of {groups} groups meet the default mean-precision" in headline
    assert "1 features" not in headline
    why = "own mean is could not be worked out for {}: some values were not measured"
    assert why.format("area") in headline
    assert why.format("area and speed") in none.document.headlines["enough"]
    assert "the rule of the last column" not in " ".join(none.document.short["enough"].split())
    assert "nan" not in re.sub("<[^>]+>", " ", enough_body(two, str)).split()
