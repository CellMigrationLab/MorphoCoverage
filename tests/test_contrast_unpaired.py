"""Conditions from different biological repeats: Welch's t on the repeat means (Spec ADR 0017).

The test and its interval against independent computations (the closed form, a published
example, every permutation of small designs) and against cases known by hand; the biological
repeat as the only replicate; every refusal code; the correction family; the false-positive
rate and the interval's coverage with few repeats.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats

from morphocoverage._condition_ids import PairingRefused
from morphocoverage.sampling_unit import condition_contrast, unpaired_contrast
from morphocoverage.sampling_unit import contrast_unpaired as cu
from morphocoverage.statistics import benjamini_hochberg, welch_t

KEYS = ["condition", "biological_repeat", "repeat_group", "position_id"]
CONTROL = {"condition": "healthy"}


def _tables(means, fields=2, cells=5, spread=1.0, seed=0):
    """Tables of a tissue microarray: ``means`` gives each condition its repeats' levels, a
    mapping repeat group -> level, or a list (each repeat its own group)."""
    rng = np.random.default_rng(seed)
    rows, acquired = [], []
    for condition, levels in means.items():
        if not isinstance(levels, dict):
            levels = {f"{condition}_{i}": level for i, level in enumerate(levels)}
        for group, level in levels.items():
            for f in range(fields):
                key = (condition, f"folder_{group}", group, f"{condition}_{group}_{f}")
                acquired.append(key)
                rows += [(*key, level + e) for e in rng.normal(0, spread, cells)]
    return pd.DataFrame(rows, columns=[*KEYS, "area"]), pd.DataFrame(acquired, columns=KEYS)


def _run(objects, fovs, **options):
    options = {"features": ["area"], "observation_unit": "cell", **options}
    if "contrasts" not in options:
        options.setdefault("control", CONTROL)
    return unpaired_contrast(objects, fovs, **options)


def _closed_form(a, b):
    """Welch's t, its degrees of freedom, p and 95% interval from their formulas, the t
    distribution integrated numerically (nothing of ``ttest_ind``)."""
    va, vb = (sum((x - sum(s) / len(s)) ** 2 for x in s) / (len(s) - 1) / len(s) for s in (a, b))
    difference, se = sum(a) / len(a) - sum(b) / len(b), (va + vb) ** 0.5
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    norm = special.gamma((df + 1) / 2) / (np.sqrt(df * np.pi) * special.gamma(df / 2))

    def tail(t):
        density = lambda x: norm * (1 + x**2 / df) ** (-(df + 1) / 2)
        return 2 * integrate.quad(density, abs(t), np.inf, epsabs=1e-13)[0]

    low, high = 0.0, 1e3
    for _ in range(200):  # the 97.5% quantile by bisection
        middle = (low + high) / 2
        low, high = (middle, high) if tail(middle) > 0.05 else (low, middle)
    t = difference / se
    return difference, difference - low * se, difference + low * se, t, df, tail(t)


def _t(a, b):
    """Welch's t from its formula."""
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


# --- the test against independent computations --------------------------------------------------


@pytest.mark.parametrize("n, m", [(3, 3), (3, 8), (4, 5), (6, 3)])
@pytest.mark.parametrize("log", [True, False], ids=["fold change", "difference"])
def test_welch_is_its_closed_form(n, m, log):
    rng = np.random.default_rng(n * 10 + m)
    a, b = rng.lognormal(0.4, 0.3, n), rng.lognormal(0.0, 0.6, m)
    got = welch_t(a, b, log)
    effect, low, high, t, df, p = _closed_form(*((np.log(a), np.log(b)) if log else (a, b)))
    if log:
        effect, low, high = np.exp([effect, low, high])
    expected = {"effect": effect, "ci_low": low, "ci_high": high, "t": t, "df": df, "p": p}
    assert got == pytest.approx(expected, rel=1e-7)
    if log:  # the fold change is the ratio of the geometric means
        assert got["effect"] == pytest.approx(stats.gmean(a) / stats.gmean(b))


@pytest.mark.parametrize("log", [True, False], ids=["fold change", "difference"])
def test_welch_is_scipys_unequal_variance_test_with_unequal_repeats(log):
    """Welch's df and p, never Student's pooled ones: 3 repeats against 7 of a wider spread."""
    rng = np.random.default_rng(7)
    a, b = rng.lognormal(0.3, 0.1, 3), rng.lognormal(0.0, 0.8, 7)
    got = welch_t(a, b, log)
    first, second = (np.log(a), np.log(b)) if log else (a, b)
    welch = stats.ttest_ind(first, second, equal_var=False)
    student = stats.ttest_ind(first, second, equal_var=True)
    assert (got["df"], got["p"]) == pytest.approx((welch.df, welch.pvalue), rel=1e-10)
    assert got["df"] != pytest.approx(student.df) and got["p"] != pytest.approx(student.pvalue)


def test_welch_gives_the_published_result_of_students_sleep_data():
    """R's ``t.test(extra ~ group, data = sleep)``, printed in its documentation."""
    first = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0]
    second = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4]
    got = welch_t(first, second, log=False)
    assert got["t"] == pytest.approx(-1.8608, abs=5e-5)
    assert got["df"] == pytest.approx(17.776, abs=5e-4)
    assert got["p"] == pytest.approx(0.07939, abs=5e-6)
    assert (got["ci_low"], got["ci_high"]) == pytest.approx((-3.3654832, 0.2054832), abs=5e-7)


def test_welch_agrees_with_every_permutation_of_small_designs():
    """The exact permutation p of Welch's t, every relabelling enumerated: close to its p on
    average with 5 and 6 repeats; with 3 a side it cannot go below 0.1, where Welch's can."""
    rng = np.random.default_rng(5)
    gaps = []
    for _ in range(40):
        a, b = rng.normal(rng.uniform(0, 2), 1, 5), rng.normal(0, 1, 6)
        pooled = np.concatenate([a, b])
        picked = np.array(list(combinations(range(11), 5)))
        rest = np.array([[i for i in range(11) if i not in row] for row in picked])
        null = np.abs([_t(pooled[one], pooled[two]) for one, two in zip(picked, rest, strict=True)])
        observed = welch_t(a, b, log=False)
        exact = np.mean(null >= abs(observed["t"]) - 1e-12)
        gaps.append(observed["p"] - exact)
    assert abs(np.mean(gaps)) < 0.01 and np.max(np.abs(gaps)) < 0.06
    assert 2 / len(list(combinations(range(6), 3))) == pytest.approx(0.1)
    assert welch_t([5.0, 5.1, 5.2], [1.0, 1.1, 1.2], log=False)["p"] < 0.001


@pytest.mark.filterwarnings("error")
def test_welch_in_cases_known_by_hand():
    # Equal sizes and variances: the pooled t, with 2n - 2 degrees of freedom.
    got = welch_t([4, 5, 6], [1, 2, 3], log=False)
    assert got["t"] == pytest.approx(3 / np.sqrt(2 / 3)) and got["df"] == pytest.approx(4)
    # One side constant: a one-sample test of the other against it.
    got = welch_t([4, 5, 6], [2, 2, 2, 2], log=False)
    assert got["df"] == pytest.approx(2)
    assert got["p"] == pytest.approx(stats.ttest_1samp([4, 5, 6], 2).pvalue)
    # The sides exchanged: the inverse fold change and interval, the same p.
    one, other = welch_t([2, 3, 4], [1, 2, 2.5], True), welch_t([1, 2, 2.5], [2, 3, 4], True)
    assert one["p"] == pytest.approx(other["p"])
    assert one["effect"] == pytest.approx(1 / other["effect"])
    assert one["ci_low"] == pytest.approx(1 / other["ci_high"])


def test_welch_does_not_overflow_and_does_not_depend_on_the_unit():
    a, b = np.array([1.0, 1.2, 1.5]), np.array([-0.9, -1.1, -1.4])
    plain, large = welch_t(a, b, False), welch_t(a * 6e307, b * 3e307, False)
    assert np.isfinite(list(large.values())).all()
    for factor in (2.0**-1000, 1e-9, 1e9):
        scaled = welch_t(a * factor, b * factor, False)
        assert scaled["p"] == pytest.approx(plain["p"], rel=1e-9)
        assert scaled["ci_low"] == pytest.approx(plain["ci_low"] * factor, rel=1e-9)


def test_welch_refuses_what_it_cannot_test():
    for bad in ([1.0], [1.0, np.nan], [1.0, np.inf]):
        with pytest.raises(ValueError):
            welch_t(bad, [1.0, 2.0, 3.0], log=False)
    with pytest.raises(ValueError, match="positive"):
        welch_t([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], log=True)


def test_welch_gives_no_p_when_no_side_varies():
    # The second side's means differ by the rounding of a sum alone.
    got = welch_t([0.3, 0.3, 0.3], [0.1 + 0.2, 0.3, 0.3], log=True)
    assert got["effect"] == pytest.approx(1.0)
    assert np.isnan([got[k] for k in ("ci_low", "ci_high", "t", "df", "p")]).all()


# --- the table: the biological repeat is the replicate --------------------------------------------


def test_each_row_reports_the_repeats_of_each_side_and_the_test_on_their_means():
    objects, fovs = _tables({"healthy": [10, 11, 12, 10.5], "tumour": [14, 15, 13, 16, 15.5]})
    found = _run(objects, fovs)
    row = found.tests.iloc[0]
    assert (row["n_condition"], row["n_control"]) == (5, 4)
    assert row["repeats_control"] == [f"healthy_{i}" for i in range(4)]
    means = objects.groupby(["condition", "repeat_group"])["area"].mean()
    expected = welch_t(means["tumour"], means["healthy"], log=True)
    assert {k: row[k] for k in expected} == pytest.approx(expected)
    assert row["values"] == "normalised" and row["q"] == row["p"] and row["code"] == ""
    assert not any(
        "d" == c or "cohen" in c or "hedges" in c for c in found.tests
    )  # “What did the extra fields buy?”
    assert found.settings["design"] == "unpaired"


def test_more_cells_or_fields_never_add_a_replicate():
    """Every cell imaged ten times, then every field split in four: n, the test and its
    interval are unchanged, where a test on the cells would gain certainty."""
    objects, fovs = _tables({"healthy": [10, 11, 12], "tumour": [12, 13, 14]}, fields=4)
    first = _run(objects, fovs).tests
    cells = pd.concat([objects] * 10, ignore_index=True)
    split = objects.assign(position_id=[f"{p}_{i % 4}" for i, p in enumerate(objects.position_id)])
    for more, acquired in ((cells, fovs), (split, split[KEYS].drop_duplicates())):
        again = _run(more, acquired).tests
        assert again["n_condition"].tolist() == [3]
        for column in ("effect", "ci_low", "ci_high", "t", "df", "p"):
            assert again[column].tolist() == pytest.approx(first[column].tolist())


def test_the_repeat_means_are_those_the_paired_test_reads():
    """“How many fields should I image next time?”: the two designs differ only in the test."""
    rng = np.random.default_rng(3)
    shared = {"healthy": {}, "tumour": {}}
    for i in range(4):
        shared["healthy"][f"g{i}"], shared["tumour"][f"g{i}"] = rng.normal(10, 1, 2)
    objects, fovs = _tables(shared, fields=3)
    objects = objects.drop(index=objects.index[::7])  # unequal fields
    objects.loc[objects.index[::11], "area"] = np.nan
    paired = condition_contrast(
        objects, fovs, feature="area", control=CONTROL, cell_test=False, observation_unit="cell"
    ).table.set_index("biological_repeat")
    means = _run(objects, fovs).means.set_index(["condition", "biological_repeat"])["mean"]
    for side, column in (("tumour", "mean"), ("healthy", "control_mean")):
        assert means[side].to_dict() == pytest.approx(paired[column].to_dict(), rel=1e-12)


@pytest.mark.parametrize("scale, values", [(None, "raw"), ("difference", "raw")])
def test_the_scale_is_the_paired_tests_rule(scale, values):
    means = {"healthy": [1, 2, 3], "tumour": [4, 5, 7]}
    objects, fovs = _tables(means, spread=0.1)
    assert _run(objects, fovs).tests["values"].tolist() == ["normalised"]
    if scale is None:  # one observation that is not positive, anywhere: every row on the means
        objects.loc[0, "area"] = -0.1
        with pytest.raises(ValueError, match="ratio scale"):
            _run(objects, fovs, scales={"area": "ratio"})
    row = _run(objects, fovs, scales=scale and {"area": scale}).tests.iloc[0]
    assert row["values"] == values
    sides = objects.groupby(["condition", "repeat_group"])["area"].mean()
    assert row["effect"] == pytest.approx(sides["tumour"].mean() - sides["healthy"].mean())


# --- what is not assessed, and what is refused ----------------------------------------------------


@pytest.mark.parametrize("n, m", [(2, 5), (5, 2), (1, 1)])
def test_fewer_than_three_repeats_on_a_side_is_not_assessed(n, m):
    objects, fovs = _tables({"healthy": range(10, 10 + m), "tumour": range(20, 20 + n)})
    found = _run(objects, fovs)
    row = found.tests.iloc[0]
    assert row["code"] == cu.FEW_REPEATS_PER_ARM == "few_repeats_per_arm"
    assert (row["n_condition"], row["n_control"]) == (n, m)
    assert f"{n} biological repeat" in row["status"] and f"and {m} of healthy" in row["status"]
    assert row[["effect", "ci_low", "ci_high", "t", "df", "p", "q"]].isna().all()
    assert len(found.means) == n + m and found.means["mean"].notna().all()  # still described


def test_a_repeat_without_a_value_is_not_counted():
    objects, fovs = _tables({"healthy": [10, 11, 12], "tumour": [13, 14, 15]})
    objects = objects[objects["repeat_group"] != "tumour_0"]  # imaged, no cell
    found = _run(objects, fovs)
    assert found.tests["code"].tolist() == [cu.FEW_REPEATS_PER_ARM]
    assert found.tests["n_condition"].tolist() == [2]
    empty = found.means.set_index("biological_repeat").loc["tumour_0"]
    assert (empty["fields"], empty["observations"]) == (2, 0) and np.isnan(empty["mean"])


def test_repeat_means_that_do_not_vary_are_not_assessed_never_not_significant():
    objects, fovs = _tables({"healthy": [10] * 3, "tumour": [12] * 4}, spread=0.0)
    row = _run(objects, fovs).tests.iloc[0]
    assert row["code"] == cu.NO_VARIANCE == "no_variance"
    assert row["status"].startswith("not assessed across repeats")
    assert row["effect"] == pytest.approx(1.2) and np.isnan(row["p"]) and np.isnan(row["q"])


def test_a_repeat_in_both_arms_refuses_that_row_and_names_the_repeat():
    """The other condition is still tested; nothing is tested with the shared repeat dropped."""
    means = {
        "healthy": {"P1": 10, "P2": 11, "P3": 12, "P4": 11},
        "tumour": {"P4": 14, "P5": 15, "P6": 16, "P7": 15},
        "adenoma": {"P8": 12, "P9": 13, "P10": 14},
    }
    objects, fovs = _tables(means)
    tests = _run(objects, fovs).tests.set_index("condition")
    assert tests.loc["tumour", "code"] == cu.REPEAT_IN_BOTH_ARMS == "unpaired_repeat_in_both_arms"
    assert "(P4)" in tests.loc["tumour", "status"] and "refused" in tests.loc["tumour", "status"]
    assert np.isnan(tests.loc["tumour", "p"]) and np.isnan(tests.loc["tumour", "effect"])
    assert tests.loc["adenoma", "code"] == "" and tests.loc["adenoma", "p"] > 0
    # Decided from the fields acquired: one without a cell counts.
    without = objects[~((objects["condition"] == "tumour") & (objects["repeat_group"] == "P4"))]
    again = _run(without, fovs).tests.set_index("condition")
    assert again.loc["tumour", "code"] == cu.REPEAT_IN_BOTH_ARMS


def test_without_repeat_group_the_test_is_refused_never_run_on_folder_names():
    objects, fovs = _tables({"healthy": [10, 11, 12], "tumour": [13, 14, 15]})
    with pytest.raises(PairingRefused) as refused:
        _run(objects.drop(columns="repeat_group"), fovs.drop(columns="repeat_group"))
    assert refused.value.code == cu.WITHOUT_REPEAT_GROUP == "unpaired_without_repeat_group"
    assert "folder names are not read as biological repeats" in str(refused.value)


def test_the_repeats_are_the_repeat_groups_never_the_folder_names():
    """``rep1`` of both conditions are two patients; two folders' names decide nothing."""
    objects, fovs = _tables({"healthy": [10, 11, 12], "tumour": [13, 14, 15]})
    expected = _run(objects, fovs).tests["p"].tolist()
    for table in (objects, fovs):
        table["biological_repeat"] = "rep" + table["repeat_group"].str[-1]
    found = _run(objects, fovs).tests
    assert found["code"].tolist() == [""] and found["p"].tolist() == expected


def test_the_secondary_rows_of_several_controls():
    """“Could I have sampled more efficiently?”: a control against the master is tested as a main
    row, in its own family;
    two conditions each normalised to its own control need the paired design."""
    levels = {"healthy": 10, "tumour": 13, "healthy_b": 11, "tumour_b": 15}
    means = {c: [v, v + 1, v + 0.5] for c, v in levels.items()}
    rows = [
        ("own_control", "tumour", "healthy", None, None),
        ("own_control", "tumour_b", "healthy_b", None, None),
        ("vs_master_raw", "healthy_b", "healthy", None, None),
        ("across_normalised", "tumour_b", "tumour", "healthy_b", "healthy"),
    ]
    columns = ["kind", "condition", "reference", "condition_control", "reference_control"]
    found = _run(*_tables(means), contrasts=pd.DataFrame(rows, columns=columns))
    tests = found.tests.set_index("kind")
    assert tests.loc["across_normalised", "code"] == cu.NEEDS_PAIRED_DESIGN == "needs_paired_design"
    assert np.isnan(tests.loc["across_normalised", "p"])
    master = tests.loc["vs_master_raw"]
    sides = found.means.groupby("condition")["mean"].apply(list)
    assert master["p"] == pytest.approx(welch_t(sides["healthy_b"], sides["healthy"], True)["p"])
    assert master["q"] == master["p"]  # alone in its family
    assert tests.loc["own_control", "family"].tolist() == [0, 1]  # no repeat nor control shared


# --- the correction family ------------------------------------------------------------------------


def test_q_is_corrected_over_the_features_and_conditions_that_share_a_control():
    means = {"healthy": [10, 11, 12], "a": [12, 13, 15], "b": [11, 12, 12.5], "c": [20, 25]}
    objects, fovs = _tables(means)
    objects["length"] = np.random.default_rng(1).normal(5, 1, len(objects))
    tests = _run(objects, fovs, features=["area", "length"]).tests
    assert tests["family"].nunique() == 1
    assert tests["q"].to_numpy() == pytest.approx(
        benjamini_hochberg(tests["p"].to_numpy(float)), nan_ok=True
    )
    assert tests["p"].notna().sum() == 4  # c, with 2 repeats, is in no family
    apart = _run(objects, fovs, features=["area"], families={"a": "first", "b": "second"}).tests
    tested = apart[apart["p"].notna()]
    assert tested["q"].tolist() == tested["p"].tolist()  # each declared experiment on its own


def test_a_condition_the_tables_do_not_hold_is_refused():
    objects, fovs = _tables({"healthy": [1, 2, 3], "tumour": [4, 5, 6]})
    with pytest.raises(ValueError, match="absent from the tables"):
        _run(objects, fovs, control={"condition": "Healthy"})
    with pytest.raises(ValueError, match="one of control and contrasts"):
        _run(objects, fovs, control=None)


# --- few repeats: the rate of false positives and the interval ------------------------------------


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_false_positives_stay_near_5_percent_with_few_repeats_where_cells_do_not(n):
    """No effect, repeats that differ (SD 0.5 of a cell's): Welch's p is at most 0.05 in about
    5% of experiments (fewer with 3 repeats), and its interval holds the true difference in
    the others; counting the cells as replicates finds a difference in most."""
    rng = np.random.default_rng(n)
    simulated, hits, held, cells = 1500, 0, 0, 0
    for _ in range(simulated):
        levels = rng.normal(10, 0.5, (2, n, 1))
        a, b = levels + rng.normal(0, 1, (2, n, 60))
        got = welch_t(a.mean(1), b.mean(1), log=False)
        hits += got["p"] <= 0.05
        held += got["ci_low"] <= 0 <= got["ci_high"]
        cells += stats.ttest_ind(a.ravel(), b.ravel()).pvalue <= 0.05
    assert 0.02 <= hits / simulated <= 0.065  # 4 standard errors around 3.5% to 5%
    assert hits + held == simulated
    assert cells / simulated > 0.4
