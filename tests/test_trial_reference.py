"""The max-over-trials reference of a parameter search (``sampling_unit.trial_reference``) and
the label shuffles it shares with the whole-table test (``_label_shuffles``), on small tables
with known answers. The table builder is ``test_trial_score``'s, rewritten for wells."""

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit import (
    MIN_ASSIGNMENTS,
    TrialScoreOptions,
    max_over_trials_reference,
    score_parameter_trial,
)
from morphocoverage.sampling_unit import _label_shuffles as shuffles
from morphocoverage.sampling_unit import trial_reference as tr
from morphocoverage.sampling_unit.trial_score import NOT_ASSESSED, SCORED, SINGLE_REPEAT
from morphocoverage.sampling_unit.whole_table import shuffle_test, whole_table_tests

FEATURES = ["f1", "f2"]
METHODS = ["neighbour", "neighbour_all", "energy", "whole_table", "distance", "both"]


def _fovs(fields, repeats=("r1",), conditions=("ctrl", "drug"), wells=None):
    """``fields`` a condition and repeat; ``wells(condition, i)`` names field ``i``'s well."""
    rows = [
        {"fov_id": f"{c}-{r}-{i}", "condition": c, "biological_repeat": r, "repeat_group": r}
        | ({} if wells is None else {"well": wells(c, i)})
        for r in repeats
        for c in conditions
        for i in range(fields)
    ]
    return pd.DataFrame(rows)


def _trial(fovs, shift=0.0, seed=0, cells=6, by=None):
    """One trial's observations: the drug fields shifted by ``shift``; ``by`` adds a shift
    shared by the fields of one value of that column (a well's batch)."""
    rng = np.random.default_rng(seed)
    where = np.repeat(np.arange(len(fovs)), cells)
    values = rng.normal(size=(len(where), len(FEATURES)))
    values += shift * (fovs["condition"] == "drug").to_numpy()[where, None]
    if by is not None:
        codes = fovs.groupby(["biological_repeat", by]).ngroup().to_numpy()
        values += rng.normal(0, 5, (codes.max() + 1, len(FEATURES)))[codes[where]]
    frame = pd.DataFrame(values, columns=FEATURES)
    return frame.assign(fov_id=fovs["fov_id"].to_numpy()[where])


def _reference(trials, fovs, n=200, unit_col=None, seed=0, **kwargs):
    kwargs = {"control": "ctrl", "options": TrialScoreOptions(random_state=seed)} | kwargs
    return max_over_trials_reference(
        trials, fovs, n_shuffles=n, unit_col=unit_col, features=FEATURES, **kwargs
    )


# --- the p ---------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["neighbour", "energy"])
def test_three_against_three_enumerates_to_two_of_twenty_and_is_unresolved(method):
    # The observed assignment and its mirror separate the fields; the 18 others mix them.
    fovs = _fovs(3)
    found = _reference({"a": _trial(fovs, 50.0)}, fovs, method=method)
    assert found.exact and found.assignments == len(found.maxima) == 20
    assert found.share == 2 / 20
    assert np.isnan(found.p) and found.status == tr.UNRESOLVED
    assert found.assignments < MIN_ASSIGNMENTS and "cannot resolve" in found.limitation
    assert SINGLE_REPEAT in found.limitation


@pytest.mark.parametrize("method", METHODS)
def test_an_enumerated_p_is_the_exact_share(method):
    # Two repeats of 3 against 3 fields: 400 assignments. The score reads each repeat apart
    # (A, B, E: either repeat may be mirrored, 4 of 400) or their shared direction (C, D, F: 2).
    fovs = _fovs(3, repeats=("r1", "r2"))
    found = _reference({"a": _trial(fovs, 50.0)}, fovs, n=400, method=method)
    assert found.exact and found.assignments == len(found.maxima) == 400
    assert found.status == SCORED and found.p == found.share
    assert found.p == (2 if method in ("whole_table", "distance", "both") else 4) / 400


def test_a_drawn_p_counts_the_observed_assignment_among_its_draws():
    fovs = _fovs(6)
    found = _reference({"a": _trial(fovs, 50.0)}, fovs, n=30, method="energy")
    assert not found.exact and found.assignments == 924 and len(found.maxima) == 30
    extreme = shuffles.count_at_least(found.maxima, found.observed)
    assert found.p == found.share == (extreme + 1) / 31


def test_no_more_assignments_than_shuffles_are_enumerated():
    # Each assignment scores every trial again, so no enumeration budget beyond n_shuffles.
    fovs = _fovs(3)
    trials = {"a": _trial(fovs, 50.0)}
    assert _reference(trials, fovs, n=20, method="energy").exact
    drawn = _reference(trials, fovs, n=19, method="energy")
    assert not drawn.exact and len(drawn.maxima) == 19 and np.isnan(drawn.p)


def test_null_data_stays_inside_its_reference():
    # Ten searches of six trials without an effect: the best of six is not evidence.
    fovs = _fovs(5)
    ps, naive = [], []
    for search in range(10):
        trials = {k: _trial(fovs, seed=100 * search + k, cells=2) for k in range(6)}
        found = _reference(trials, fovs, n=19, seed=search, method="energy")
        ps.append(found.p)
        alone = _reference({0: trials[found.best]}, fovs, n=19, seed=search, method="energy")
        naive.append(alone.p)
    assert np.mean(ps) > 0.3 and np.sum(np.array(ps) <= 0.05) <= 2
    # The best trial against its own shuffles alone looks better than chance.
    assert np.mean(naive) < 0.6 * np.mean(ps)


def test_a_real_effect_is_outside_its_reference():
    fovs = _fovs(4, repeats=("r1", "r2", "r3"))
    trials = {k: _trial(fovs, shift, seed=k) for k, shift in enumerate((0.0, 4.0, 0.5))}
    found = _reference(trials, fovs, n=99, method="energy")
    assert found.best == 1 and found.p == 1 / 100
    assert found.reason == "" and found.limitation.startswith("fields shuffled one by one")


# --- the maximum over the trials -------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_every_trial_reads_the_same_assignment_and_the_best_is_kept(method):
    fovs = _fovs(4, repeats=("r1", "r2", "r3"))
    trials = {k: _trial(fovs, 1.0, seed=k) for k in range(3)}
    together = _reference(trials, fovs, n=25, method=method)
    alone = [_reference({k: t}, fovs, n=25, method=method) for k, t in trials.items()]
    assert together.maxima.tolist() == np.max([a.maxima for a in alone], axis=0).tolist()
    assert together.observed == max(a.observed for a in alone)
    assert together.best == int(np.argmax([a.observed for a in alone]))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("wells", [False, True])
def test_the_observed_score_is_score_parameter_trials(method, wells):
    fovs = _fovs(4, repeats=("r1", "r2"), wells=lambda c, i: f"{c}{i // 2}")
    if wells:
        fovs = fovs.rename(columns={"well": "technical_repeat"})
    trials = {"a": _trial(fovs, 1.0), "b": _trial(fovs, 2.0, seed=1)}
    found = _reference(trials, fovs, n=5, method=method)
    own = {
        k: score_parameter_trial(t, fovs, features=FEATURES, method=method, control="ctrl")
        for k, t in trials.items()
    }
    assert found.observed == pytest.approx(own[found.best].score, rel=1e-12)
    assert found.trials["score"].tolist() == [s.score for s in own.values()]
    assert found.shuffled == ("technical_repeat" if wells else "field")


def test_a_shuffle_scores_as_the_same_table_relabelled():
    # A shuffled score is score_parameter_trial's own on the relabelled tables.
    fovs = _fovs(4, repeats=("r1", "r2"))
    objects = _trial(fovs, 1.0)
    for method in METHODS:
        scoring = tr.Scoring(FEATURES, method, "ctrl", None, None, TrialScoreOptions())
        found = tr.compared_trial(objects, fovs, scoring)
        moved = tr._shuffled(found, None)
        row = shuffles.permuted_within(moved.labels, moved.repeat, 1, np.random.default_rng(3))[1]
        order = found.data.fovs.iloc[tr.canonical_fields(found.data)]["fov_id"]
        given = dict(zip(order, moved.by_field(row), strict=True))
        relabelled = fovs.assign(condition=fovs["fov_id"].map(given))
        assert (relabelled["condition"] != fovs["condition"]).any()
        expected = score_parameter_trial(
            objects, relabelled, features=FEATURES, method=method, control="ctrl"
        )
        score = tr.relabelled_score(found, moved.by_field(row))
        assert score == pytest.approx(expected.score, rel=1e-9)


# --- what a shuffle moves ----------------------------------------------------------------------


@pytest.mark.parametrize("drawn", [True, False])
def test_shuffles_keep_each_repeats_condition_counts(drawn):
    labels = np.array([0, 0, 1, 2, 0, 1, 1, 1])
    repeat = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    rows = list(shuffles.every_assignment(labels, repeat))
    if drawn:
        rows = list(shuffles.permuted_within(labels, repeat, 300, np.random.default_rng(0)))
        assert rows[0].tolist() == labels.tolist()
    else:
        # 4! / 2! = 12 orders of the first repeat, 4 of the second, each once.
        assert len(rows) == shuffles.assignments(labels, repeat) == 48
    assert len({tuple(row) for row in rows}) == 48
    for row in rows:
        for r in (0, 1):
            assert sorted(row[repeat == r]) == sorted(labels[repeat == r])


def _seen(monkeypatch, trials, fovs, **kwargs):
    """The conditions given to each field by every shuffle, one column per field."""
    seen = []
    inner = tr.relabelled_score

    def spy(found, conditions):
        order = found.data.fovs.iloc[tr.canonical_fields(found.data)]["fov_id"]
        seen.append(pd.Series(conditions, index=order.to_numpy()))
        return inner(found, conditions)

    monkeypatch.setattr(tr, "relabelled_score", spy)
    found = _reference(trials, fovs, method="energy", **kwargs)
    return found, pd.DataFrame(seen)[fovs["fov_id"]]


@pytest.mark.parametrize("n", [12, 5000])
def test_the_reference_keeps_each_repeats_condition_counts(monkeypatch, n):
    fovs = pd.concat([_fovs(3, repeats=("r1",)), _fovs(2, repeats=("r2",))], ignore_index=True)
    found, seen = _seen(monkeypatch, {"a": _trial(fovs)}, fovs, n=n)
    assert found.exact is (n == 5000) and found.assignments == 120
    assert len(seen.drop_duplicates()) > 5
    for repeat, count in (("r1", 3), ("r2", 2)):
        held = seen.loc[:, (fovs["biological_repeat"] == repeat).to_numpy()]
        assert ((held == "drug").sum(axis=1) == count).all()


@pytest.mark.parametrize("n", [40, 5000])
@pytest.mark.parametrize("named", ["technical_repeat", "unit_col", "group_cols"])
def test_wells_never_split(monkeypatch, named, n):
    # Four wells a condition of two fields: whole wells give C(8, 4) = 70 assignments.
    fovs = _fovs(8, wells=lambda c, i: f"{c}{i // 2}")
    well = fovs["fov_id"].map(dict(zip(fovs["fov_id"], fovs["well"], strict=True)))
    kwargs = {}
    if named == "technical_repeat":
        fovs = fovs.rename(columns={"well": "technical_repeat"})
    elif named == "unit_col":
        kwargs["unit_col"] = "well"
    else:
        groups = ["condition", "biological_repeat", "well"]
        kwargs["options"] = TrialScoreOptions(group_cols=groups)
    found, seen = _seen(monkeypatch, {"a": _trial(fovs)}, fovs, n=n, **kwargs)
    assert found.units == 8 and found.assignments == 70 and found.exact is (n == 5000)
    assert found.shuffled == ("technical_repeat" if named == "technical_repeat" else "well")
    assert (seen.T.groupby(well.to_numpy()).nunique() == 1).all().all()
    assert len(seen.drop_duplicates()) > 5


def test_a_well_batch_is_not_an_effect_when_wells_move_whole():
    # Wells far apart, no condition effect: shuffling fields calls it one, wells do not.
    fovs = _fovs(8, wells=lambda c, i: f"{c}{i // 4}", repeats=("r1", "r2", "r3"))
    trials = {k: _trial(fovs, seed=k, by="well", cells=2) for k in range(2)}
    fields = _reference(trials, fovs, n=99, method="energy")
    wells = _reference(trials, fovs, n=300, method="energy", unit_col="well")
    assert wells.exact and wells.assignments == 6**3
    assert fields.p == 1 / 100 and wells.p > 0.05


def test_wells_named_alike_in_two_conditions_stay_two_wells():
    # Well "0" of each condition: under one label they must not become one block of neighbours.
    fovs = _fovs(4, repeats=("r1", "r2"), wells=lambda c, i: f"{c}{i // 2}")
    apart = fovs.rename(columns={"well": "technical_repeat"})
    alike = apart.assign(technical_repeat=apart["technical_repeat"].str[-1])
    objects = _trial(fovs, 1.0)
    first, second = (_reference({"a": objects}, table, n=50) for table in (apart, alike))
    assert first.exact and first.assignments == 36
    assert second.maxima.tolist() == first.maxima.tolist()


def test_only_the_compared_units_are_shuffled(monkeypatch):
    # "other" is in no named pair: its fields keep their condition and add no assignment.
    fovs = _fovs(3, conditions=("ctrl", "drug", "other"))
    found, seen = _seen(
        monkeypatch, {"a": _trial(fovs, 1.0)}, fovs, pairs=[("drug", "ctrl")], control=None
    )
    assert found.assignments == 20 and found.units == 6
    other = (fovs["condition"] == "other").to_numpy()
    assert (seen.loc[:, other] == "other").all().all()


def test_a_shuffle_without_a_score_never_lowers_the_p():
    # The control's wells hold 1 and 2 fields, the drug's one well 3: with "drug" on the
    # one-field well the energy distance has no within-side pair, so the trial has no score.
    fovs = _fovs(3, wells=lambda c, i: "drug0" if c == "drug" else f"ctrl{min(i, 1)}")
    found = _reference({"a": _trial(fovs, 50.0)}, fovs, method="energy", unit_col="well")
    assert found.exact and found.assignments == 3 and np.isnan(found.maxima).sum() == 1
    assert found.share == 2 / 3
    assert "1 shuffles left a trial without a score" in found.limitation


# --- the input -------------------------------------------------------------------------------


def test_the_order_of_the_rows_does_not_change_the_reference():
    fovs = _fovs(5, repeats=("r1", "r2"))
    objects = _trial(fovs, 1.0)
    first = _reference({"a": objects}, fovs, n=20, method="energy")
    mixed = _reference(
        {"a": objects.sample(frac=1.0, random_state=1)}, fovs.iloc[::-1], n=20, method="energy"
    )
    assert mixed.maxima == pytest.approx(first.maxima, rel=1e-9) and mixed.p == first.p
    other = _reference({"a": objects}, fovs, n=20, method="energy", seed=1)
    assert other.maxima.tolist() != first.maxima.tolist()


def test_trials_without_a_score_are_listed_and_take_no_part():
    fovs = _fovs(4)
    good, holed = _trial(fovs, 1.0), _trial(fovs, 9.0, seed=1)
    holed.loc[holed["fov_id"] == "drug-r1-0", "f1"] = np.nan
    found = _reference({"good": good, "holed": holed}, fovs, method="energy")
    assert found.best == "good"
    assert found.trials["status"].tolist() == [SCORED, "not_comparable"]
    assert found.maxima.tolist() == _reference({"g": good}, fovs, method="energy").maxima.tolist()
    # A trial that lost a whole field may score higher on the others: it takes no part (#746).
    lost = _trial(fovs, 9.0, seed=1)
    lost = lost[lost["fov_id"] != "ctrl-r1-2"]
    kept = _reference({"good": good, "lost": lost}, fovs, method="energy")
    assert kept.best == "good" and "ctrl-r1-2" in kept.trials["reason"].iloc[1]
    none = _reference({"holed": holed}, fovs, method="energy")
    assert none.status == NOT_ASSESSED and none.best is None and np.isnan(none.p)
    assert "drug-r1-0" in none.reason and len(none.maxima) == 0


def test_the_scoring_arguments_are_recorded():
    fovs = _fovs(3)
    options = TrialScoreOptions(random_state=4, aggregate="mean")
    found = max_over_trials_reference(
        {"a": _trial(fovs)}, fovs, features=FEATURES, control="ctrl", options=options
    )
    assert found.settings["aggregate"] == "mean" and found.settings["random_state"] == 4
    assert found.settings["n_shuffles"] == tr.N_SHUFFLES
    assert found.settings["min_assignments"] == MIN_ASSIGNMENTS


def test_bad_arguments_raise():
    fovs = _fovs(4, wells=lambda c, i: f"w{i}")
    trials = {"a": _trial(fovs)}
    with pytest.raises(ValueError, match="n_shuffles"):
        _reference(trials, fovs, n=0)
    with pytest.raises(ValueError, match="not features: F1"):
        _reference(trials, fovs, weights={"F1": 3.0})
    with pytest.raises(TypeError, match="metod"):
        _reference(trials, fovs, metod="energy")
    with pytest.raises(ValueError, match="random_state"):
        _reference(trials, fovs, seed=-1)
    with pytest.raises(ValueError, match="at least one trial"):
        _reference({}, fovs)
    with pytest.raises(ValueError, match="not a column"):
        _reference(trials, fovs, unit_col="plate")
    with pytest.raises(ValueError, match="several conditions"):
        _reference(trials, fovs, unit_col="well")
    named = fovs.assign(well=fovs["condition"] + fovs["well"], technical_repeat="t1")
    with pytest.raises(ValueError, match="splits technical repeat"):
        _reference(trials, named, unit_col="well")
    named.loc[0, "well"] = None
    with pytest.raises(ValueError, match="is empty"):
        _reference(trials, named.drop(columns="technical_repeat"), unit_col="well")


# --- the refactor changed no result --------------------------------------------------------------


def _shuffle_test_before(means, side, repeat, permutations, rng):
    """``whole_table.shuffle_test`` as it was before its shuffles moved to ``_label_shuffles``."""
    labels = np.tile(side.astype(float), (permutations + 1, 1))
    for value in np.unique(repeat):
        mine = np.flatnonzero(repeat == value)
        labels[1:, mine] = rng.permuted(labels[1:, mine], axis=1)
    weights = labels / side.sum() - (1 - labels) / (len(side) - side.sum())
    distances = np.linalg.norm(weights @ means, axis=1)
    extreme = int((distances[1:] >= distances[0] - 1e-12 * max(distances[0], 1.0)).sum())
    return float(distances[0]), (extreme + 1) / (permutations + 1)


@pytest.mark.parametrize("seed", range(5))
def test_the_whole_table_shuffle_test_is_unchanged(seed):
    rng = np.random.default_rng(seed)
    repeat = np.repeat(["r1", "r2", "r3"], 8)
    side = np.tile([1, 1, 1, 0, 0, 0, 0, 0], 3)
    means = rng.normal(size=(24, 6)) + 0.3 * side[:, None]
    now = shuffle_test(means, side, repeat, 299, np.random.default_rng(seed))
    assert now == _shuffle_test_before(means, side, repeat, 299, np.random.default_rng(seed))


def test_the_scores_and_the_whole_table_test_give_their_values_from_before():
    # Computed on main before the refactor (e4e25601).
    fovs = _fovs(4, repeats=("r1", "r2", "r3"), conditions=("ctrl", "drug", "other"))
    objects, pairs = _trial(fovs, 1.0, seed=7), [("drug", "ctrl")]
    before = {
        "neighbour": 0.3109375,
        "energy": 2.346868272426597,
        "whole_table": 1.9172341080435042,
    }
    for method, score in before.items():
        found = score_parameter_trial(objects, fovs, features=FEATURES, method=method, pairs=pairs)
        assert found.score == pytest.approx(score, rel=1e-12)
    row = whole_table_tests(objects, fovs, tables={"x": FEATURES}, pairs=pairs).tests.iloc[0]
    assert row["distance"] == pytest.approx(1.9282136632785447, rel=1e-12)
    assert row["p_shuffle"] == 1 / 1000


# --- what the reference cannot say -----------------------------------------------------------

SEVERAL = "does not say that the worst pair, or every pair, differs"
NAME_THE_WELLS = "if fields share a well, name it"
OUT_OF_REACH = "the smallest p they can give"


def test_ties_count_within_the_allowance_and_not_beyond_it():
    # 1e-12, absolute up to 1 and relative above.
    assert shuffles.count_at_least(np.array([1.0, 1 - 5e-13, 1 - 5e-12]), 1.0) == 2
    assert shuffles.count_at_least(np.array([1e6 - 5e-7, 1e6 - 5e-6]), 1e6) == 1


def test_more_than_two_conditions_say_what_the_p_is_against():
    fovs = _fovs(4, repeats=("r1", "r2"), conditions=("ctrl", "drug", "null"))
    trials = {"a": _trial(fovs, 50.0)}
    several = _reference(trials, fovs, n=39, method="energy")
    assert "3 conditions compared" in several.limitation and SEVERAL in several.limitation
    # Only the compared conditions count: one named pair of the three is one question.
    one = _reference(trials, fovs, n=39, method="energy", control=None, pairs=[("drug", "ctrl")])
    assert SEVERAL not in one.limitation


def test_shuffled_fields_always_say_to_name_their_wells():
    # Said with and without a ``well`` column: undeclared wells cannot be told from the tables.
    fovs = _fovs(6, repeats=("r1", "r2"), wells=lambda c, i: f"{c}{i // 2}")
    trials = {"a": _trial(fovs, 1.0)}
    for table in (fovs, fovs.drop(columns="well")):
        apart = _reference(trials, table, n=39, method="energy")
        assert apart.shuffled == "field" and NAME_THE_WELLS in apart.limitation
    whole = _reference(trials, fovs, n=39, unit_col="well", method="energy")
    repeats = fovs.rename(columns={"well": "technical_repeat"})
    named = _reference(trials, repeats, n=39, method="energy")
    assert (whole.shuffled, named.shuffled) == ("well", "technical_repeat")
    assert whole.limitation == named.limitation == ""


@pytest.mark.parametrize("n", [64, 40])  # enumerated, drawn
def test_assignments_that_all_score_alike_say_no_low_p_is_possible(n):
    # One well a side in 6 repeats: swapping a repeat's two wells leaves its score unchanged.
    fovs = _fovs(3, repeats=[f"r{i}" for i in range(6)], wells=lambda c, i: c)
    found = _reference({"a": _trial(fovs, 50.0)}, fovs, n=n, unit_col="well", method="energy")
    assert found.exact == (n == 64) and found.assignments == 64 >= MIN_ASSIGNMENTS
    assert found.p == 1.0 and f"{OUT_OF_REACH} is 1," in found.limitation


@pytest.mark.parametrize(("n", "few"), [(18, True), (19, False)])
def test_too_few_shuffles_are_said_to_be_the_cause(n, few):
    """18 random shuffles give no p below 1/19, however the assignments score."""
    fovs = _fovs(6, wells=lambda c, i: f"{c}{i}")
    found = _reference({"a": _trial(fovs, 50.0)}, fovs, n=n, unit_col="well", method="energy")
    assert not found.exact and found.assignments >= MIN_ASSIGNMENTS
    assert ("too few shuffles: raise n_shuffles" in found.limitation) == few
    assert OUT_OF_REACH not in found.limitation


def test_the_smallest_p_counts_the_shuffles_without_a_score():
    maxima = np.array([3.0, 1.0, np.nan, 2.0])
    assert tr._smallest_p(maxima, 1.0, exact=True) == 2 / 4
    assert tr._smallest_p(maxima, 4.0, exact=False) == 2 / 5
