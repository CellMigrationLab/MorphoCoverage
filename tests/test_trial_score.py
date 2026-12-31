"""The parameter-search trial scores (``sampling_unit.trial_score``) on small synthetic
tables with known answers."""

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit import trial_score as ts
from morphocoverage.sampling_unit._trial_methods import both_together
from morphocoverage.sampling_unit.trial_score import (
    SINGLE_REPEAT,
    TrialScoreOptions,
    score_parameter_trial,
)
from morphocoverage.statistics import cohen_d

FEATURES = ["f1", "f2", "f3"]
METHODS = ["neighbour", "neighbour_all", "energy", "whole_table", "distance", "both"]


def _tables(shifts, repeats=("r1", "r2", "r3"), fields=4, cells=12, seed=0, batch=None):
    """Conditions shifted by ``shifts[condition]`` in every feature; ``repeats`` per
    condition (a dict) or shared; ``batch(condition, repeat)`` names a field's batch."""
    rng = np.random.default_rng(seed)
    objects, fovs = [], []
    for condition, shift in shifts.items():
        held = repeats[condition] if isinstance(repeats, dict) else repeats
        for repeat in held:
            offset = rng.normal(0, 0.3)  # a repeat's batch shift, shared by its conditions
            for f in range(fields):
                fov = f"{condition}-{repeat}-{f}"
                row = {
                    "fov_id": fov,
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                }
                if batch is not None:
                    row["batch"] = batch(condition, repeat)
                fovs.append(row)
                values = rng.normal(shift + offset, 1.0, size=(cells, len(FEATURES)))
                frame = pd.DataFrame(values, columns=FEATURES)
                frame.insert(0, "fov_id", fov)
                objects.append(frame)
    return pd.concat(objects, ignore_index=True), pd.DataFrame(fovs)


def _score(objects, fovs, **kwargs):
    kwargs.setdefault("features", FEATURES)
    return score_parameter_trial(objects, fovs, **kwargs)


@pytest.mark.parametrize("method", METHODS)
def test_separated_conditions_score_higher_than_overlapping(method):
    apart = _score(*_tables({"ctrl": 0.0, "drug": 2.0}), method=method, control="ctrl")
    close = _score(*_tables({"ctrl": 0.0, "drug": 0.0}), method=method, control="ctrl")
    assert apart.status == close.status == ts.SCORED
    assert apart.score > close.score
    assert apart.limitation == ""


def test_neighbour_known_values():
    # Far apart: every neighbour shares the condition (lift 1); identical: about chance (0).
    apart = _score(*_tables({"ctrl": 0.0, "drug": 50.0}), control="ctrl")
    same = _score(*_tables({"ctrl": 0.0, "drug": 0.0}), control="ctrl")
    assert apart.score == pytest.approx(1.0)
    assert abs(same.score) < 0.2
    assert len(apart.repeats) == 3 and apart.settings["design"] == "control"


@pytest.mark.parametrize("method", METHODS)
def test_row_order_does_not_change_the_score(method):
    objects, fovs = _tables({"ctrl": 0.0, "drug": 1.0})
    first = _score(objects, fovs, method=method, control="ctrl")
    shuffled = objects.sample(frac=1.0, random_state=3).reset_index(drop=True)
    second = _score(shuffled, fovs.iloc[::-1].reset_index(drop=True), method=method, control="ctrl")
    assert second.score == pytest.approx(first.score, rel=1e-9)


def test_small_max_points_is_order_invariant():
    objects, fovs = _tables({"ctrl": 0.0, "drug": 1.0})
    options = TrialScoreOptions(max_points=40)
    first = _score(objects, fovs, control="ctrl", options=options)
    shuffled = objects.sample(frac=1.0, random_state=5).reset_index(drop=True)
    assert _score(shuffled, fovs, control="ctrl", options=options).score == first.score


def test_all_pairs_without_control_lists_unpaired_pairs():
    repeats = {"a": ("r1", "r2"), "b": ("r1", "r2"), "c": ("r3", "r4")}
    found = _score(*_tables({"a": 0.0, "b": 3.0, "c": 6.0}, repeats=repeats))
    assert found.settings["design"] == "all_pairs"
    status = found.pairs.set_index(["condition", "reference"])["status"]
    assert status[("a", "b")] == ts.SCORED
    assert status[("a", "c")] == status[("b", "c")] == ts.NOT_PAIRED
    assert found.status == ts.SCORED
    assert found.score == found.pairs.loc[found.pairs["status"] == ts.SCORED, "score"].min()
    assert found.limitation == "not scored, no shared biological repeat: a vs c and b vs c"


def test_unpaired_control_falls_back_to_all_pairs():
    repeats = {"ctrl": ("r1", "r2"), "a": ("r3", "r4"), "b": ("r3", "r4")}
    found = _score(*_tables({"ctrl": 0.0, "a": 0.0, "b": 4.0}, repeats=repeats), control="ctrl")
    assert found.settings["design"] == "all_pairs"
    scored = found.pairs[found.pairs["status"] == ts.SCORED]
    assert [tuple(p) for p in scored[["condition", "reference"]].to_numpy()] == [("a", "b")]


def test_aggregate_worst_and_mean():
    tables = _tables({"ctrl": 0.0, "near": 0.5, "far": 4.0})
    worst = _score(*tables, control="ctrl")
    mean = _score(*tables, control="ctrl", options=TrialScoreOptions(aggregate="mean"))
    assert worst.score == worst.pairs["score"].min()
    assert mean.score == pytest.approx(mean.pairs["score"].mean())
    assert worst.score < mean.score


@pytest.mark.parametrize("method", ["neighbour", "energy"])
def test_single_repeat_is_scored_with_the_limitation(method):
    found = _score(
        *_tables({"ctrl": 0.0, "drug": 2.0}, repeats=("r1",)), method=method, control="ctrl"
    )
    assert found.status == ts.SCORED and np.isfinite(found.score)
    assert found.limitation == SINGLE_REPEAT
    assert found.pairs["repeats"].tolist() == [1]


def test_whole_table_single_repeat_is_not_assessed():
    found = _score(
        *_tables({"ctrl": 0.0, "drug": 2.0}, repeats=("r1",)), method="whole_table", control="ctrl"
    )
    assert found.status == ts.NOT_ASSESSED and np.isnan(found.score)
    assert "two shared repeats" in found.reason


def test_no_shared_repeat_is_not_assessed():
    repeats = {"ctrl": ("r1", "r2"), "drug": ("r3", "r4")}
    found = _score(*_tables({"ctrl": 0.0, "drug": 2.0}, repeats=repeats), control="ctrl")
    assert found.status == ts.NOT_ASSESSED and np.isnan(found.score)
    assert "shares a biological repeat" in found.reason
    explicit = _score(
        *_tables({"ctrl": 0.0, "drug": 2.0}, repeats=repeats), pairs=[("drug", "ctrl")]
    )
    assert explicit.status == ts.NOT_ASSESSED
    assert explicit.pairs["status"].tolist() == [ts.NOT_ASSESSED]


def test_batch_flag_reports_without_penalising():
    def split(condition, repeat):
        return f"{condition}-day" if repeat == "r1" else "day"

    plain = _score(*_tables({"ctrl": 0.0, "drug": 2.0}), control="ctrl")
    same = _score(*_tables({"ctrl": 0.0, "drug": 2.0}, batch=lambda c, r: r), control="ctrl")
    apart = _score(*_tables({"ctrl": 0.0, "drug": 2.0}, batch=split), control="ctrl")
    assert not plain.batch_flag and not same.batch_flag
    assert plain.pairs["batch"].tolist() == [ts.BATCH_NOT_CHECKED]
    assert same.pairs["batch"].tolist() == [ts.BATCH_NONE]
    assert apart.batch_flag and apart.pairs["batch"].tolist() == ["split in r1"]
    assert apart.score == plain.score == same.score


def test_degenerate_inputs_have_a_stated_status():
    objects, fovs = _tables({"ctrl": 0.0, "drug": 2.0})
    absent = _score(objects, fovs, features=[*FEATURES, "missing"], control="ctrl")
    assert absent.status == ts.NOT_COMPARABLE and "missing" in absent.reason
    holed = objects.copy()
    holed.loc[holed["fov_id"] == "drug-r2-1", "f2"] = np.nan
    lost = _score(holed, fovs, control="ctrl")
    assert lost.status == ts.NOT_COMPARABLE and "drug-r2-1" in lost.reason
    flat = objects.assign(f1=1.0, f2=2.0, f3=3.0)
    constant = _score(flat, fovs, control="ctrl")
    assert constant.status == ts.NOT_ASSESSED and np.isnan(constant.score)


@pytest.mark.parametrize("method", METHODS)
def test_a_field_without_any_row_is_not_comparable(method):
    # Dropped silently, the lost field changed the score, and could raise it (#746).
    objects, fovs = _tables({"ctrl": 0.0, "drug": 2.0})
    assert _score(objects, fovs, method=method, control="ctrl").status == ts.SCORED
    gone = ["ctrl-r3-0", "drug-r2-1"]
    lost = _score(objects[~objects["fov_id"].isin(gone)], fovs, method=method, control="ctrl")
    assert lost.status == ts.NOT_COMPARABLE and np.isnan(lost.score)
    assert lost.reason.startswith("2 fields") and all(name in lost.reason for name in gone)


def test_a_condition_without_any_row_is_not_comparable():
    objects, fovs = _tables({"ctrl": 0.0, "drug": 2.0}, fields=2)
    for kept in (objects[objects["fov_id"].str.startswith("drug")], objects.iloc[:0]):
        lost = _score(kept, fovs, control="ctrl")
        assert lost.status == ts.NOT_COMPARABLE and "ctrl-r1-0" in lost.reason


def test_a_field_without_rows_counts_outside_the_compared_pairs():
    objects, fovs = _tables({"ctrl": 0.0, "drug": 2.0, "other": 1.0})
    lost = _score(objects[objects["fov_id"] != "other-r1-0"], fovs, pairs=[("drug", "ctrl")])
    assert lost.status == ts.NOT_COMPARABLE and "other-r1-0" in lost.reason


def test_weights_change_a_and_not_c():
    objects, fovs = _tables({"ctrl": 0.0, "drug": 1.0})
    objects["f1"] += np.where(objects["fov_id"].str.startswith("drug"), 3.0, 0.0)
    weights = {"f1": 0.0, "f2": 1.0, "f3": 1.0}
    for method, changes in (("neighbour", True), ("whole_table", False)):
        plain = _score(objects, fovs, method=method, control="ctrl")
        weighted = _score(objects, fovs, method=method, control="ctrl", weights=weights)
        assert (weighted.score != plain.score) is changes


def test_two_conditions_alike_lower_the_neighbours_among_all_conditions():
    tables = _tables({"ctrl": 0.0, "drug": 6.0, "same": 6.0, "other": -6.0})
    against = _score(*tables, control="ctrl", options=TrialScoreOptions(aggregate="mean"))
    assert against.score == pytest.approx(1.0)  # each differs from the control
    found = _score(*tables, method="neighbour_all", control="ctrl")
    own = found.pairs.set_index("condition")["score"]
    assert list(own.index) == ["drug", "ctrl", "same", "other"]
    assert own["ctrl"] == own["other"] == pytest.approx(1.0)
    assert own["drug"] < 0.7 and own["same"] < 0.7
    assert set(found.pairs["reference"]) == {""} and found.score == own.min()


def test_both_together_is_made_from_the_two_other_scores():
    tables = _tables({"ctrl": 0.0, "same": 0.0, "drug": 3.0})
    read = {m: _score(*tables, method=m) for m in ("neighbour_all", "distance", "both")}
    itself = read["neighbour_all"].pairs.set_index("condition")["score"]
    apart = read["distance"].pairs["score"]
    for row, distance in zip(read["both"].pairs.itertuples(), apart, strict=True):
        own = max((itself[row.condition] + itself[row.reference]) / 2, 0)
        assert abs(row.score) == pytest.approx(np.log2(1 + abs(own * distance)))
        assert row.score * distance >= 0
    pairs = read["both"].pairs.set_index(["condition", "reference"])["score"]
    alike = [k for k in pairs.index if "drug" not in k]
    assert abs(pairs[alike].item()) < pairs.drop(alike).min() / 2


def test_both_together_is_0_below_chance_and_negative_when_the_repeats_disagree():
    own = pd.DataFrame({"condition": list("abc"), "score": [-0.4, 0.2, 0.6]})
    apart = pd.DataFrame(
        [("a", "b", 5.0), ("b", "c", 5.0), ("b", "c", -5.0)],
        columns=["condition", "reference", "score"],
    )
    assert both_together(own, apart)["score"].tolist() == pytest.approx(
        [0.0, np.log2(3), -np.log2(3)]
    )


def test_the_distance_keeps_rising_when_every_neighbour_is_alike():
    def scored(shift, method, columns=1):
        objects, fovs = _tables({"ctrl": 0.0, "drug": shift}, fields=8)
        copies = {f"{f}_{i}": objects[f] for f in FEATURES for i in range(columns)}
        names = list(copies)
        objects = objects[["fov_id"]].assign(**copies)
        return _score(objects, fovs, features=names, method=method, control="ctrl").score

    assert scored(10.0, "neighbour") == scored(20.0, "neighbour") == pytest.approx(1.0)
    assert scored(20.0, "distance") == pytest.approx(2 * scored(10.0, "distance"), rel=0.05)
    assert abs(scored(0.0, "distance")) < 1.5  # no shift in common: about 0
    # More columns saying the same do not make the conditions further apart.
    assert scored(10.0, "distance", columns=20) == pytest.approx(scored(10.0, "distance"))


def test_the_distance_is_cohens_d_along_the_direction_of_the_other_repeats():
    objects, fovs = _tables({"ctrl": 0.0, "drug": 2.0})
    found = _score(objects, fovs, features=["f1"], method="distance", control="ctrl")
    means = objects.merge(fovs).groupby(["biological_repeat", "condition", "fov_id"])["f1"].mean()
    expected = [
        cohen_d(means[r, "drug"].to_numpy(), means[r, "ctrl"].to_numpy())
        for r in ("r1", "r2", "r3")
    ]
    assert found.repeats["value"].tolist() == pytest.approx(expected)
    assert found.score == pytest.approx(np.median(expected))


def test_the_distance_needs_two_repeats():
    alone = _tables({"ctrl": 0.0, "drug": 2.0}, repeats=("r1",))
    found = _score(*alone, method="distance", control="ctrl")
    assert found.status == ts.NOT_ASSESSED and np.isnan(found.score) and "repeats" in found.reason


def test_bad_arguments_raise():
    objects, fovs = _tables({"ctrl": 0.0, "drug": 2.0})
    with pytest.raises(ValueError, match="method"):
        _score(objects, fovs, method="dino")
    with pytest.raises(ValueError, match="aggregate"):
        _score(objects, fovs, options=TrialScoreOptions(aggregate="median"))
    with pytest.raises(ValueError, match="not in the trial"):
        _score(objects, fovs, control="placebo")


def test_neighbour_weighs_fields_equally():
    # Unequal cells per field: the score is the mean over fields of each field's mean share
    # and chance, not the mean over cells (cells are not pseudo-replicates).
    from morphocoverage.embedding import robust_scale
    from morphocoverage.separation import _scores, lift

    rng = np.random.default_rng(1)
    sizes = {"ctrl": [3, 40, 5, 30], "drug": [25, 4, 50, 6]}
    objects, fovs = [], []
    for condition, counts in sizes.items():
        for f, n in enumerate(counts):
            fov = f"{condition}-{f}"
            fovs.append(
                {
                    "fov_id": fov,
                    "condition": condition,
                    "biological_repeat": "r1",
                    "repeat_group": "r1",
                }
            )
            mean = (0.8 if condition == "drug" else 0.0) + 0.6 * f
            frame = pd.DataFrame(rng.normal(mean, 1.0, (n, len(FEATURES))), columns=FEATURES)
            objects.append(frame.assign(fov_id=fov))
    objects, fovs = pd.concat(objects, ignore_index=True), pd.DataFrame(fovs)
    values = objects[FEATURES].to_numpy()
    centre, scale = robust_scale(values)
    labels = objects["fov_id"].str.split("-").str[0].to_numpy()
    fields = objects["fov_id"].to_numpy()
    shares, chance, _ = _scores((values - centre) / scale, labels, fields, 10)
    by_field = pd.DataFrame({"s": shares, "c": chance}).groupby(fields).mean().mean()
    expected = lift(by_field["s"], by_field["c"])
    assert abs(expected - lift(shares.mean(), chance.mean())) > 0.02  # the test can tell them apart
    found = _score(objects, fovs, control="ctrl")
    assert found.score == pytest.approx(expected, rel=1e-9)


def test_energy_needs_two_fields_a_side():
    found = _score(*_tables({"ctrl": 0.0, "drug": 2.0}, fields=1), method="energy", control="ctrl")
    assert found.status == ts.NOT_ASSESSED and np.isnan(found.score)
    assert "too few fields" in found.reason
    two = _score(*_tables({"ctrl": 0.0, "drug": 2.0}, fields=2), method="energy", control="ctrl")
    assert two.status == ts.SCORED


@pytest.mark.parametrize("control", [None, "ctrl"])
def test_one_condition_is_not_assessed(control):
    found = _score(*_tables({"ctrl": 0.0}), control=control)
    assert found.status == ts.NOT_ASSESSED and np.isnan(found.score)
    assert not found.batch_flag and found.pairs.empty


@pytest.mark.parametrize("aggregate", ts.AGGREGATES)
def test_a_repeat_left_out_of_the_median_is_named(aggregate):
    """Energy needs two fields a side: a repeat with one was dropped without a word, and the
    score moved to the median of the others."""
    objects, fovs = _tables({"ctrl": 0.0, "drug": 1.0})
    one = ~fovs["fov_id"].isin(["drug-r1-1", "drug-r1-2", "drug-r1-3"])
    fovs = fovs[one]
    objects = objects[objects["fov_id"].isin(fovs["fov_id"])]
    options = TrialScoreOptions(aggregate=aggregate)
    found = _score(objects, fovs, method="energy", control="ctrl", options=options)
    values = found.repeats.set_index("repeat")["value"]
    assert np.isnan(values["r1"])
    assert found.status == ts.SCORED
    kept = values[["r2", "r3"]].median()
    assert found.score == pytest.approx(kept)
    assert found.limitation == f"drug vs ctrl: {ts.NOT_SCORED} r1"
    assert found.pairs["reason"].item() == f"{ts.NOT_SCORED} r1"


@pytest.mark.parametrize(
    "settings",
    [
        {"k": 0},
        {"k": -3},
        {"k": 2.5},
        {"k": True},
        {"max_points": 1},
        {"max_points": -5},
        {"random_state": -1},
        {"batch_col": ""},
    ],
    ids=str,
)
def test_an_option_that_cannot_be_used_is_refused(settings):
    with pytest.raises((ValueError, TypeError), match=next(iter(settings))):
        TrialScoreOptions(**settings)


@pytest.mark.parametrize(
    ("weights", "said"),
    [
        ({"F1": 3.0}, "not features: F1"),
        ({"f1": -1.0}, "at least 0: f1"),
        ({"f1": np.nan}, "at least 0: f1"),
        ({"f1": np.inf}, "at least 0: f1"),
        ({"f1": "2"}, "at least 0: f1"),
        (dict.fromkeys(FEATURES, 0.0), "above 0"),
    ],
)
def test_a_weight_that_cannot_be_used_is_refused(weights, said):
    with pytest.raises(ValueError, match=said):
        _score(*_tables({"ctrl": 0.0, "drug": 1.0}), control="ctrl", weights=weights)


def test_a_weight_of_0_leaves_its_feature_out_and_the_others_at_1():
    tables = _tables({"ctrl": 0.0, "drug": 1.0})
    found = _score(*tables, control="ctrl", weights={"f1": 0.0})
    assert found.status == ts.SCORED
    assert found.score == _score(*tables, control="ctrl", features=["f2", "f3"]).score


@pytest.mark.parametrize(
    ("pairs", "said"),
    [
        ([], "at least one pair"),
        ([("drug", "drug")], "two different conditions"),
        ([("drug", "ctrl"), ("ctrl", "drug")], "more than once"),
    ],
)
def test_pairs_that_compare_nothing_are_refused(pairs, said):
    with pytest.raises(ValueError, match=said):
        _score(*_tables({"ctrl": 0.0, "drug": 1.0}), pairs=pairs)


def test_a_capped_score_without_a_control_ignores_the_row_order():
    """The pair's name seeds the draw: (drug, ctrl) and (ctrl, drug) drew other observations."""
    objects, fovs = _tables({"ctrl": 0.0, "drug": 0.5}, cells=30)
    options = TrialScoreOptions(max_points=40)
    first = _score(objects, fovs, options=options)
    second = _score(objects.iloc[::-1], fovs.iloc[::-1], options=options)
    assert first.settings["design"] == "all_pairs"
    assert second.score == first.score
    key = ["condition", "reference", "repeat"]
    pd.testing.assert_frame_equal(
        second.repeats.sort_values(key, ignore_index=True),
        first.repeats.sort_values(key, ignore_index=True),
    )


@pytest.mark.parametrize("missing", [np.nan, None, pd.NA, " "], ids=repr)
def test_a_batch_never_recorded_is_not_assessed(missing):
    """A column of ``None`` read as clean, and one of ``NaN`` as split in every repeat."""
    objects, fovs = _tables({"ctrl": 0.0, "drug": 1.0})
    found = _score(objects, fovs.assign(batch=missing), control="ctrl")
    assert found.pairs["batch"].item() == f"{ts.BATCH_NOT_ASSESSED} in r1, r2 and r3"
    assert not found.batch_flag


def test_a_batch_recorded_in_part_says_which_repeats_it_covers():
    def batch(condition, repeat):
        if repeat == "r1":
            return condition  # split
        return None if (condition, repeat) == ("drug", "r2") else "b1"

    found = _score(*_tables({"ctrl": 0.0, "drug": 1.0}, batch=batch), control="ctrl")
    assert found.pairs["batch"].item() == f"split in r1; {ts.BATCH_NOT_ASSESSED} in r2"
    assert found.batch_flag
