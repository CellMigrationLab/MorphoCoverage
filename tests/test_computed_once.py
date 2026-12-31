"""Math computed once (owner-approved clean-up): each quantity below has one home, and the
callers that had their own copy read it from there, with the values they gave before
(or, where a copy differed, the canonical value, said in the CHANGELOG)."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from morphocoverage import RareTarget, statistics
from morphocoverage._robust_sd import MAD_TO_SD, NOVELTY, robust_sd, robust_sd_fallback
from morphocoverage.normalize import control_mean_refusal
from morphocoverage.sampling_unit import (
    _cell_chance,
    _reach,
    _units,
    condition_contrast,
    contrast_repeats,
    whole_table,
)
from morphocoverage.sampling_unit.contrast_across import MASTER_RAW, _effects
from morphocoverage.sampling_unit.contrast_cells import normalised
from morphocoverage.transforms import RobustStandardize
from morphocoverage.workflows import Setup, _enough_features, report
from morphocoverage.workflows._label_control import label_control


def _old_effects(kind, sides, log=None):
    """``contrast_across._effects`` as it was written before it read ``repeat_values``."""
    means = np.array(sides, dtype=float)
    positive = means.size > 0 and bool((means > 0).all()) if log is None else log
    if kind == MASTER_RAW and positive:
        effects = np.log(means[0] / means[1])
        return "normalised", effects, float(np.exp(effects.mean()))
    if kind == MASTER_RAW:
        return "raw", means[0] - means[1], np.nan
    if positive:
        effects = np.log(means[0] / means[1]) - np.log(means[2] / means[3])
        return "normalised", effects, float(np.exp(effects.mean()))
    return "raw", (means[0] - means[1]) - (means[2] - means[3]), np.nan


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("kind", [MASTER_RAW, "across_normalised"])
@pytest.mark.parametrize("log", [None, False, True])
def test_the_across_rows_read_the_canonical_log_ratios_with_identical_numbers(seed, kind, log):
    rng = np.random.default_rng(seed)
    sides = [rng.uniform(0.2, 3.0, 5) - (0.0 if seed % 2 else 1.0) for _ in range(4)]
    sides = sides[:2] if kind == MASTER_RAW else sides
    if log is True and not (np.array(sides) > 0).all():
        return
    found, expected = _effects(kind, sides, log), _old_effects(kind, sides, log)
    assert found[0] == expected[0]
    np.testing.assert_array_equal(found[1], expected[1])
    assert found[2] == expected[2] or (np.isnan(found[2]) and np.isnan(expected[2]))


# Values given by ``_effects`` at 0.2.0 (3173588) on means with a missing one (ChatGPT review bj):
# a missing mean keeps the raw scale when the scale is read from the means (``log=None``).
_ACROSS = "across_normalised"
_MISSING_MEAN_AT_0_2_0 = [
    (MASTER_RAW, [[2.0, np.nan], [1.0, 1.0]], "raw", [1.0, np.nan]),
    (_ACROSS, [[2.0, np.nan], [1.0, 1.0], [3.0, 3.0], [1.5, 1.5]], "raw", [-0.5, np.nan]),
    (_ACROSS, [[2.0, 4.0], [1.0, 1.0], [3.0, 3.0], [1.5, np.nan]], "raw", [-0.5, np.nan]),
]


@pytest.mark.parametrize(("kind", "sides", "values", "effects"), _MISSING_MEAN_AT_0_2_0)
def test_a_missing_mean_keeps_the_raw_scale_as_at_0_2_0(kind, sides, values, effects):
    """``statistics.log_scale`` sets missing values aside, so reading the scale through it
    would turn ``[2, NaN]`` against ``[1, 1]`` into the log ratios ``[log 2, NaN]``; the
    0.2.0 rule, every mean positive with NaN not positive, gives the raw differences."""
    found = _effects(kind, sides)
    assert found[0] == values == _old_effects(kind, sides)[0]
    np.testing.assert_array_equal(found[1], effects)
    assert np.isnan(found[2])


def test_a_missing_repeat_mean_never_reaches_the_effects():
    """The public route (``_row``, behind ``across_rows`` and ``across_features``) compares
    only the repeats whose every side has a finite mean, so ``_effects`` sees no NaN there."""
    from morphocoverage.sampling_unit.contrast_across import _row

    entry = {
        "kind": MASTER_RAW,
        "condition": "a",
        "reference": "m",
        "condition_control": None,
        "reference_control": None,
        "family": "f",
        "label": "a vs m (raw)",
    }
    means = {("a", "R1"): 2.0, ("a", "R2"): np.nan, ("a", "R3"): 3.0, ("a", "R4"): 4.0}
    means |= {("m", r): 1.0 for r in ("R1", "R2", "R3", "R4")}
    row = _row(entry, means, ["R1", "R2", "R3", "R4"], 0)
    assert row["held"] == ["R1", "R3", "R4"]
    assert row["values"] == "normalised"
    np.testing.assert_allclose(row["effects"], np.log([2.0, 3.0, 4.0]))


def test_the_label_check_separation_is_cohen_d_with_unequal_groups():
    """The separating features are ``statistics.cohen_d`` (the pooled variance weighted by
    ``n - 1``), not the plain average of the two variances: 10% of the cells labelled, with
    twice the spread of the others, the two differ."""
    rng = np.random.default_rng(5)
    rows = []
    for field in range(12):
        for _ in range(40):
            label = bool(rng.random() < 0.1)
            rows.append(
                {
                    "biological_repeat": "R1",
                    "image_file": f"f{field}",
                    "area": rng.normal(12 if label else 10, 4 if label else 2),
                    "ecc": rng.normal(0.5, 0.05),
                    "lab": label,
                }
            )
    objects = pd.DataFrame(rows)
    fovs = objects[["biological_repeat", "image_file"]].drop_duplicates()
    rare = RareTarget(
        object_prevalence=0.1, detection_probability=0.95, min_fov_occurrences=1, phenotype="p"
    )
    setup = Setup(
        readout="area",
        features=("area", "ecc"),
        rare=rare,
        rare_label="lab",
        observation_unit="cell",
    )
    check = label_control(objects, fovs, setup)
    labelled = objects["lab"].to_numpy()
    for feature in ("area", "ecc"):
        inside = objects.loc[labelled, feature].to_numpy()
        outside = objects.loc[~labelled, feature].to_numpy()
        assert check.separation[feature] == pytest.approx(statistics.cohen_d(inside, outside))
    inside, outside = objects.loc[labelled, "area"], objects.loc[~labelled, "area"]
    averaged = (inside.mean() - outside.mean()) / np.sqrt((inside.var() + outside.var()) / 2)
    assert abs(check.separation["area"] - averaged) > 0.05


def test_the_cell_level_normalisation_refuses_the_control_means_normalize_refuses():
    values = {"R1": np.array([1.0, 2.0]), "R2": np.array([3.0, 4.0])}
    good = {"R1": np.array([2.0, 2.0]), "R2": np.array([1.0, 3.0])}
    assert normalised(values, good)["R2"] == pytest.approx([1.5, 2.0])
    # A positive mean that is rounding noise of zero (before: accepted, as it is > 0).
    noise = {"R1": np.array([2.0, 2.0]), "R2": np.array([-0.3, 0.1, 0.2 + 1e-16])}
    assert np.mean(noise["R2"]) > 0
    assert control_mean_refusal(float(np.mean(noise["R2"])), noise["R2"]) == "zero"
    assert normalised(values, noise) is None
    for refused in (np.array([-1.0, -2.0]), np.array([np.nan, 1.0]), np.array([0.0, 0.0])):
        assert normalised(values, {"R1": good["R1"], "R2": refused}) is None
    assert control_mean_refusal(-1.5, np.array([-1.0, -2.0])) == "negative (-1.5)"
    assert control_mean_refusal(np.nan, np.array([np.nan])) == "undefined"


def test_the_novelty_transform_reads_its_scale_from_robust_sd():
    rng = np.random.default_rng(2)
    matrix = rng.normal(5, 1, (40, 3))
    matrix[:30, 1] = 2.0  # MAD 0: scaled by its SD
    state, _ = RobustStandardize().fit_matrix(matrix, ("a", "b", "c"))
    np.testing.assert_array_equal(state["scale"], robust_sd(matrix, NOVELTY))
    median = np.median(matrix, axis=0)
    mad = MAD_TO_SD * np.median(np.abs(matrix - median), axis=0)
    sd = matrix.std(axis=0, ddof=1)
    old = np.where(mad <= 1e-7 * np.maximum(np.abs(median), sd), sd, mad)
    np.testing.assert_array_equal(state["scale"], old)
    assert state["sd_scaled"] == ["b"]
    assert list(robust_sd_fallback(matrix, NOVELTY)[1]) == [False, True, False]


def test_one_home_for_the_shared_numbers():
    assert whole_table.MIN_REPEATS is contrast_repeats.MIN_REPEATS
    from morphocoverage import plots_pairwise
    from morphocoverage.workflows import _html_heatmap

    for name in ("D_CAP", "LOWER", "HIGHER", "MIDDLE"):
        assert getattr(_html_heatmap, name) is getattr(plots_pairwise, name)
    assert inspect.signature(_reach.reachable).parameters["alpha"].default is statistics.ALPHA
    assert not hasattr(statistics, "effective_sd_upper_bound_factor")
    assert "effective_sd_upper_bound_factor" not in statistics.__all__


def test_one_sign_flip_floor_and_one_cluster_size():
    assert [whole_table.sign_floor(n) for n in (1, 3, 5)] == [1.0, 0.25, 0.0625]
    assert np.isnan(whole_table.sign_floor(0))
    assert [contrast_repeats.sign_flip_floor(m) for m in (0, 1, 3, 5)] == [1.0, 1.0, 0.25, 0.0625]
    for sizes in ([30, 30, 30], [120, 30, 30], [7, 0, 3]):
        assert _cell_chance.effective_per_well(sizes) == statistics.cluster_size(np.array(sizes))


def _single_values(conditions=("ctrl", "a", "b", "c"), repeats=("R1", "R2", "R3")):
    """A screen with one well, of one value, for each condition and repeat."""
    rng = np.random.default_rng(3)
    objects = pd.DataFrame(
        {
            "condition": condition,
            "biological_repeat": repeat,
            "repeat_group": repeat,
            "image_file": f"{condition}_{repeat}.tif",
            "area": rng.normal(20, 2),
            "speed": rng.normal(5, 1),
        }
        for repeat in repeats
        for condition in conditions
    )
    return objects, objects[["condition", "biological_repeat", "repeat_group", "image_file"]]


def test_a_report_without_any_interval_makes_each_feature_s_contrast_once(monkeypatch):
    """The answers read the contrasts "Did I image enough?" made, also when it is left out."""
    made = []
    contrasts = _enough_features.feature_contrasts

    def counted(objects, fovs, names, setup):
        made.extend(names)
        return contrasts(objects, fovs, names, setup)

    monkeypatch.setattr(_enough_features, "feature_contrasts", counted)
    monkeypatch.setattr("morphocoverage.workflows._answers.feature_contrasts", counted)
    setup = Setup(
        readout="area",
        features=("area", "speed"),
        control={"condition": "ctrl"},
        observation_unit="field",
    )
    result = report(*_single_values(), setup)
    assert result.results["enough_features"] is None
    assert sorted(made) == ["area", "speed"]


def test_a_contrast_reads_the_control_of_a_repeat_once(monkeypatch):
    read = []
    side_units = _units.side_units

    def counted(all_groups, feature, chosen, technical_col):
        read.extend((group["condition"], group["biological_repeat"]) for group in chosen)
        return side_units(all_groups, feature, chosen, technical_col)

    monkeypatch.setattr(_units, "side_units", counted)
    objects, fovs = _single_values()
    condition_contrast(objects, fovs, feature="area", control={"condition": "ctrl"})
    assert len(read) == len(set(read)) == 12  # 4 conditions in 3 repeats
