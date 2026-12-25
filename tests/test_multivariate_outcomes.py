"""Tests for the multivariate outcome metrics and the distance primitives they use."""

import json

import numpy as np
import pandas as pd
import pytest
from _helpers_feature_tables import _wide
from _helpers_strategies import _fovs, _validated_values
from scipy import stats
from scipy.spatial import distance

from morphocoverage import (
    distances,
    multivariate_outcomes,
    outcomes,
    transforms,
    validate_input_tables,
)
from morphocoverage.embedding import robust_components
from morphocoverage.multivariate_outcomes import (
    CentroidError,
    ComponentsError,
    CovarianceError,
    QuantileError,
    SlicedWassersteinError,
)
from morphocoverage.retrospective.criteria import OutcomeCriterion
from morphocoverage.workflows import Setup, optimise
from morphocoverage.workflows._fingerprint_space import fingerprint_space

FEATURES = ("a", "b")


def _data(values, cells_per_fov=10):
    """A validated group whose rows are ``values`` (n x 2), ``cells_per_fov`` per FOV."""
    values = np.asarray(values, dtype=float)
    objects = pd.DataFrame(values, columns=list(FEATURES))
    objects["image_file"] = [f"f{i // cells_per_fov}.tif" for i in range(len(values))]
    return validate_input_tables(objects, feature_cols=list(FEATURES))


def _normal(n, mean=(0.0, 0.0), sd=(1.0, 1.0), seed=0):
    return np.random.default_rng(seed).normal(mean, sd, size=(n, 2))


# --- distance primitives --------------------------------------------------------


def test_energy_distance_is_the_unbiased_form_of_scipys_statistic():
    x, y = _normal(80, seed=1), _normal(60, mean=(0.5, 0), seed=2)
    # scipy's 1-D energy distance squared is the V-statistic; rebuild it from ours.
    x1, y1 = x[:, :1], y[:, :1]
    v_within_x = distance.pdist(x1).sum() * 2 / len(x1) ** 2
    v_within_y = distance.pdist(y1).sum() * 2 / len(y1) ** 2
    u = distances.energy_distance(x1, y1)
    u_within_x = distance.pdist(x1).mean()
    u_within_y = distance.pdist(y1).mean()
    v = u + u_within_x + u_within_y - v_within_x - v_within_y
    assert v == pytest.approx(stats.energy_distance(x1[:, 0], y1[:, 0]) ** 2)


def test_the_energy_distance_does_not_shrink_with_sample_size_under_the_null():
    # Equal distributions: the U-statistic averages zero at any size.
    small = [
        distances.energy_distance(_normal(10, seed=s), _normal(200, seed=1000 + s))
        for s in range(200)
    ]
    assert abs(np.mean(small)) < 3 * np.std(small) / np.sqrt(len(small))


def test_the_energy_distance_can_be_negative():
    # 0 and 1 against 0.4 and 0.6: -0.2, sampling noise, not an error below zero.
    x, y = np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[0.4, 0.0], [0.6, 0.0]])
    assert distances.energy_distance(x, y) == pytest.approx(-0.2)


def test_sliced_wasserstein_along_one_axis_is_scipys_wasserstein_distance():
    x, y = _normal(50, seed=7), _normal(40, mean=(1, 5), seed=8)
    along_a = distances.sliced_wasserstein(x, y, np.array([[1.0, 0.0]]))
    assert along_a == pytest.approx(stats.wasserstein_distance(x[:, 0], y[:, 0]))
    directions = distances.random_directions(2, 5, seed=0)
    assert np.allclose(np.linalg.norm(directions, axis=1), 1)
    assert np.array_equal(directions, distances.random_directions(2, 5, seed=0))


@pytest.mark.parametrize(
    "call",
    [
        lambda: distances.energy_distance(np.zeros((1, 2)), np.zeros((3, 2))),
        lambda: distances.energy_distance(np.zeros((3, 2)), np.zeros((3, 1))),
        lambda: distances.random_directions(2, 0, seed=0),
    ],
)
def test_primitives_refuse_invalid_input(call):
    with pytest.raises(ValueError):
        call()


# --- outcome metrics ------------------------------------------------------------

METRICS = [
    CentroidError(FEATURES, True),
    CovarianceError(FEATURES, True),
    QuantileError(FEATURES, True, (0.1, 0.5, 0.9)),
    SlicedWassersteinError(FEATURES, True, 10, 0),
]
IDS = [metric.family for metric in METRICS]


@pytest.mark.parametrize("metric", METRICS, ids=IDS)
def test_a_stop_equal_to_the_reference_has_no_error(metric):
    data = _data(_normal(200))
    value = metric.evaluate(data, data)
    assert value == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("metric", METRICS, ids=IDS)
def test_a_shifted_stop_has_a_larger_error_than_a_matching_one(metric):
    reference = _data(_normal(400, seed=1))
    matching = _data(_normal(100, seed=2))
    shifted = _data(_normal(100, mean=(2.0, 0.0), sd=(2.0, 1.0), seed=2))
    assert metric.evaluate(reference, shifted) > metric.evaluate(reference, matching)


@pytest.mark.parametrize("metric", METRICS, ids=IDS)
def test_missing_values_empty_stops_and_zero_spread_are_undefined(metric):
    reference = _data(_normal(50))
    assert metric.evaluate(reference, _data(np.empty((0, 2)))) is None
    with_nan = _normal(50)
    with_nan[3, 1] = np.nan
    assert metric.evaluate(reference, _data(with_nan)) is None
    assert metric.evaluate(_data(with_nan), reference) is None
    constant = np.column_stack([np.ones(50), _normal(50)[:, 1]])
    assert metric.evaluate(_data(constant), reference) is None


def test_standardizing_uses_the_reference_scale():
    # Scaling feature a by 100 changes the raw centroid error but not the
    # standardized one, since both samples are scaled by the reference SD.
    reference, stop = _normal(300, seed=1), _normal(40, mean=(0.3, 0.1), seed=2)
    scaled = np.array([100.0, 1.0])
    raw = CentroidError(FEATURES, False)
    standard = CentroidError(FEATURES, True)
    assert raw.evaluate(_data(reference * scaled), _data(stop * scaled)) != pytest.approx(
        raw.evaluate(_data(reference), _data(stop))
    )
    assert standard.evaluate(_data(reference * scaled), _data(stop * scaled)) == pytest.approx(
        standard.evaluate(_data(reference), _data(stop))
    )


def test_centroid_error_is_the_rms_mean_difference():
    reference, stop = _normal(100, seed=1), _normal(30, seed=2)
    expected = np.sqrt(np.mean((stop.mean(axis=0) - reference.mean(axis=0)) ** 2))
    assert CentroidError(FEATURES, False).evaluate(_data(reference), _data(stop)) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "build",
    [
        lambda: CentroidError("a", True),
        lambda: CentroidError(("a", "a"), True),
        lambda: CentroidError(FEATURES, 1),
        lambda: QuantileError(FEATURES, True, (0.5, 1.5)),
        lambda: SlicedWassersteinError(FEATURES, True, 0, 0),
        lambda: SlicedWassersteinError(FEATURES, True, 5, 0.5),
    ],
)
def test_invalid_settings_are_refused(build):
    with pytest.raises((TypeError, ValueError)):
        build()


def test_names_and_parameters_are_provenance():
    metric = SlicedWassersteinError(FEATURES, True, 200, 7)
    assert metric.name == "sliced_wasserstein_error:a,b"
    assert json.loads(json.dumps(metric.parameters)) == {
        "features": ["a", "b"],
        "standardize": True,
        "n_projections": 200,
        "seed": 7,
    }
    assert metric.config_id != SlicedWassersteinError(FEATURES, True, 200, 8).config_id


@pytest.mark.parametrize("directions", [[[2.0, 0.0]], [[0.0, 0.0]], np.empty((0, 2))])
def test_sliced_wasserstein_requires_unit_directions(directions):
    # Regression (external audit): a doubled direction doubled the distance
    # and a zero direction made separated samples look identical.
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        distances.sliced_wasserstein(x, x + 10, np.asarray(directions))


def test_outcomes_weight_fovs_by_their_observations():
    # Accepted, documented behaviour: a stop missing a sparse FOV with a
    # different phenotype barely registers, because FOVs count by their cells.
    # 1,000 cells at 0 in one FOV and one cell at 10 in another.
    values = np.zeros((1001, 2))
    values[-1] = 10.0
    objects = pd.DataFrame(values, columns=list(FEATURES))
    objects["image_file"] = ["dense.tif"] * 1000 + ["sparse.tif"]
    full = validate_input_tables(objects, feature_cols=list(FEATURES))
    stop = validate_input_tables(objects.iloc[:1000], feature_cols=list(FEATURES))
    assert CentroidError(FEATURES, False).evaluate(full, stop) == pytest.approx(10 / 1001)
    # Equal FOV weights would put the reference centroid at 5, not near 0.
    fov_means = objects.groupby("image_file")[list(FEATURES)].mean()
    assert fov_means.mean().to_numpy() == pytest.approx([5.0, 5.0])


def test_d_5_covariance_error_of_a_constant_reference_with_rounding_noise_is_undefined():
    constant = np.column_stack([np.full(5, 0.1), np.full(5, 0.7)])
    data = _validated_values([constant, constant], features=("f0", "f1"))
    stop = _fovs(data, [0])
    assert np.linalg.norm(np.cov(data.feature_matrix(), rowvar=False)) > 0  # rounding noise
    assert CovarianceError(("f0", "f1"), False).evaluate(data, stop) is None
    assert CovarianceError(("f0", "f1"), True).evaluate(data, stop) is None


def test_j_16_modules_list_their_public_names():
    for module in (distances, transforms, outcomes, multivariate_outcomes):
        names = module.__all__
        assert names and all(not name.startswith("_") for name in names)
        assert all(hasattr(module, name) for name in names)


def test_d1_standardised_outcomes_are_undefined_with_a_constant_reference_feature():
    from morphocoverage.multivariate_outcomes import CentroidError
    from morphocoverage.schema import validate_input_tables

    objects = pd.DataFrame(
        {"image_file": ["f1", "f1", "f2", "f2"], "a": [1.0, 2.0, 3.0, 4.0], "b": [0.1] * 4}
    )
    data = validate_input_tables(
        objects, fovs=objects[["image_file"]].drop_duplicates(), feature_cols=["a", "b"]
    )
    assert CentroidError(("a", "b"), True).evaluate(data, data) is None


def test_no_held_back_field_enters_the_fit_of_the_fingerprints_components(monkeypatch):
    merged, fovs, names = _wide(fields=8, cells=5)
    criterion = OutcomeCriterion(CovarianceError(names, True), 0.5, "lower_is_better", "DINO")
    setup = Setup(
        readout="area",
        features=("area", "shape"),
        fingerprint=(criterion,),
        feature_tables={"DINO": names},
        observation_unit="cell",
    )
    pooled = fingerprint_space(merged, fovs, setup).setup.fingerprint[0].metric
    assert isinstance(pooled, ComponentsError)
    calls = []
    evaluate = ComponentsError.evaluate

    def spy(self, full, stopped):
        calls.append((self, full.objects.copy()))
        return evaluate(self, full, stopped)

    monkeypatch.setattr(ComponentsError, "evaluate", spy)
    optimise(
        merged,
        fovs,
        setup,
        fov_counts=(2, 4),
        reservoir_fraction=0.35,
        n_splits=2,
        draws=2,
        permuted_orders=1,
        dispersed_orders=0,
    )
    assert calls
    k = len(pooled.loadings)
    for metric, reference in calls:
        # The held-back fields that judge the stop, and the group they belong to.
        held = set(reference["image_file"])
        same = merged[["condition", "biological_repeat"]].eq(
            reference[["condition", "biological_repeat"]].iloc[0]
        )
        group = merged[same.all(axis=1)]
        training = group[~group["image_file"].isin(held)]
        assert held and not held & set(training["image_file"])
        centre, _scale, loadings = robust_components(training[list(names)].to_numpy(float), k)
        assert np.allclose(metric.loadings, loadings) and np.allclose(metric.centre, centre)
        assert not np.allclose(metric.loadings, pooled.loadings)


def test_a_metric_without_fitted_state_is_its_own_trained_copy():
    metric = CovarianceError(("area", "shape"), True)
    criterion = OutcomeCriterion(metric, 0.5, "lower_is_better")
    assert criterion.trained(None) is criterion  # type: ignore[arg-type]


def test_the_held_back_fields_are_projected_once_for_every_stop(monkeypatch):
    # They judge every step of a replay; two outcomes on one reference keep apart.
    merged, fovs, names = _wide(fields=8, cells=5)
    full = validate_input_tables(merged, fovs=fovs, feature_cols=list(names))
    values = full.feature_matrix()
    metrics = []
    for k in (2, 3):
        parts = [tuple(map(float, p)) for p in robust_components(values, k)[:2]]
        loadings = tuple(tuple(map(float, row)) for row in robust_components(values, k)[2])
        inner = CovarianceError(tuple(f"PC{i}" for i in range(k)), False)
        metrics.append(ComponentsError(inner, tuple(names), *parts, loadings))
    stops = [_fovs(full, range(n)) for n in (2, 4, 6)]
    fresh = [[m.evaluate(_fovs(full, range(len(fovs))), s) for s in stops] for m in metrics]
    projected = []
    project = ComponentsError._projected

    def spy(self, data):
        projected.append(data is full)
        return project(self, data)

    monkeypatch.setattr(ComponentsError, "_projected", spy)
    assert [[m.evaluate(full, s) for s in stops] for m in metrics] == fresh
    assert sum(projected) == len(metrics)
    assert fresh[0] != fresh[1]


def test_a_feature_reads_the_same_before_and_after_the_matrix():
    values = np.random.default_rng(0).normal(size=(12, 3))
    values[2, 1] = np.nan
    data = _validated_values(np.split(values, 4), ("p", "q", "r"))
    before = [data.feature_values(f) for f in data.feature_cols]
    data.feature_matrix()
    after = [data.feature_values(f) for f in data.feature_cols]
    np.testing.assert_array_equal(before, after)
    after[0][:] = 0  # the caller's own copy
    np.testing.assert_array_equal(data.feature_values("p"), before[0])
