"""Tests for the spatial semivariogram diagnostics."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scenarios import SCENARIOS

from morphocoverage import validate_input_tables
from morphocoverage.spatial import empirical_semivariogram, fov_means, fov_semivariogram


def test_a_linear_trend_gives_half_the_squared_lag():
    x = np.arange(10.0)
    table = empirical_semivariogram(x, np.column_stack([x, np.zeros(10)]), [0.5, 1.5, 2.5, 3.5])
    assert list(table["gamma"]) == pytest.approx([0.5, 2.0, 4.5])
    assert list(table["n_pairs"]) == [9, 8, 7]
    assert list(table["mean_lag"]) == pytest.approx([1.0, 2.0, 3.0])


def test_independent_values_give_a_flat_semivariogram_at_their_variance():
    # Matheron's estimator is unbiased for sigma^2 at every lag; averaged over
    # repeated fields it sits at 4 in every bin.
    gammas = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        coords = rng.uniform(0, 100, size=(100, 2))
        values = rng.normal(0, 2.0, size=100)
        gammas.append(empirical_semivariogram(values, coords, [0, 25, 50, 75, 100])["gamma"])
    assert np.allclose(np.mean(gammas, axis=0), 4.0, rtol=0.03)


def test_several_features_average_their_squared_differences():
    coords = np.array([[0.0, 0.0], [1.0, 0.0]])
    values = np.array([[0.0, 0.0], [2.0, 4.0]])
    table = empirical_semivariogram(values, coords, [0, 2])
    assert table["gamma"].iloc[0] == pytest.approx(0.5 * (4 + 16) / 2)


def test_empty_bins_are_omitted_not_nan():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
    table = empirical_semivariogram(np.array([0.0, 1.0, 5.0]), coords, [0, 2, 5, 20])
    assert list(table["lag_low"]) == [0.0, 5.0]
    assert not table["gamma"].isna().any()


def test_neighbour_correlation_rises_with_distance_at_short_lags():
    built = SCENARIOS["neighbour_correlation"]()
    data = validate_input_tables(built.objects, fovs=built.fovs, feature_cols=["feature_a"])
    table = fov_semivariogram(data, "stage_x", "stage_y", [0, 150, 300, 450])
    assert np.all(np.diff(table["gamma"]) > 0)
    homogeneous = SCENARIOS["homogeneous"]()
    flat = validate_input_tables(
        homogeneous.objects, fovs=homogeneous.fovs, feature_cols=["feature_a"]
    )
    flat_table = fov_semivariogram(flat, "stage_x", "stage_y", [0, 150, 300, 450])
    assert flat_table["gamma"].max() < table["gamma"].min() * 2


def test_fov_means_skip_empty_fovs_and_refuse_missing_values():
    objects = pd.DataFrame({"image_file": ["a", "a", "c"], "v": [1.0, 3.0, 5.0]})
    fovs = pd.DataFrame({"image_file": ["a", "b", "c"], "x": [0.0, 1.0, 2.0], "y": 0.0})
    data = validate_input_tables(objects, fovs=fovs, feature_cols=["v"])
    means, rows = fov_means(data)
    assert means[:, 0].tolist() == [2.0, 5.0] and rows.tolist() == [0, 2]
    assert fov_semivariogram(data, "x", "y", [0, 3])["n_pairs"].iloc[0] == 1
    objects.loc[0, "v"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        fov_means(validate_input_tables(objects, fovs=fovs, feature_cols=["v"]))
    with pytest.raises(ValueError, match="not a column"):
        fov_semivariogram(data, "stage_x", "y", [0, 3])


@pytest.mark.parametrize(
    "values, coords, edges",
    [
        (np.zeros(3), np.zeros((2, 2)), [0, 1]),
        (np.zeros(1), np.zeros((1, 2)), [0, 1]),
        (np.array([0.0, np.nan]), np.zeros((2, 2)), [0, 1]),
        (np.zeros(2), np.zeros((2, 2)), [1, 0]),
        (np.zeros(2), np.zeros((2, 2)), [0]),
        (np.zeros(2), np.zeros((2, 2)), [0, np.nan, 10]),
        (np.zeros(2), np.zeros((2, 2)), [0, 1, np.nan]),
        (np.zeros(2), np.zeros((2, 2)), [np.nan, 1, 2]),
        (np.zeros(2), np.zeros((2, 2)), [-np.inf, 1]),
        (np.zeros(2), np.zeros((2, 2)), [0, np.inf, 10]),
    ],
)
def test_invalid_input_is_refused(values, coords, edges):
    with pytest.raises(ValueError):
        empirical_semivariogram(values, coords, edges)


def test_an_infinite_last_edge_is_an_open_last_bin():
    """#124: only a NaN-free, increasing edge list is accepted; the last edge may be infinite."""
    table = empirical_semivariogram(
        np.array([0.0, 1.0, 3.0]), np.array([[0, 0], [1, 0], [9, 0]]), [0, 5, np.inf]
    )
    assert table["n_pairs"].tolist() == [1, 2]
    assert table["lag_high"].tolist() == [5.0, np.inf]


def test_fields_of_different_groups_are_never_paired():
    """Two conditions share stage coordinates; pairing them would mix samples."""
    fovs = pd.DataFrame(
        {
            "condition": ["a", "a", "b", "b"],
            "image_file": ["f1", "f2", "f1", "f2"],
            "x": [0.0, 10.0, 0.0, 10.0],
            "y": [0.0, 0.0, 0.0, 0.0],
        }
    )
    objects = fovs.loc[fovs.index.repeat(2), ["condition", "image_file"]].assign(
        v=[0.0, 0.0, 1.0, 1.0, 10.0, 10.0, 11.0, 11.0]
    )
    data = validate_input_tables(objects, fovs=fovs, feature_cols=["v"])
    with pytest.raises(ValueError, match="several analysis groups"):
        fov_semivariogram(data, "x", "y", [0.0, 5.0, 20.0])
    with pytest.raises(ValueError, match="several analysis groups"):
        fov_means(data)
    one = validate_input_tables(
        objects[objects["condition"] == "a"],
        fovs=fovs[fovs["condition"] == "a"],
        feature_cols=["v"],
    )
    table = fov_semivariogram(one, "x", "y", [0.0, 5.0, 20.0])
    assert table["n_pairs"].tolist() == [1] and table["gamma"].tolist() == [0.5]


def test_e10_the_semivariogram_refuses_infinite_coordinates():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [np.inf, 0.0]])
    with pytest.raises(ValueError, match="must be finite"):
        empirical_semivariogram(np.array([1.0, 2.0, 3.0]), coords, [0, 2, 4])


def test_the_semivariogram_is_that_of_scikit_gstat_and_gstools():
    # Matheron's estimator on 12 uneven positions: SciKit-GStat 1.0.28 and GSTools 1.7.0 give
    # these values, run once and written here; neither is a dependency (#268).
    x = [0, 130, 250, 410, 40, 190, 330, 480, 70, 230, 360, 450]
    y = [0, 20, 60, 10, 170, 210, 180, 220, 390, 350, 420, 370]
    values = [1.2, 1.5, 2.1, 3.4, 0.8, 1.9, 2.6, 3.1, -0.4, 0.7, 1.1, 2.9]
    table = empirical_semivariogram(
        np.array(values), np.column_stack([x, y]), [0, 150, 250, 350, 600]
    )
    expected = [0.43071428571428566, 0.768157894736842, 1.1034375, 2.067916666666666]
    np.testing.assert_allclose(table["gamma"], expected, rtol=1e-12)
    assert list(table["n_pairs"]) == [7, 19, 16, 24]


@pytest.mark.parametrize("length", [40.0, 120.0])
def test_a_planted_correlation_length_gives_its_theoretical_curve(length):
    # Exponential covariance on an 8 x 8 grid 50 apart: gamma(h) = 1 - exp(-h / length).
    coords = 50.0 * np.stack(np.meshgrid(np.arange(8), np.arange(8)), axis=-1).reshape(-1, 2)
    apart = np.linalg.norm(coords[:, None] - coords[None], axis=2)
    root = np.linalg.cholesky(np.exp(-apart / length) + 1e-10 * np.eye(64))
    rng = np.random.default_rng(0)
    edges = [1, 60, 110, 160, 260]
    draws = np.array(
        [
            empirical_semivariogram(root @ rng.normal(size=64), coords, edges)["gamma"]
            for _ in range(200)
        ]
    )
    lags = apart[np.triu_indices(64, 1)]
    theory = [
        np.mean(1 - np.exp(-lags[(lags >= low) & (lags < high)] / length))
        for low, high in itertools.pairwise(edges)
    ]
    error = draws.std(axis=0, ddof=1) / np.sqrt(len(draws))
    assert np.all(np.abs(draws.mean(axis=0) - theory) < 4 * error)
