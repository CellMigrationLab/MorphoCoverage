"""Multivariate outcome metrics: how far the stop's phenotype distribution is from the reference.

Retrospective, strategy-independent outcomes in the sense of ``outcomes.py``:
``evaluate(full, stopped)`` compares the observations of the stop prefix with
those of the reference (the full group, or a held-out reservoir), never with
a strategy's evidence. They are outcomes, not stopping rules: a two-sample
distance between early and late FOVs measures stationarity, not
completeness (docs/developer/proposals/candidate_estimators_roadmap.md, "Stationarity is
not completeness").

Shared settings, explicit on every metric:

- ``features``: the phenotype columns compared; each must be one of the
  validated feature columns.
- ``standardize``: when true, both samples are centred and scaled by the
  reference's mean and SD (``ddof=1``) per feature, so features in different
  units contribute comparably. The reference is fixed for a group, so every
  stop is measured in the same units. A reference feature with zero spread
  makes the outcome undefined.
- ``weights`` (keyword only, optional): one fixed weight per feature, multiplied in after
  the scaling; enters the parameters only when given.

Metric-specific settings (quantiles, kernel bandwidth, subsample size, number
of projections, seeds) have no defaults: they define the geometry of the
outcome and belong in its provenance.

Names: a metric's ``name`` (the key of its value in benchmark records) is
``<family>:<feature,...>``, which does not show the other settings, so two
settings of one family (two MMD bandwidths) share it. Give each an explicit
``label=`` (keyword only), which then is the name and enters the parameters;
without one the name and ``config_id`` are unchanged.

Every metric returns ``None`` (undefined, never NaN) when either sample has
too few observations or any selected value is missing: missing values are
neither imputed nor dropped.

Weighting: every metric pools observations, so each FOV counts in proportion
to its number of observations. The estimand is the observation-level
(object-weighted) phenotype distribution, not that of a typical FOV: a stop
that misses one sparse FOV with a different phenotype scores almost as well
as one that includes it (1,000 objects at 0 in one FOV and 1 object at 10 in
another give a centroid error of 10/1,001 for a stop without the second FOV,
although the FOV-weighted centroids differ by 5). This favours object-count
rules when sparse FOVs hold different biology; read these outcomes alongside
FOV-level ones and check sensitivity to observations per FOV.

Bias: the energy distance and MMD are unbiased U-statistics only when the
stop and the reference are independent samples of independent observations.
Against the default reference, the full acquisition, the stop is contained
in the reference: identical observations enter the cross term and bias both
downward (about -0.0035 for the energy distance and -0.0013 for MMD with
bandwidth 1, for a 100-observation stop inside 1,000 i.i.d. two-dimensional
standard normal observations: the stop's own observations make up 1/N of the
cross term, so the expected bias is -2E|X-X'|/N for the energy distance and
-2(1-E k(X,X'))/N for MMD). Values against the full acquisition are therefore descriptive,
not unbiased; a held-out reservoir (``morphocoverage.reservoir``) keeps the
two samples disjoint. Cells within one FOV are usually correlated as well,
and then even a disjoint reservoir of the same population gives a positive
expected value that shrinks as FOVs are added: objects of one FOV are closer
to each other than to objects of other FOVs, so the within-sample terms are
too small. In a simulation with 20 objects per FOV and 30% of the variance
between FOVs, the null energy distance of one feature averaged 0.07 for a
3-FOV stop and 0.03 for a 10-FOV stop against a 20-FOV reservoir, and of two
independent features 0.11 and 0.04, against 0.000 for independent objects:
the offset grows with the number of features. So these values are not zero-centred per run: compare
strategies at matched FOV and observation counts, over repeated orders and
splits, never against zero. The U-statistics can also be negative (an
energy distance of -0.2 for a stop at 0 and 1 against a reference at 0.4
and 0.6); a negative value is sampling noise around a small discrepancy, not
an error smaller than none. The centroid,
covariance, quantile and Fréchet errors use plug-in estimates and are biased
upward for small stops; compare them at matched observation counts or read
them alongside ``RandomObjectRelativeError``-style references. The quadratic
metrics take ``max_observations``: each sample larger than that is replaced
by a seeded random subsample of observations (a Monte Carlo approximation of
the same statistic, not a resampling of FOVs).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from . import distances
from ._checks import is_integer
from ._identity import identity_key
from .embedding import robust_components
from .metadata import column_names
from .outcomes import OutcomeMetric, _check_label
from .schema import ValidatedInput
from .transforms import Standardize, constant_columns


def _feature_tuple(features: Sequence[str]) -> tuple[str, ...]:
    """A non-empty tuple of distinct column names."""
    features = column_names(features, "features")
    if not features:
        raise TypeError("features must be a non-empty sequence of column names")
    if not all(isinstance(f, str) for f in features) or len(set(features)) != len(features):
        raise ValueError("features must be distinct column names")
    return features


def _matrix(data: ValidatedInput, features: tuple[str, ...]) -> np.ndarray:
    """The selected features of every observation, in the given order."""
    return np.column_stack([data.feature_values(f) for f in features])


def _samples(
    metric: _MultivariateOutcome, full: ValidatedInput, stopped: ValidatedInput, minimum: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """(stop, reference) matrices on the metric's scale, or ``None`` if undefined."""
    reference = _matrix(full, metric.features)
    sample = _matrix(stopped, metric.features)
    if len(reference) < max(minimum, 2) or len(sample) < minimum:
        return None
    if np.isnan(reference).any() or np.isnan(sample).any():
        return None
    if metric.standardize:
        # The package's Standardize, fitted on the reference (the full acquisition):
        # its mean and SD, refused for a feature without spread.
        standardize = Standardize()
        fitted = standardize.fit_matrix(reference, metric.features)
        if isinstance(fitted, str):
            return None
        state = fitted[0]
        reference = standardize.apply_matrix(state, reference)
        sample = standardize.apply_matrix(state, sample)
    if metric.weights is not None:
        weights = np.asarray(metric.weights)
        sample, reference = sample * weights, reference * weights
    return sample, reference


def _subsample(values: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    """At most ``limit`` rows, chosen at random without replacement from ``seed``.

    The rows are put in the order of their values first, so the same observations give the
    same subset however the table that held them was sorted (#426)."""
    if limit is None or len(values) <= limit:
        return values
    values = values[np.lexsort(values.T[::-1])]
    rows = np.random.default_rng(seed).choice(len(values), size=limit, replace=False)
    return values[np.sort(rows)]


@dataclass(frozen=True)
class _MultivariateOutcome(OutcomeMetric):
    """Shared validation and provenance for the metrics in this module."""

    features: tuple[str, ...]
    standardize: bool
    label: str | None = field(default=None, kw_only=True)
    weights: tuple[float, ...] | None = field(default=None, kw_only=True)

    # Short name of the metric family; each subclass sets it.
    family: ClassVar[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", _feature_tuple(self.features))
        if not isinstance(self.standardize, bool):
            raise TypeError("standardize must be True or False")
        _check_label(self.label)
        if self.weights is not None:
            weights = tuple(float(w) for w in self.weights)
            if len(weights) != len(self.features) or not all(
                np.isfinite(w) and w > 0 for w in weights
            ):
                raise ValueError("weights must be one positive finite number per feature")
            object.__setattr__(self, "weights", weights)

    @property
    def name(self) -> str:
        """``label`` when given, else ``<family>:<feature,...>``."""
        if self.label is not None:
            return self.label
        return f"{self.family}:{','.join(self.features)}"

    @property
    def parameters(self) -> dict[str, Any]:
        """Features, scaling and the label if given; subclasses add their own settings."""
        settings: dict[str, Any] = {
            "features": list(self.features),
            "standardize": self.standardize,
        }
        if self.label is not None:
            settings["label"] = self.label
        if self.weights is not None:
            settings["weights"] = list(self.weights)
        return settings


@dataclass(frozen=True)
class CentroidError(_MultivariateOutcome):
    """Root-mean-square difference of the feature means, ``sqrt(mean_j (m_stop - m_ref)^2)``."""

    family: ClassVar[str] = "centroid_error"

    def evaluate(self, full: ValidatedInput, stopped: ValidatedInput) -> float | None:
        """RMS difference of the means; needs one observation at the stop."""
        pair = _samples(self, full, stopped, 1)
        if pair is None:
            return None
        sample, reference = pair
        return float(np.sqrt(np.mean((sample.mean(axis=0) - reference.mean(axis=0)) ** 2)))


@dataclass(frozen=True)
class CovarianceError(_MultivariateOutcome):
    """Relative Frobenius error of the covariance matrix, ``|S_stop - S_ref|_F / |S_ref|_F``.

    ``None`` when no reference feature varies (up to rounding,
    ``transforms.constant_columns``), since the error is then relative to noise.
    """

    family: ClassVar[str] = "covariance_error"

    @property
    def min_observations(self) -> int:
        """A covariance needs two observations."""
        return 2

    def evaluate(self, full: ValidatedInput, stopped: ValidatedInput) -> float | None:
        """Relative covariance error; needs two observations at the stop."""
        pair = _samples(self, full, stopped, self.min_observations)
        if pair is None:
            return None
        sample, reference = pair
        # A reference without spread has no covariance to be relative to; its
        # covariance can be rounding noise rather than 0 (0.1 repeated).
        if constant_columns(reference).all():
            return None
        cov_ref = np.atleast_2d(np.cov(reference, rowvar=False))
        norm = np.linalg.norm(cov_ref)
        if norm == 0:
            return None
        cov_stop = np.atleast_2d(np.cov(sample, rowvar=False))
        return float(np.linalg.norm(cov_stop - cov_ref) / norm)


@dataclass(frozen=True)
class QuantileError(_MultivariateOutcome):
    """Root-mean-square difference of per-feature quantiles, over features and ``quantiles``.

    Quantiles use numpy's default linear interpolation. Tail quantiles of a
    small stop are poorly determined; that imprecision is part of the outcome.
    """

    quantiles: tuple[float, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        quantiles = tuple(float(q) for q in self.quantiles)
        if not quantiles or not all(0 <= q <= 1 for q in quantiles):
            raise ValueError("quantiles must be a non-empty sequence of values in [0, 1]")
        object.__setattr__(self, "quantiles", quantiles)

    family: ClassVar[str] = "quantile_error"

    @property
    def parameters(self) -> dict[str, Any]:
        """Features, scaling and the quantiles."""
        return {**super().parameters, "quantiles": list(self.quantiles)}

    def evaluate(self, full: ValidatedInput, stopped: ValidatedInput) -> float | None:
        """RMS quantile difference; needs one observation at the stop."""
        pair = _samples(self, full, stopped, 1)
        if pair is None:
            return None
        sample, reference = pair
        difference = np.quantile(sample, self.quantiles, axis=0) - np.quantile(
            reference, self.quantiles, axis=0
        )
        return float(np.sqrt(np.mean(difference**2)))


@dataclass(frozen=True)
class FrechetError(_MultivariateOutcome):
    """Fréchet distance between the stop and the reference (``distances.frechet_distance``)."""

    family: ClassVar[str] = "frechet_error"

    @property
    def min_observations(self) -> int:
        """A Fréchet distance needs a covariance, so two observations."""
        return 2

    def evaluate(self, full: ValidatedInput, stopped: ValidatedInput) -> float | None:
        """Fréchet distance; needs two observations at the stop."""
        pair = _samples(self, full, stopped, self.min_observations)
        return None if pair is None else distances.frechet_distance(*pair)


@dataclass(frozen=True)
class _SubsampledOutcome(_MultivariateOutcome):
    """A quadratic-cost metric: samples above ``max_observations`` are subsampled with ``seed``."""

    max_observations: int | None
    seed: int

    def __post_init__(self) -> None:
        super().__post_init__()
        limit = self.max_observations
        if limit is not None and not is_integer(limit):
            raise TypeError("max_observations must be an integer or None")
        if limit is not None and limit < 2:
            raise ValueError("max_observations must be at least 2")
        if not is_integer(self.seed):
            raise TypeError("seed must be an integer")
        # numpy integers are stored as Python ints, so the provenance is JSON.
        object.__setattr__(self, "max_observations", None if limit is None else int(limit))
        object.__setattr__(self, "seed", int(self.seed))

    @property
    def parameters(self) -> dict[str, Any]:
        """Features, scaling, the subsample limit and its seed."""
        return {**super().parameters, "max_observations": self.max_observations, "seed": self.seed}

    @property
    def min_observations(self) -> int:
        """A U-statistic needs two observations."""
        return 2

    def _pair(
        self, full: ValidatedInput, stopped: ValidatedInput
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Scaled (stop, reference) samples, each subsampled to ``max_observations``."""
        pair = _samples(self, full, stopped, self.min_observations)
        if pair is None:
            return None
        sample, reference = pair
        # Distinct seeds for the two samples, so equal sizes do not pick equal rows.
        return (
            _subsample(sample, self.max_observations, self.seed),
            _subsample(reference, self.max_observations, self.seed + 1),
        )


@dataclass(frozen=True)
class EnergyError(_SubsampledOutcome):
    """Energy-distance U-statistic between the stop and the reference (``distances``).

    Unbiased only for a reference disjoint from the stop, such as a held-out
    reservoir; against the full acquisition, which contains the stop, it is
    biased downward (module docstring). Not zero-centred when objects within a FOV
    are correlated, and can be negative: compare runs at matched effort,
    not against zero.
    """

    family: ClassVar[str] = "energy_error"

    def evaluate(self, full: ValidatedInput, stopped: ValidatedInput) -> float | None:
        """Energy distance; needs two observations at the stop."""
        pair = self._pair(full, stopped)
        return None if pair is None else distances.energy_distance(*pair)


@dataclass(frozen=True)
class MMDError(_SubsampledOutcome):
    """Squared-MMD U-statistic with a Gaussian kernel of explicit ``bandwidth`` (``distances``).

    ``bandwidth`` is in the metric's feature units (standard deviations when
    ``standardize`` is true). Unbiased only for a reference disjoint from the
    stop (module docstring). Not zero-centred when objects within a FOV
    are correlated, and can be negative: compare runs at matched effort,
    not against zero.
    """

    bandwidth: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (float(self.bandwidth) > 0 and np.isfinite(self.bandwidth)):
            raise ValueError("bandwidth must be positive and finite")
        object.__setattr__(self, "bandwidth", float(self.bandwidth))

    family: ClassVar[str] = "mmd_error"

    @property
    def parameters(self) -> dict[str, Any]:
        """Shared settings and the kernel bandwidth."""
        return {**super().parameters, "bandwidth": self.bandwidth}

    def evaluate(self, full: ValidatedInput, stopped: ValidatedInput) -> float | None:
        """Squared MMD; needs two observations at the stop."""
        pair = self._pair(full, stopped)
        return None if pair is None else distances.mmd_squared(*pair, self.bandwidth)


@dataclass(frozen=True)
class SlicedWassersteinError(_MultivariateOutcome):
    """Mean 1-Wasserstein distance over ``n_projections`` random directions drawn from ``seed``.

    The directions depend only on the number of features and the seed, so
    every stop of every strategy is projected identically.
    """

    n_projections: int
    seed: int

    def __post_init__(self) -> None:
        super().__post_init__()
        for value, setting in ((self.n_projections, "n_projections"), (self.seed, "seed")):
            if not is_integer(value):
                raise TypeError(f"{setting} must be an integer")
        if self.n_projections < 1:
            raise ValueError("n_projections must be at least 1")
        object.__setattr__(self, "n_projections", int(self.n_projections))
        object.__setattr__(self, "seed", int(self.seed))

    family: ClassVar[str] = "sliced_wasserstein_error"

    @property
    def parameters(self) -> dict[str, Any]:
        """Shared settings, the number of projections and their seed."""
        return {**super().parameters, "n_projections": self.n_projections, "seed": self.seed}

    def evaluate(self, full: ValidatedInput, stopped: ValidatedInput) -> float | None:
        """Sliced Wasserstein distance; needs one observation at the stop."""
        pair = _samples(self, full, stopped, 1)
        if pair is None:
            return None
        directions = distances.random_directions(len(self.features), self.n_projections, self.seed)
        return distances.sliced_wasserstein(*pair, directions)


@dataclass(frozen=True)
class ComponentsError(OutcomeMetric):
    """``metric`` read on fixed principal components of ``features`` (owner, 2026-10-06).

    A wide feature table, such as a 384-column embedding, has far more columns than a group of
    a few images can estimate a covariance or quantiles of, and its error then reads noise
    (errors in the hundred thousands on 5 images a group). Its fingerprint reads its first
    principal components instead: each sample's ``features`` are centred on ``centre``,
    divided by ``scale`` and projected on ``loadings`` (one row per component, one column per
    feature), and ``metric`` compares the projections, its own ``features`` naming the
    components. ``workflows._fingerprint_space`` fits them on every observation of the table,
    robustly standardised as the maps are, and chooses how many; where held-back fields judge
    a stop, ``trained`` refits them on the fields not held back (owner, 2026-10-06).
    ``None`` when a selected value is missing, as for every metric here. ``excluded`` names
    analysis groups, each as its ``(column, value)`` pairs, too small for the number of
    components: the metric is ``None`` (not judged) on a sample of one of them (owner,
    2026-10-06, audit 8). ``excluded_types`` gives, when set, each pair's value type
    (``_identity.identity_key``), so group ``1`` is not group ``"1"`` (#420); the pairs alone
    are matched as text. The parameters keep the table's columns, the number of
    components, the inner metric, a checksum of the projection and the groups excluded.
    """

    metric: _MultivariateOutcome
    features: tuple[str, ...]
    centre: tuple[float, ...]
    scale: tuple[float, ...]
    loadings: tuple[tuple[float, ...], ...]
    excluded: tuple[tuple[tuple[str, str], ...], ...] = ()
    excluded_types: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", _feature_tuple(self.features))
        if not isinstance(self.metric, _MultivariateOutcome):
            raise TypeError("metric must be one of the multivariate outcome metrics")
        n = len(self.features)
        centre = tuple(float(v) for v in self.centre)
        scale = tuple(float(v) for v in self.scale)
        loadings = tuple(tuple(float(v) for v in row) for row in self.loadings)
        if len(centre) != n or len(scale) != n or not all(np.isfinite(v) for v in centre):
            raise ValueError("centre and scale must hold one finite number per feature")
        if not all(np.isfinite(v) and v > 0 for v in scale):
            raise ValueError("scale must hold one positive number per feature")
        if not loadings or any(len(row) != n for row in loadings):
            raise ValueError("loadings must hold one row per component, one value per feature")
        if len(loadings) != len(self.metric.features):
            raise ValueError("the metric must read one column per component")
        object.__setattr__(self, "centre", centre)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "loadings", loadings)
        excluded = tuple(
            tuple((str(column), str(value)) for column, value in group) for group in self.excluded
        )
        object.__setattr__(self, "excluded", excluded)
        types = tuple(tuple(str(kind) for kind in group) for group in self.excluded_types)
        if types and [len(t) for t in types] != [len(group) for group in excluded]:
            raise ValueError("excluded_types must give one type per pair of each excluded group")
        object.__setattr__(self, "excluded_types", types)

    @property
    def name(self) -> str:
        """The inner metric's name: its family and the components it reads."""
        return self.metric.name

    @property
    def min_observations(self) -> int:
        """As the inner metric."""
        return self.metric.min_observations

    @property
    def parameters(self) -> dict[str, Any]:
        """The table's columns, the number of components, the inner metric's settings and a
        checksum of the projection (centre, scale, loadings)."""
        fitted = np.array([self.centre, self.scale, *self.loadings], dtype=float)
        return {
            "features": list(self.features),
            "components": len(self.loadings),
            "metric": {"family": self.metric.family, **self.metric.parameters},
            "projection": hashlib.sha256(np.round(fitted, 12).tobytes()).hexdigest()[:16],
            "excluded": [dict(group) for group in self.excluded],
        }

    def _excluded(self, data: ValidatedInput) -> bool:
        """Whether every observation of ``data`` is of one excluded group."""
        frame = data.objects
        types = self.excluded_types or [(None,) * len(group) for group in self.excluded]
        return len(frame) > 0 and any(
            all(_holds_only(frame, c, v, kind) for (c, v), kind in zip(group, kinds, strict=True))
            for group, kinds in zip(self.excluded, types, strict=True)
        )

    def _projected(self, data: ValidatedInput) -> ValidatedInput:
        """``data`` with its observations on the components, as the inner metric reads them."""
        position = {f: i for i, f in enumerate(data.feature_cols)}
        if all(f in position for f in self.features):  # the cached matrix, once
            values = data.feature_matrix()[:, [position[f] for f in self.features]]
        else:
            values = _matrix(data, self.features)
        points = (values - np.array(self.centre)) / np.array(self.scale) @ np.array(self.loadings).T
        frame = pd.DataFrame(points, index=data.objects.index, columns=list(self.metric.features))
        projected = data.with_tables(objects=frame, feature_cols=self.metric.features)
        projected._feature_cache["matrix"] = points  # known already: not read back from the frame
        return projected

    def _projected_reference(self, full: ValidatedInput) -> ValidatedInput:
        """``full`` projected, kept with it: every stop of a replay is judged against it."""
        kept = full._feature_cache.setdefault("projected", {})
        if id(self) not in kept:
            kept[id(self)] = (self, self._projected(full))  # holds self, so its id stays its own
        return kept[id(self)][1]

    def trained(self, training: ValidatedInput) -> ComponentsError:
        """The same number of components refitted on ``training`` alone, the fields of one
        group not held back (owner, 2026-10-06: no held-back field enters the fit). A group
        too small for the components, or excluded, is not judged."""
        if self.excluded and self._excluded(training):
            return self
        matrix = _matrix(training, self.features)
        matrix = matrix[~np.isnan(matrix).any(axis=1)]
        try:
            centre, scale, loadings = robust_components(matrix, len(self.loadings))
        except ValueError:  # fallback: fewer complete rows than components: the group is excluded
            # The field table names the group even when none of its fields holds a cell (#429).
            first = [training.fovs[c].iloc[0] for c in training.group_cols]
            group = tuple((c, str(v)) for c, v in zip(training.group_cols, first, strict=True))
            if self.excluded_types or not self.excluded:
                kinds = (*self.excluded_types, tuple(identity_key(v)[1] for v in first))
                return replace(self, excluded=(*self.excluded, group), excluded_types=kinds)
            return replace(self, excluded=(*self.excluded, group))
        return replace(self, centre=tuple(centre), scale=tuple(scale), loadings=tuple(loadings))

    def evaluate(self, full: ValidatedInput, stopped: ValidatedInput) -> float | None:
        """The inner metric on both samples' components; ``None`` in an excluded group."""
        if self.excluded and self._excluded(full):
            return None
        return self.metric.evaluate(self._projected_reference(full), self._projected(stopped))


def _holds_only(frame: pd.DataFrame, column: str, text: str, kind: str | None) -> bool:
    """Whether every row of ``frame`` holds ``text`` in ``column``, of type ``kind`` when it
    is given (a group value typed as ``_identity.identity_key`` types it)."""
    if column not in frame or not frame[column].astype(str).eq(text).all():
        return False
    return kind is None or all(identity_key(v)[1] == kind for v in frame[column].tolist())


__all__ = [
    "CentroidError",
    "ComponentsError",
    "CovarianceError",
    "EnergyError",
    "FrechetError",
    "MMDError",
    "QuantileError",
    "SlicedWassersteinError",
]
