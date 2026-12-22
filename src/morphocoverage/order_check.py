"""Were the fields a random sample of the well? A check of the acquisition order that flags.

Every stopping rule reads the fields seen so far as a random sample of the
well's positions: the per-field mean-precision rule as exchangeable fields, the
per-object rule as independent objects, the rare-incidence rule as
exchangeable fields, the novelty bound as independent fields. A raster that
tiles the well row by row breaks that when the readout follows a spatial
trend (a gradient, an edge effect, an empty region) or drifts over the
acquisition: the first rows then look settled, and a rule can say stop after
one or two of them while the well's mean is far away (audit 4, P2-1, P2-2,
P4-2).

``check_acquisition_order`` looks for that in the fields seen so far, and only
in them, so it gives the same answer live and in a replay of the same prefix:

- with an acquisition-order column, a trend of the field means of the readout
  against acquisition order (Spearman's rank correlation, two-sided, its p-value
  exact up to 8 fields: ``_rank_correlation.spearman``);
- with stage columns, spatial autocorrelation of the field means between
  neighbouring fields (Moran's I; neighbours are fields within 1.5 times the
  median nearest-neighbour distance, so the eight neighbours of a grid
  position; one-sided permutation p-value from ``PERMUTATIONS`` permutations
  with a fixed seed, over the fields in a canonical order, so it never depends
  on the order in which the fields arrived);
- the two tests share ``ALPHA`` (Bonferroni: each at ``ALPHA`` divided by the
  number of tests run), so random fields raise the flag in about ``ALPHA`` of
  wells or fewer (the trend alone: 1.7% of wells of 5 fields, 3.3% of 6, 4.8% of 7,
  4.6% of 8; from 9 fields scipy's approximation, 5.9% of 9 and 5.4% of 10);
- a test needs ``MIN_FIELDS`` (5) fields with a mean, the fewest that can raise the flag:
  with 4 even a perfect order has p = 2/24 = 0.083. Below that, and when ties leave no
  arrangement of the fields that could be flagged, the check says "not enough fields to
  assess", never that there is no trend;
- with stage columns, the stage extent the fields have covered, which is what
  a rare-state rule's stop rests on: a state confined to positions not yet
  visited cannot have been seen.

It **flags, never vetoes**: a significant trend is printed as a caution beside
every stop (``StrategyResult.explain``, ``decision_view``, the live line and
the report's stop lines), and the rules' decisions are unchanged. A check that
finds nothing does not show the fields to be representative (a raster over a
gradient is flagged only once the trend is visible above the noise), so the
assumption is still stated beside it; without either column it is stated
alone (``RANDOM_SAMPLE_ASSUMPTION``). Random or dispersed acquisition orders
remove the problem instead of flagging it (``docs/advanced/live/stopping_rules.md``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse, spatial

from ._caveats import assumption
from ._rank_correlation import smallest_spearman_p, spearman
from ._stage_coordinates import stage_matrix
from ._style import low_to_high
from ._wording import count, percent
from .schema import ValidatedInput, fov_values
from .statistics import ALPHA, monte_carlo_p, spread_is_zero

RANDOM_SAMPLE_ASSUMPTION = (
    "treats the fields as a random sample of the well's positions; a raster over a "
    "spatial trend can stop early"
)
RARE_ASSUMPTION = (
    "treats the fields as exchangeable: a rare state confined to positions not yet "
    "visited cannot have been seen"
)
# A stop's caveat when no order check ran: a missing check is a caution about these data.
NOT_CHECKED = "the acquisition order was not checked"
NOT_ENOUGH = "not enough fields to assess"
PERMUTATIONS = 999
# The fewest fields that can be flagged, by either test and at the shared level: a perfect order of
# 5 has p = 2/120 = 0.017, of 4 2/24 = 0.083 (and no layout of 4 has a smaller Moran p).
MIN_FIELDS = 5
NEIGHBOUR_FACTOR = 1.5
SEED = 20260928


@dataclass(frozen=True)
class OrderCheck:
    """The acquisition-order check of the fields seen so far (see the module).

    ``n_fields`` counts the fields with a mean of ``readout`` (fields without
    objects, or with only missing values, have none); ``positions`` holds the
    stage position of every field seen, empty ones included, in acquisition
    order (``None`` for a field without coordinates). A test that was not run
    has ``None`` and its reason in ``reasons``.
    ``spearman_smallest_p`` is the smallest p-value the trend test could give for these
    fields in any order: at ``level`` or above, it could not have flagged them.
    """

    readout: str
    n_fields: int
    order_col: str | None = None
    stage_cols: tuple[str, str] | None = None
    spearman_rho: float | None = None
    spearman_p: float | None = None
    moran_i: float | None = None
    moran_p: float | None = None
    positions: tuple[tuple[float, float] | None, ...] = ()
    reasons: tuple[str, ...] = ()
    alpha: float = ALPHA
    spearman_smallest_p: float | None = None

    @property
    def level(self) -> float:
        """Each test's level: ``alpha`` split over the tests run (Bonferroni), so the flag
        is raised in at most about ``alpha`` of random samples."""
        tests = sum(p is not None for p in (self.spearman_p, self.moran_p))
        return self.alpha / max(1, tests)

    @property
    def trend(self) -> bool:
        """Whether the field means trend with acquisition order (Spearman p below ``level``)."""
        return self.spearman_p is not None and self.spearman_p < self.level

    @property
    def trend_assessable(self) -> bool:
        """Whether the trend test ran and could have flagged these fields in some order."""
        smallest = self.spearman_smallest_p
        return self.spearman_p is not None and (smallest is None or smallest < self.level)

    @property
    def autocorrelated(self) -> bool:
        """Whether neighbouring fields have alike means (Moran's I p below ``level``)."""
        return self.moran_p is not None and self.moran_p < self.level

    @property
    def flagged(self) -> bool:
        """Whether either test found the fields not to be a random sample."""
        return self.trend or self.autocorrelated

    def extent_share(self, n_fields: int) -> float | None:
        """Share of the stage extent of every field seen that the first ``n_fields`` covered.

        The extent is the bounding box of the positions, widened by one field
        spacing (the median nearest-neighbour distance), so that a row of a
        grid covers its share of the rows rather than no area; ``None`` with
        fewer than two distinct positions. A field without coordinates counts among the
        first ``n_fields`` and covers nothing; ``None`` when none of them has coordinates.
        """
        every, first = self._located(), self._located(max(1, int(n_fields)))
        if len(np.unique(every, axis=0)) < 2 or not len(first):
            return None
        nearest = spatial.cKDTree(every).query(every, k=2)[0][:, 1]
        spacing = float(np.median(nearest[nearest > 0])) if np.any(nearest > 0) else 0.0
        whole = np.ptp(every, axis=0) + spacing
        part = np.ptp(first, axis=0) + spacing
        return float(np.prod(part) / np.prod(whole))

    def _located(self, n_fields: int | None = None) -> np.ndarray:
        """The positions known among the first ``n_fields`` fields (default all), one a row."""
        known = [p for p in self.positions[:n_fields] if p is not None]
        return np.array(known, dtype=float).reshape(-1, 2)

    def span(self) -> str | None:
        """The stage region the fields seen cover, in stage units, or ``None`` without positions."""
        every = self._located()
        if not len(every) or self.stage_cols is None:
            return None
        low, high = every.min(axis=0), every.max(axis=0)
        return ", ".join(
            f"{column} {low_to_high(f'{low[i]:g}', f'{high[i]:g}')}"
            for i, column in enumerate(self.stage_cols)
        )

    def _found(self) -> list[str]:
        found = []
        if self.trend:
            found.append(
                f"the field means of {self.readout} trend with acquisition order (Spearman rho "
                f"{self.spearman_rho:.2f}, p = {_p(self.spearman_p)})"
            )
        if self.autocorrelated:
            found.append(
                f"neighbouring fields have alike means of {self.readout} (Moran's I "
                f"{self.moran_i:.2f}, permutation p = {_p(self.moran_p)})"
            )
        return found

    def _clear(self) -> list[str]:
        """The tests that flagged nothing, as one phrase with the threshold they were held to:
        a p of 0.037 is not "no trend", only not flagged after Bonferroni (audit 10, A21)."""
        names, values = [], []
        if self.trend_assessable and not self.trend:
            names.append("trend with acquisition order")
            values.append(f"Spearman p = {_p(self.spearman_p)}")
        if self.moran_p is not None and not self.autocorrelated:
            names.append("spatial autocorrelation")
            values.append(f"Moran's I permutation p = {_p(self.moran_p)}")
        if not names:
            return []
        threshold = f"flagged at the Bonferroni threshold of {self.level:g}"
        return [f"no {' or '.join(names)} {threshold} ({'; '.join(values)})"]

    def _untested(self) -> list[str]:
        """Why a test was not run, or could not have flagged these fields."""
        if self.spearman_p is None or self.trend_assessable:
            return list(self.reasons)
        ties = (
            f"{NOT_ENOUGH} a trend with acquisition order (with the ties here p "
            f"cannot be below {_p(self.spearman_smallest_p)}, and the threshold is {self.level:g})"
        )
        return [ties, *self.reasons]

    def caution(self, *, rare: bool = False, stop_after: int | None = None) -> str:
        """The sentence printed beside a stop: what was flagged, or the assumption it rests on.

        ``rare`` adds what a rare-state rule's stop rests on: the stage region
        the fields cover (the share of the acquired fields' extent covered by
        the first ``stop_after`` fields, in a report) and exchangeable fields.
        """
        fields = count(self.n_fields, "field")
        if self.flagged:
            # Alike neighbours bias a mean only when the positions were not drawn at
            # random (a raster, a region); a trend with the order biases it as acquired.
            condition = "" if self.trend else "unless the positions were chosen at random, "
            text = (
                f"caution: {' and '.join(self._found())} over {fields}, so {condition}the "
                "fields may not represent the well and this stop can be early (a flag, not a "
                "veto; image fields in a random or dispersed order)"
            )
        else:
            tested = self._clear()
            head = f"order check: {' and '.join(tested)} over {fields}" if tested else ""
            reasons = "; ".join(self._untested())
            head = "; ".join(part for part in (head, reasons and f"not tested: {reasons}") if part)
            text = f"{head}; still {RANDOM_SAMPLE_ASSUMPTION}" if head else RANDOM_SAMPLE_ASSUMPTION
        if rare:
            text += f"; {self._coverage(stop_after)}"
        return text

    def _coverage(self, stop_after: int | None) -> str:
        """Where a rare-state stop has looked: the stage extent covered, then the assumption."""
        if stop_after is not None:
            share = self.extent_share(stop_after)
            if share is not None:
                return (
                    f"the {count(stop_after, 'field')} up to the recorded stop covered "
                    f"{percent(share)} of the stage extent of the acquired fields; it "
                    f"{RARE_ASSUMPTION}"
                )
        span = self.span()
        if span is not None:
            return f"the fields so far cover the stage at {span}; it {RARE_ASSUMPTION}"
        return f"it {RARE_ASSUMPTION}"


def order_caveat(text: str) -> str:
    """A stop's order caveat (``OrderCheck.caution``) by its kind (``_style.Assumption``).

    When the check ran and found nothing (``order check: no trend ...; still
    treats ...``), the random-sample assumption is a standing one: an
    ``Assumption``. A flag (``caution: ...``) is a caution about these data, and
    so is the assumption stated alone or with ``not tested`` only: no test ran,
    and the sentence says so (``NOT_CHECKED``).
    """
    if text.startswith("order check:"):
        return assumption(text.replace("; still treats", "; every stop still treats", 1))
    if text.startswith(("treats", "it treats")):
        return f"{NOT_CHECKED}, so every stop {text.removeprefix('it ')}"
    if text.startswith("not tested:"):
        return f"{NOT_CHECKED} ({text})"
    return text


def _p(value: float | None) -> str:
    """A p-value with two significant digits."""
    return "undefined" if value is None else f"{value:.2g}"


def _field_means(data: ValidatedInput, readout: str) -> np.ndarray:
    """The mean of ``readout`` in each field of ``data.fovs`` (NaN without a finite value)."""
    values = data.objects[readout].to_numpy(dtype=float)
    return np.array([part.mean() if len(part) else np.nan for part in fov_values(data, values)])


def _order_ranks(fovs: pd.DataFrame, order_col: str | None) -> np.ndarray:
    """Each field's rank in acquisition order: its column, else the order the fields arrived."""
    if order_col is None or order_col not in fovs.columns:
        return np.arange(len(fovs), dtype=float)
    return fovs[order_col].reset_index(drop=True).rank(method="average").to_numpy(dtype=float)


def _too_few(means: np.ndarray) -> str:
    """Why neither test can assess these fields: too few with a mean; '' when there are enough."""
    n = int(np.isfinite(means).sum())
    return "" if n >= MIN_FIELDS else f"{NOT_ENOUGH} ({n} with a mean, {MIN_FIELDS} needed)"


def _alike(means: np.ndarray) -> bool:
    """Whether the field means are equal up to rounding (a constant readout)."""
    return spread_is_zero(float(np.std(means)), means)


def _trend(means: np.ndarray, ranks: np.ndarray) -> tuple[dict[str, float], str]:
    """The trend test over the fields with a mean (its ``OrderCheck`` values), or why not."""
    keep = np.isfinite(means)
    if few := _too_few(means):
        return {}, few
    means, ranks = means[keep], ranks[keep]
    if _alike(means):
        return {}, "the field means do not vary"
    if np.isnan(ranks).any():
        return {}, "some fields have no acquisition order"
    if np.ptp(ranks) == 0:
        return {}, "the acquisition order does not vary"
    rho, p = spearman(ranks, means)
    smallest = smallest_spearman_p(ranks, means)
    return {"spearman_rho": rho, "spearman_p": p, "spearman_smallest_p": smallest}, ""


def _positions(fovs: pd.DataFrame, stage_cols: tuple[str, str]) -> np.ndarray | None:
    """The stage position of each field (NaN where a coordinate is missing), or ``None``."""
    if any(column not in fovs.columns for column in stage_cols):
        return None
    return stage_matrix(fovs, stage_cols, missing="keep")


def _moran(means: np.ndarray, positions: np.ndarray) -> tuple[float | None, float | None, str]:
    """Moran's I of the field means between neighbours and its permutation p-value, or why not.

    Fields are put in a canonical order (by position, then mean) before the
    permutations are drawn, so the p-value depends on the fields seen, never on
    the order in which they arrived.
    """
    keep = np.isfinite(means) & np.isfinite(positions).all(axis=1)
    if few := _too_few(means):
        return None, None, few
    if keep.sum() < MIN_FIELDS:
        located = f"{keep.sum()} with a mean and a stage position, {MIN_FIELDS} needed"
        return None, None, f"{NOT_ENOUGH} spatial autocorrelation ({located})"
    values, where = means[keep], positions[keep]
    canonical = np.lexsort((values, where[:, 1], where[:, 0]))
    values, where = values[canonical], where[canonical]
    z = values - values.mean()
    if _alike(values):
        return None, None, "the field means do not vary"
    tree = spatial.cKDTree(where)
    nearest = tree.query(where, k=2)[0][:, 1]
    reach = NEIGHBOUR_FACTOR * float(np.median(nearest))
    pairs = tree.query_pairs(reach, output_type="ndarray")
    if not len(pairs):
        return None, None, "no two fields are stage neighbours"
    n = len(z)
    weights = sparse.coo_matrix(
        (
            np.ones(2 * len(pairs)),
            (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()

    def moran(z_values: np.ndarray) -> np.ndarray:
        # One row per arrangement: n / S0 * z'Wz / z'z, S0 the number of ordered neighbour pairs.
        cross = (np.asarray(weights @ z_values.T).T * z_values).sum(axis=-1)
        return n / (2 * len(pairs)) * cross / (z_values**2).sum(axis=-1)

    observed = float(moran(z[None, :])[0])
    rng = np.random.default_rng(SEED)
    shuffled = rng.permuted(np.tile(z, (PERMUTATIONS, 1)), axis=1)
    as_large = int((moran(shuffled) >= observed - 1e-12).sum())
    return observed, monte_carlo_p(as_large, PERMUTATIONS), ""


def check_acquisition_order(
    data: ValidatedInput,
    readout: str,
    *,
    order_col: str | None = None,
    stage_cols: Sequence[str] | None = None,
) -> OrderCheck:
    """The acquisition-order check of the fields in ``data`` (one analysis group; see the module).

    ``data.fovs`` lists the fields in acquisition order (a visible prefix, live
    or replayed); ``order_col`` names the acquisition-order column (without it
    in the FOV table, the order of the rows is the order), ``stage_cols`` the
    two stage-coordinate columns. With neither, nothing is tested and the
    caution is the assumption alone.
    """
    if readout not in data.objects.columns:
        raise ValueError(f"the readout {readout!r} is not a column of the observations")
    if stage_cols is not None:
        if isinstance(stage_cols, str) or len(tuple(stage_cols)) != 2:
            raise TypeError("stage_cols must be two column names")
        stage_cols = tuple(stage_cols)
    means = _field_means(data, readout)
    reasons: list[str] = []
    found: dict[str, object] = {}
    if order_col is not None:
        trend, reason = _trend(means, _order_ranks(data.fovs, order_col))
        found.update(trend)
        if reason:
            reasons.append(reason)
    positions: tuple[tuple[float, float] | None, ...] = ()
    if stage_cols is not None:
        where = _positions(data.fovs, stage_cols)
        if where is None:
            reasons.append("the stage columns are not in the FOV table")
        else:
            known = np.isfinite(where).all(axis=1)
            positions = tuple(
                (float(x), float(y)) if here else None
                for (x, y), here in zip(where, known, strict=True)
            )
            moran_i, moran_p, reason = _moran(means, where)
            found.update(moran_i=moran_i, moran_p=moran_p)
            if reason and reason not in reasons:
                reasons.append(reason)
    return OrderCheck(
        readout=readout,
        n_fields=int(np.isfinite(means).sum()),
        order_col=order_col,
        stage_cols=stage_cols,
        positions=positions,
        reasons=tuple(reasons),
        **found,
    )


__all__ = [
    "ALPHA",
    "NOT_CHECKED",
    "PERMUTATIONS",
    "RANDOM_SAMPLE_ASSUMPTION",
    "RARE_ASSUMPTION",
    "OrderCheck",
    "check_acquisition_order",
    "order_caveat",
]
