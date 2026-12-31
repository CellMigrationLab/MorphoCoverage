"""Each feature against the control, for “Did I image enough?” and the plan (private;
``retrospective``, ``_answers``).

The report is neutral (owner, 2026-10-01): the readout is what optimise and live target, not the
report's answer, so every feature gets the same contrast, without its cell-level test
(``condition_contrast(cell_test=False)``, the slow part, read in “Do the features differ between
conditions?”). What the fields of each say is in ``ResultAnswers`` (``_answers``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._parallel import UNITS_PER_WORKER, map_units
from .._progress import stage, steps
from ..sampling_unit.contrast import contrasts_by_feature
from ._setup_parts import report_jobs

# Features compared in one job, their tables checked once: few enough to say how far it is.
FEATURES_A_JOB = 20

if TYPE_CHECKING:
    from .setup import Setup


@dataclass(frozen=True)
class FeatureEnough:
    """The contrast of each feature, in the order of the page."""

    contrasts: dict[str, Any]


def in_order(features: Sequence[str], discovery: Any) -> list[str]:
    """``features`` in the order of the page: that of the discovery (reproducible across repeats
    first, then the candidates by |d|), the rest after them as declared."""
    ranking = getattr(discovery, "ranking", None)
    if ranking is None or "feature" not in ranking:
        return list(features)
    first = [f for f in ranking["feature"] if f in set(features)]
    return list(dict.fromkeys([*first, *features]))


def feature_contrasts(
    prepared: pd.DataFrame, fovs: pd.DataFrame, features: list[str], setup: Setup
) -> list[Any]:
    """Some features against the control, their sampling only (no cell-level test)."""
    return list(
        contrasts_by_feature(
            prepared,
            fovs,
            {feature: setup.scale_of(feature) for feature in features},
            **setup.contrast_arguments,
            random_state=setup.random_state,
            fields_independent=setup.fields_independent,
            object_counts=(),
            cell_test=False,
            **setup.common,
        )
    )


def every_contrast(
    prepared: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, discovery: Any = None
) -> dict[str, Any]:
    """The contrast of every declared feature, none with one feature or no control;
    ``prepared`` holds the values they read (normalised as declared)."""
    features = list(setup.columns)
    if len(features) < 2 or not setup.compares:
        return {}
    ordered = in_order(features, discovery)
    # One light contrast per feature, in worker processes when the setup allows them; the
    # tables are checked once for the few features of one job.
    stage("was enough imaged? One measurement after the other")
    workers = report_jobs(setup)
    size = min(FEATURES_A_JOB, -(-len(ordered) // (workers * UNITS_PER_WORKER)))
    parts = [ordered[first : first + size] for first in range(0, len(ordered), size)]
    jobs = [(prepared, fovs, part, setup) for part in parts]
    said = steps("measurement", len(ordered))
    found = map_units(
        feature_contrasts, jobs, workers, done=lambda n: said(min(n * size, len(ordered)))
    )
    return dict(zip(ordered, [c for part in found for c in part], strict=True))


def enough_by_feature(contrasts: dict[str, Any], discovery: Any = None) -> FeatureEnough | None:
    """The ``contrasts`` (``every_contrast``) as "Did I image enough?" reads them, or ``None``
    with no interval for any."""
    if not any(c.table["d_low"].notna().any() for c in contrasts.values()):
        return None  # no feature with an interval
    # Each feature's p-values across repeats are the discovery's, one test each.
    from ._families import shared_family

    return FeatureEnough({f: shared_family(c, discovery, f) for f, c in contrasts.items()})
