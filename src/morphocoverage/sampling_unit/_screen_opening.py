"""The opening the feature screens share (private).

``feature_discovery`` and ``feature_ranking`` check their arguments, pair the biological
repeats (a lean table through its field identifier, as the validator reads it), validate the
tables and describe the analysis groups in the same order, with the same refusals: this module
is that one routine (ADR 0014 S2), so the two screens cannot drift apart.

Shared-private: ``ScreenRequest`` and ``screen_opening`` are used by ``discovery`` and
``ranking``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import pandas as pd

from .._acquisition import ACQUISITION, acquisition_identity
from .._checks import is_number
from .._control import check_comparisons
from .._repeat_alias import refuse_repeat_alias
from .._repeat_groups import pair_by_repeat_group
from ..metadata import column_names
from ..schema import ValidatedInput
from ._common import groups, validated
from ._groups import Described
from ._units import check_arguments, describe_groups, resolve_columns


@dataclass(frozen=True)
class ScreenRequest:
    """The arguments a feature screen was given, as given (see ``feature_ranking``)."""

    features: Sequence[str]
    control: Mapping[str, Any] | None
    condition_col: str
    repeat_col: str | None
    technical_col: str | None
    n_permutations: int
    alpha: float
    random_state: int
    fov_col: str | None
    group_cols: Sequence[str] | None
    observation_unit: str | None
    comparisons: Sequence[tuple[Any, Any]] | None
    fields_independent: bool = False


class ScreenOpening(NamedTuple):
    """What a feature screen reads once its arguments are checked."""

    data: ValidatedInput
    features: list[str]
    comparisons: tuple[tuple[Any, Any], ...] | None
    n_permutations: int
    random_state: int
    repeat_col: str | None
    technical_col: str | None
    all_groups: list[tuple[dict[str, Any], ValidatedInput]]
    described: Described

    def compared(self, request: ScreenRequest) -> dict[str, Any]:
        """The settings that say what was compared: the acquisition, the features, the control
        or the comparisons, and the columns read."""
        return {
            ACQUISITION: acquisition_identity(self.data),
            "features": self.features,
            "n_features": len(self.features),
            "control": dict(request.control or {}),
            "comparisons": list(self.comparisons or []),
            "condition_col": request.condition_col,
            "repeat_col": self.repeat_col,
        }


def screen_opening(
    objects: pd.DataFrame, fovs: pd.DataFrame, request: ScreenRequest
) -> ScreenOpening:
    """Check ``request``, pair the repeats by ``repeat_group`` (with the screen's own
    ``fov_col`` and ``group_cols``), validate the tables and describe the analysis groups.
    Every refusal is raised in the order the screens always raised them."""
    # The grouping declaration read once (it may be a generator), and the same tuple paired
    # and validated.
    r = replace(request, group_cols=column_names(request.group_cols, "group_cols"))
    refuse_repeat_alias(control=r.control, repeat_col=r.repeat_col)
    objects, fovs, repeat_col, _ = pair_by_repeat_group(
        objects, fovs, r.repeat_col, r.condition_col, r.control, field=(r.fov_col, r.group_cols)
    )
    features = list(dict.fromkeys(column_names(r.features, "features")))
    if not features:
        raise ValueError("features must name at least one column")
    comparisons = check_comparisons(r.comparisons) if r.comparisons is not None else None
    n_permutations, random_state = check_arguments(
        r.control,
        r.condition_col,
        r.n_permutations,
        r.random_state,
        r.fields_independent,
        comparisons,
    )
    if not is_number(r.alpha) or not 0 < r.alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    data = validated(objects, fovs, features, r.fov_col, r.group_cols, r.observation_unit)
    repeat_col, technical_col = resolve_columns(
        data, r.condition_col, repeat_col, r.technical_col, r.control
    )
    all_groups = groups(data)
    described = describe_groups(all_groups, r.condition_col, repeat_col, r.control, comparisons)
    return ScreenOpening(
        data,
        features,
        comparisons,
        n_permutations,
        random_state,
        repeat_col,
        technical_col,
        all_groups,
        described,
    )


__all__ = ["ScreenOpening", "ScreenRequest", "screen_opening"]
