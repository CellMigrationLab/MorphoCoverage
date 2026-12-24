"""The stopping rules and the outcome criteria a ``Setup`` makes (private, split out of
``workflows.setup``, whose methods of the same purpose call these).

Shared-private: used by ``workflows.setup``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._wording import count, rate
from ..outcomes import RareStateDetected, RelativeMeanError
from ..retrospective.criteria import OutcomeCriterion
from ..schema import OBJECT_LIKE_UNITS, resolve_observation_unit
from ..strategies import ScalarPrecisionStrategy, SupportNoveltyStrategy
from ..strategies.base import SamplingStrategy
from ..strategies.support_novelty import UPPER_QUANTITY

if TYPE_CHECKING:
    from .setup import Setup


def judged_criteria(setup: Setup) -> list[OutcomeCriterion]:
    """``Setup.criteria``, where it is described."""
    criteria = [
        OutcomeCriterion(
            RelativeMeanError(setup.readout),
            tolerance,
            "lower_is_better",
            f"the mean of {setup.readout} within {rate(tolerance)}",
        )
        for tolerance in (setup.tolerances if setup.mean_target else ())
    ]
    criteria += list(setup.fingerprint)
    if setup.rare is not None and setup.rare_label is not None:
        fields = setup.rare.min_fov_occurrences
        criteria.append(
            OutcomeCriterion(
                RareStateDetected(setup.rare_label, fields),
                1.0,
                "higher_is_better",
                f"{setup.rare_label} seen in at least {count(fields, 'field')}",
            )
        )
    return criteria


def novelty_bound_rule(setup: Setup) -> SupportNoveltyStrategy | None:
    """``Setup.novelty_rule``, where it is described."""
    if setup.novelty is None or setup.novelty_target is None:
        return None
    novelty = setup.novelty
    return SupportNoveltyStrategy(
        novelty.epsilon,
        setup.novelty_target,
        novelty.min_other_fovs,
        novelty.transform,
        novelty.min_fovs,
        novelty.min_novel_observations,
        UPPER_QUANTITY,
        novelty.confidence,
    )


def resolved_rules(setup: Setup) -> tuple[SamplingStrategy, ...]:
    """``Setup.stopping_rules``, where it is described."""
    if setup.rules is not None:
        return setup.rules
    if not setup.mean_target:  # the mean-precision rules read the readout's tolerance
        return ()
    target = setup.tolerances[0]
    per_fov = ScalarPrecisionStrategy(setup.readout, target, "fov", "upper_95")
    if resolve_observation_unit(setup.observation_unit)[0] not in OBJECT_LIKE_UNITS:
        return (per_fov,)
    return (ScalarPrecisionStrategy(setup.readout, target, "object", "upper_95"), per_fov)


__all__ = ["judged_criteria", "novelty_bound_rule", "resolved_rules"]
