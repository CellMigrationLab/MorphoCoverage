"""The watched rules of a live session, judged apart from those that decide (private).

A field is added once the deciding rules have read it; only then do the watched rules read it,
each on its own. One that cannot (a column or a feature it needs is not there) gives a
``NoAnswer`` beside the others, never an error: a rule only shown can stop neither the
acquisition nor the rules that decide. It is asked again at the next field, on every field so far.

Shared-private: ``WatchedRules`` is used by ``workflows._live_order``, ``NoAnswer`` and
``no_answer`` by the text and the record of a live session.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..evaluator import IncrementalReplay
from ..evidence import Evidence
from ..objectives import ObjectiveConfig
from ..online import _GroupSession, _visible_part
from ..order_check import OrderCheck
from ..results import StrategyResult
from ..strategies.base import SamplingStrategy


@dataclass(frozen=True)
class NoAnswer(StrategyResult):
    """The result of a watched rule that could not read the fields: no decision, and why."""

    reason: str = ""

    def explain(self, order_check: OrderCheck | None = None) -> str:
        """``no answer: `` and the reason."""
        return f"no answer: {self.reason}"


def no_answer(result: StrategyResult) -> str:
    """``no answer: ...`` for a rule that gave none, else ``""``."""
    return result.explain() if isinstance(result, NoAnswer) else ""


class WatchedRules:
    """The watched ``rules`` of one session, each with its own state in every group."""

    def __init__(self, rules: Sequence[SamplingStrategy], objective: ObjectiveConfig) -> None:
        self.rules = tuple(rules)
        self.objective = objective
        self._replays: dict[tuple[tuple, str], IncrementalReplay] = {}

    def judge(self, added: _GroupSession, beside: StrategyResult) -> list[StrategyResult]:
        """One result per rule on the group ``added`` to, its newest field included; ``beside``
        is a deciding rule's result on the same fields."""
        return [self._judged(rule, added, beside) for rule in self.rules]

    def _judged(
        self, rule: SamplingStrategy, added: _GroupSession, beside: StrategyResult
    ) -> StrategyResult:
        key = (tuple(beside.group.values()), rule.config_id)
        replay = self._replays.pop(key, None)  # kept again only once it has read the field
        try:
            if replay is None:
                replay = self._caught_up(rule, added, beside)
            new = _visible_part(added.newest)
            result = replay.step(new, added.visible, record=True, setup_seconds=0.0)
            assert result is not None
        except Exception as error:  # noqa: BLE001  # fallback: said beside the rule
            reason = " ".join(str(error).split()) or type(error).__name__
            return NoAnswer(
                strategy=rule.name,
                config_id=rule.config_id,
                objective=self.objective,
                evidence=Evidence({}),
                decision=None,
                n_fovs=beside.n_fovs,
                n_observations=beside.n_observations,
                observation_unit=beside.observation_unit,
                observation_unit_declared=beside.observation_unit_declared,
                group=beside.group,
                parameters=dict(rule.parameters),
                configuration=rule.configuration,
                feature_cols=beside.feature_cols,
                fov_key=beside.fov_key,
                reason=reason,
            )
        self._replays[key] = replay
        return result

    def _caught_up(
        self, rule: SamplingStrategy, added: _GroupSession, beside: StrategyResult
    ) -> IncrementalReplay:
        """The rule's state after every field of the group but the newest."""
        first, *_ = parts = [_visible_part(part) for part in added.parts]
        group = dict(beside.group)
        replay = IncrementalReplay(rule, first, objective=self.objective, group=group)
        for part in parts[:-1]:
            replay.step(part, added.visible, record=False, setup_seconds=0.0)
        return replay


__all__ = ["NoAnswer", "WatchedRules", "no_answer"]
