"""The fields a live rule needs before it may say "enough" (private).

A rule that counts cells can meet its limit in the first field, although fields vary much more
than cells: replayed on real wells, it then stopped up to 12% off the mean of all fields. So no
rule of a live session says "enough" before ``Setup.min_fovs`` fields of a group (owner, 26
December 2026; default ``_stopping_settings.MIN_FOVS``). A number of fields the user chose
himself (``FixedFOVStrategy``) is his own and is kept as given. A replay (``optimise``,
``benchmark``) still shows what each rule says alone.

Shared-private: ``held`` is used by ``workflows._live_order`` and ``_live_repeats``, the others
by the text of a live session.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from ..evidence import Evidence
from ..results import Decision, StrategyResult

# In the diagnostics of a result held back: the fields it waits for.
_WAITS_FOR = "live_min_fovs"


def held(results: Iterable[StrategyResult], least: int) -> list[StrategyResult]:
    """``results`` with every "enough" given before ``least`` fields as "not yet"."""
    return [_held(result, least) for result in results]


def _held(result: StrategyResult, least: int) -> StrategyResult:
    early = result.n_fovs is not None and result.n_fovs < least
    if not early or result.rule_decision is not Decision.STOP or chosen_fields(result) is not None:
        return result

    def later(decision: Decision | None) -> Decision | None:
        return Decision.CONTINUE if decision is Decision.STOP else decision

    evidence = result.evidence
    return replace(
        result,
        decision=later(result.decision),
        component_decisions={c: later(d) for c, d in result.component_decisions.items()},
        evidence=Evidence(evidence.quantities, {**evidence.diagnostics, _WAITS_FOR: least}),
    )


def chosen_fields(result: StrategyResult) -> int | None:
    """The number of fields the user chose, when that is all the rule reads."""
    found = [policy.get("parameters", {}) for policy in result.configuration.get("policies", [])]
    if not found or any(policy.get("effort") != "n_fovs" for policy in found):
        return None
    return max(int(policy["target"]) for policy in found)


def waits_for(result: StrategyResult) -> int | None:
    """The fields a rule that was held back waits for (``None``: it was not)."""
    return result.evidence.diagnostics.get(_WAITS_FOR)


__all__ = ["chosen_fields", "held", "waits_for"]
