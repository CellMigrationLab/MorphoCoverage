"""The rare phenotype's and the novelty rule's sentences of a ``Setup``'s declaration
(private; split out of ``_declaration`` to keep it under 600 lines, no behaviour change).

Shared-private: used by ``_declaration``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._caveats import assumption
from .._wording import count, rate
from ..retrospective.report import NO_FIELD
from ..sampling_unit._text_bank import section
from ..statistics import fovs_to_detect

if TYPE_CHECKING:
    from ..objectives import RareTarget
    from .setup import Setup

TEXT = section("declared")


# In place of the stopping rules, the order check and the live decision (owner, 2026-12-23).
NO_RULES = f"Stopping rules and live decision: {NO_FIELD}."


def _labels_as_right(units: str) -> str:
    """That the declared labels are taken as right, with an example (owner, 2026-12-24;
    1 - 0.99**40 = 33%, docs/advanced/optimise/sampling_objectives.md)."""
    return TEXT.rare["labels as right"].format(many=units)


def _shares(setup: Setup, target: RareTarget) -> str:
    """Where the phenotype is present: its share of the observations, of the fields, or both."""
    parts = []
    if target.object_prevalence is not None:
        parts.append(f"{rate(target.object_prevalence)} of {setup.unit_words}")
    if target.fov_incidence is not None:
        parts.append(f"{rate(target.fov_incidence)} of fields")
    return " and ".join(parts)


def rare_line(setup: Setup, in_fields: bool = True) -> str:
    """The rare phenotype declared, in the full declaration's sentences (``in_fields=False``: no
    field was recorded, so none is planned)."""
    target = setup.rare
    assert target is not None
    fields = target.min_fov_occurrences
    line = TEXT.rare["text"].format(
        name=target.phenotype,
        shares=_shares(setup, target),
        fields=count(fields, "field"),
        probability=rate(target.detection_probability),
    )
    if not in_fields:
        return TEXT.rare["no field"].format(line=line)
    if target.fov_incidence is not None:
        needed = fovs_to_detect(target.fov_incidence, target.detection_probability, fields)
        line += " " + TEXT.rare["incidence"].format(needed=needed)
    elif setup.rare_label is not None:
        line += " " + TEXT.rare["counted"]
    else:
        line += " " + TEXT.rare["no plan"]
    if setup.rare_label is not None:
        line += " " + TEXT.rare["label"].format(
            label=setup.rare_label, right=_labels_as_right(setup.unit_words)
        )
    else:
        line += TEXT.rare["no label"]
    return line


def _judged_short(setup: Setup) -> str:
    """How the declared labels are used, as a clause; nothing without a label column."""
    if setup.rare_label is None:
        return ""
    return TEXT.rare["judged, short"].format(
        label=setup.rare_label, right=_labels_as_right(setup.unit_words)
    )


def rare_short(setup: Setup, in_fields: bool = True) -> tuple[str | None, list[str]]:
    """The rare phenotype in one line, and its caveats (``in_fields`` as for ``rare_line``)."""
    target = setup.rare
    if target is None:
        # An option left at its default is a standing note, not a caution about the data.
        return None, [assumption(TEXT.rare["not declared, short"])]
    line = TEXT.rare["short"].format(
        name=target.phenotype,
        shares=_shares(setup, target),
        fields=count(target.min_fov_occurrences, "field"),
        probability=rate(target.detection_probability),
    )
    if not in_fields:
        return TEXT.rare["no field, short"].format(line=line), []
    cautions = []
    if target.fov_incidence is not None:
        needed = fovs_to_detect(
            target.fov_incidence, target.detection_probability, target.min_fov_occurrences
        )
        line += TEXT.rare["incidence, short"].format(needed=needed)
    elif setup.rare_label is not None:
        line += TEXT.rare["counted, short"]
    if setup.rare_label is None:
        cautions.append(TEXT.rare["no label, short"])
    return f"{line}{_judged_short(setup)}.", cautions


def novelty_line(setup: Setup, in_fields: bool = True) -> str:
    """The novelty-bound rule the report judges, and the "seen in few fields" count."""
    few = TEXT.novelty["few"].format(few=setup.resolved_few_fovs)
    if not in_fields:
        return f"Novelty: new as defined above. {few}"
    if setup.novelty_target is None:
        return TEXT.novelty["no target"].format(few=few)
    target = rate(setup.novelty_target)
    if setup.novelty_rule_declared:
        judged = (
            "judged once in the report"
            if set(setup.features) == set(setup.columns)
            else TEXT.novelty["judged, live"]
        )
        return TEXT.novelty["rule"].format(target=target, judged=judged, few=few)
    return TEXT.novelty["report only"].format(target=target, few=few)


def novelty_short(setup: Setup, in_fields: bool = True) -> str:
    """The novelty rule in one line."""
    few = TEXT.novelty["few, short"].format(few=setup.resolved_few_fovs)
    if not in_fields:
        return f"Novelty: as defined{few}."
    if setup.novelty_target is None:
        return TEXT.novelty["no target, short"].format(few=few)
    target = rate(setup.novelty_target)
    if setup.novelty_rule_declared:
        return TEXT.novelty["rule, short"].format(target=target, few=few)
    return TEXT.novelty["report only, short"].format(target=target, few=few)
