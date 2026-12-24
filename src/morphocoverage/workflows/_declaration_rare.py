"""The rare phenotype's and the novelty rule's sentences of a ``Setup``'s declaration
(private; split out of ``_declaration`` to keep it under 600 lines, no behaviour change).

Shared-private: used by ``_declaration``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._caveats import assumption
from .._wording import count, rate
from ..retrospective.report import NO_FIELD
from ..statistics import fovs_to_detect

if TYPE_CHECKING:
    from ..objectives import RareTarget
    from .setup import Setup


# In place of the stopping rules, the order check and the live decision (owner, 2026-12-23).
NO_RULES = f"Stopping rules and live decision: {NO_FIELD}."


def _labels_as_right(units: str) -> str:
    """That the declared labels are taken as right, with an example (owner, 2026-12-24;
    1 - 0.99**40 = 33%, docs/advanced/optimise/sampling_objectives.md)."""
    return (
        f"taken as right: with 40 {units} a field, 1 wrong label in 100 {units} makes a third of "
        "the fields without the phenotype count as positive"
    )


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
    line = (
        f"Rare phenotype: {target.phenotype}, present in {_shares(setup, target)}, to be seen "
        f"in at least {count(fields, 'field')} with "
        f"{rate(target.detection_probability)} probability."
    )
    if not in_fields:
        return f"{line} The fields to see it are not assessed: no field recorded."
    if target.fov_incidence is not None:
        needed = fovs_to_detect(target.fov_incidence, target.detection_probability, fields)
        line += (
            f" At that field incidence the binomial plan asks for {needed} independent "
            "representative fields; fields that cluster the state need more."
        )
    elif setup.rare_label is not None:
        line += (
            " The fields to see it are counted from the share of fields holding it in the "
            "data (“Did I sample enough?”); object prevalence is never converted to "
            "field incidence."
        )
    else:
        line += (
            " Without a field incidence or a label, no field count is planned: object "
            "prevalence is never converted to field incidence."
        )
    if setup.rare_label is not None:
        line += (
            f" Judged with the label column {setup.rare_label!r}: in the report from the "
            "fields acquired (“Did I sample enough?”), on held-back fields by optimise "
            "and benchmark; the report also shows its clustering in few fields. "
            f"The labels are {_labels_as_right(setup.unit_words)}."
        )
    else:
        line += " No label column: stated and planned for, not judged on held-back fields."
    return line


def _judged_short(setup: Setup) -> str:
    """How the declared labels are used, as a clause; nothing without a label column."""
    if setup.rare_label is None:
        return ""
    return (
        f"; judged on held-back fields with the label {setup.rare_label!r}; the labels are "
        f"{_labels_as_right(setup.unit_words)}"
    )


def rare_short(setup: Setup, in_fields: bool = True) -> tuple[str | None, list[str]]:
    """The rare phenotype in one line, and its caveats (``in_fields`` as for ``rare_line``)."""
    target = setup.rare
    if target is None:
        # An option left at its default is a standing note, not a caution about the data.
        return None, [
            assumption(
                "no rare phenotype declared (rare), so no answer says whether a rare state was "
                "sampled enough"
            )
        ]
    line = (
        f"Rare phenotype: {target.phenotype} in {_shares(setup, target)}, to be seen in at least "
        f"{count(target.min_fov_occurrences, 'field')} with "
        f"{rate(target.detection_probability)} probability"
    )
    if not in_fields:
        return f"{line}; the fields to see it are not assessed: no field recorded.", []
    cautions = []
    if target.fov_incidence is not None:
        needed = fovs_to_detect(
            target.fov_incidence, target.detection_probability, target.min_fov_occurrences
        )
        line += f"; the binomial plan asks for {needed} representative fields"
    elif setup.rare_label is not None:
        line += "; the fields to see it are counted from the data"
    if setup.rare_label is None:
        cautions.append(
            "no rare_label column: the rare phenotype is not judged on held-back fields"
        )
    return f"{line}{_judged_short(setup)}.", cautions


def novelty_line(setup: Setup, in_fields: bool = True) -> str:
    """The novelty-bound rule the report judges, and the "seen in few fields" count."""
    few = (
        f"A state that fewer than {setup.resolved_few_fovs} other fields show is counted as "
        "seen in few fields (few_fovs)."
    )
    if not in_fields:
        return f"Novelty: new as defined above. {few}"
    if setup.novelty_target is None:
        return (
            "Novelty: 'Would one more field show something new?' is answered without a "
            "target (novelty_target=None), and no novelty rule is added to 'Did I sample "
            f"enough?'. {few}"
        )
    target = rate(setup.novelty_target)
    if setup.novelty_rule_declared:
        judged = (
            "judged once in the report"
            if set(setup.features) == set(setup.columns)
            else "judged in the report on the readout and the features, as live, so the "
            "next-field answer states no target"
        )
        return (
            "Novelty rule: the upper bound of the chance that one more field shows something "
            f"new at most {target} (novelty_target) is one of the stopping rules (rules): run "
            f"live, calibrated by optimise and benchmark, and {judged}. {few}"
        )
    return (
        "Report-only rule: with this definition of new, 'Did I sample enough?' also "
        "judges whether the chance that one more field shows something new is at most "
        f"{target} (its upper bound; novelty_target). It is not one of "
        "the stopping rules (rules): the live decision does not run it, and optimise "
        f"and benchmark do not calibrate it. {few}"
    )


def novelty_short(setup: Setup, in_fields: bool = True) -> str:
    """The novelty rule in one line."""
    few = f"; seen in few fields: fewer than {setup.resolved_few_fovs} other fields"
    if not in_fields:
        return f"Novelty: as defined{few}."
    if setup.novelty_target is None:
        return f"Novelty: answered without a target (novelty_target=None){few}."
    target = rate(setup.novelty_target)
    if setup.novelty_rule_declared:
        return f"Novelty rule: nothing new ≤{target} is one of the stopping rules{few}."
    return (
        f"Report-only rule: nothing new ≤{target}, judged by the report only (not live, not "
        f"calibrated by optimise and benchmark){few}."
    )


__all__ = ["NO_RULES", "novelty_line", "novelty_short", "rare_line", "rare_short"]
