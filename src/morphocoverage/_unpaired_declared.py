"""The design the user declares, ``Setup(design=...)`` (MorphoBricks-Spec ADR 0017), in words.

``"paired"``, the default: a condition is tested against the control of the same biological
repeat. ``"unpaired"``: each condition comes from different biological repeats than its control,
as in a tissue microarray where each patient gives one condition; the biological-repeat means of
the two are compared by Welch's t-test (``sampling_unit.unpaired_contrast``). The design is
never inferred from the tables. This module holds the two values, the reason codes a declared
unpaired design gives what it cannot assess, and the words said of it everywhere, once.
"""

from __future__ import annotations

from ._condition_ids import PairingRefused
from ._unpaired import UNPAIRED
from ._wording import count
from .metadata import REPEAT_GROUP_COLUMN

PAIRED, UNPAIRED_DESIGN = "paired", "unpaired"
DESIGNS = (PAIRED, UNPAIRED_DESIGN)
NEEDS_PAIRED_DESIGN = "needs_paired_design"
REPEAT_IN_BOTH_ARMS = "unpaired_repeat_in_both_arms"
WITHOUT_REPEAT_GROUP = "unpaired_without_repeat_group"
_DECLARED_CODES = (NEEDS_PAIRED_DESIGN, WITHOUT_REPEAT_GROUP)

DESIGN_LINE = (
    'Design: unpaired, declared (design = "unpaired"): each condition comes from different '
    "biological repeats than its control, so their biological-repeat means are compared by "
    "Welch's t-test."
)
# What reads "the control of the same biological repeat" under the declared design (UD7).
NOT_UNDER_UNPAIRED = (
    f"not assessed under the unpaired design ({NEEDS_PAIRED_DESIGN}): it reads the control of "
    "the same biological repeat, which an unpaired design does not have"
)
INFLUENCE_UNDER_UNPAIRED = f"influence {NOT_UNDER_UNPAIRED}"
INFLUENCE_KEY = "influence_unpaired"  # an inspection's setting: influence not assessed, why
# Added to the check of a paired run whose data pair nothing (UD2).
DECLARE_UNPAIRED = (
    "If the biological repeats are different individuals for each condition, declare "
    'design = "unpaired": the biological-repeat means are then compared by Welch\'s t-test.'
)


def check_design(design: object) -> None:
    """Refuse a ``design`` that is neither of ``DESIGNS``."""
    if not isinstance(design, str) or design not in DESIGNS:
        raise ValueError(f'design must be "{PAIRED}" or "{UNPAIRED_DESIGN}", not {design!r}')


def without_repeat_group() -> PairingRefused:
    """The refusal of an unpaired test on tables without ``repeat_group``."""
    return PairingRefused(
        WITHOUT_REPEAT_GROUP,
        f"the unpaired design compares biological repeats, and the tables have no "
        f"{REPEAT_GROUP_COLUMN!r} column to count them by; folder names are not read as "
        f"biological repeats. Add {REPEAT_GROUP_COLUMN!r} to the FOV table: one value per "
        "biological repeat (a patient, an animal, an independent experiment)",
    )


def declared_unpaired(code: str | None) -> bool:
    """Whether ``code``, why a screen's repeats were not paired, is the declared design."""
    return code in _DECLARED_CODES


def not_paired(code: str) -> str:
    """Why the biological repeats were not paired with the control, for each place that says
    the paired t-test was not run: as declared, or the refusal's ``code``."""
    if declared_unpaired(code):
        return "the design is declared unpaired"
    return f"the biological repeats could not be paired with the control ({code})"


def declared_plan(unit: str) -> str:
    """The plan's line on repeats under the declared design (``unit``: one observation)."""
    return (
        "Unpaired design, declared: each comparison needs at least 3 biological repeats of the "
        "condition and 3 of its control, and more for smaller changes; more fields or "
        f"observations of the same repeats do not replace them. The candidates of the {unit}-level "
        "screen, in “Do the conditions differ?”, say which features to watch."
    )


def understood_design(evidence: bool) -> str:
    """The data check's line on the declared design (``evidence``: no biological repeat holds
    both a condition and its control, so the warning of a paired run is expected here)."""
    seen = f" No biological repeat holds both ({UNPAIRED}), as declared." if evidence else ""
    return f"{DESIGN_LINE}{seen}"


def shared_repeats(repeats: list[str]) -> tuple[str, str]:
    """The data check's warning on the biological repeats in both arms, and its fix."""
    issue = (
        f"{count(len(repeats), 'biological repeat')} in both arms of the declared unpaired "
        f"design ({REPEAT_IN_BOTH_ARMS}): the conditions they share with the control are not "
        "tested across repeats."
    )
    fix = (
        f'Declare design = "{PAIRED}" if the biological repeats are paired, or correct '
        f"{REPEAT_GROUP_COLUMN}."
    )
    return issue, fix


__all__ = [
    "DECLARE_UNPAIRED",
    "DESIGNS",
    "DESIGN_LINE",
    "INFLUENCE_KEY",
    "INFLUENCE_UNDER_UNPAIRED",
    "NEEDS_PAIRED_DESIGN",
    "NOT_UNDER_UNPAIRED",
    "PAIRED",
    "REPEAT_IN_BOTH_ARMS",
    "UNPAIRED_DESIGN",
    "WITHOUT_REPEAT_GROUP",
    "check_design",
    "declared_plan",
    "declared_unpaired",
    "not_paired",
    "shared_repeats",
    "understood_design",
    "without_repeat_group",
]
