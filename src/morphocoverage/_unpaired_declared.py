"""The design the user declares, ``Setup(design=...)`` (MorphoBricks-Spec ADR 0017), in words.

``"paired"``, the default: a condition is tested against the control of the same biological
repeat. ``"unpaired"``: each condition comes from different biological repeats than its control,
as in a tissue microarray where each patient gives one condition; the biological-repeat means of
the two are compared by Welch's t-test (``sampling_unit.unpaired_contrast``). The design is
never inferred from the tables. This module holds the two values, the reason codes a declared
unpaired design gives what it cannot assess, and the words said of it everywhere, once.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from ._condition_ids import PairingRefused
from ._repeat_checks import ABSENT, MERGED, ONE_FOLDER
from ._unpaired import UNPAIRED, features_to_watch
from ._wording import NEEDS_PAIRED_DESIGN, count, listing
from .metadata import REPEAT_COLUMN, REPEAT_GROUP_COLUMN

PAIRED, UNPAIRED_DESIGN = "paired", "unpaired"
DESIGNS = (PAIRED, UNPAIRED_DESIGN)
REPEAT_IN_BOTH_ARMS = "unpaired_repeat_in_both_arms"
WITHOUT_REPEAT_GROUP = "unpaired_without_repeat_group"

DESIGN_LINE = (
    'Design: unpaired, declared (design = "unpaired"): each condition comes from different '
    "biological repeats than its control, so their biological-repeat means are compared by "
    "Welch's t-test."
)
# The same when no control is declared: nothing is compared, so no test is promised.
DESIGN_WITHOUT_CONTROL = (
    'Design: unpaired, declared (design = "unpaired"); no control is declared, so no condition '
    "is compared and no test is run."
)
# The design's one test across biological repeats (Spec ADR 0017, owner question 2): the status
# of the randomization over whole repeats, wells or fields, which is left out.
ONE_TEST = (
    "the unpaired design has one test across biological repeats, Welch's t-test on their means"
)
# What reads "the control of the same biological repeat" under the declared design (UD7).
NOT_UNDER_UNPAIRED = (
    f"not assessed under the unpaired design ({NEEDS_PAIRED_DESIGN}): it reads the control of "
    "the same biological repeat, which an unpaired design does not have"
)
# One biological repeat in several folders (``MERGED``), wherever folders are counted (#737).
SPLIT_FOLDERS = (
    f"The repeat folders are not independent ({MERGED}): one biological repeat holds several "
    "folders of a condition, so what counts, averages or resamples repeat folders here (Cohen's "
    "d on the folder means, the intervals, the fields a side projected from them) counts it "
    "once per folder. Read these as a description of the images, never as n."
)
SPLIT_FOLDERS_SHORT = (
    "The repeat folders are not biological repeats: one biological repeat is in several of them."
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


def folders_split(refused: PairingRefused | None) -> bool:
    """Whether the repeats were refused because one is in several folders of a condition."""
    return refused is not None and refused.code == MERGED


def uncounted(refused: PairingRefused) -> PairingRefused:
    """Why the biological repeats cannot be counted under the declared design, from why they
    could not be paired (``refused``), with what corrects it for this design: the missing
    column, or one individual in several folders, which are merged and never given a repeat
    group each (that would count one individual several times); else the problem as found."""
    if refused.code == ABSENT:
        return without_repeat_group()
    if refused.code != MERGED:
        return refused
    held = str(refused).split(ONE_FOLDER)[0]
    return PairingRefused(
        MERGED,
        f"{held}, so this biological repeat would be counted once per folder. The folders of "
        "one individual (a patient, an animal, an independent experiment) are one biological "
        f"repeat: merge them, by giving all their fields the same {REPEAT_COLUMN!r} value",
    )


@contextmanager
def counted_repeats(design: str = UNPAIRED_DESIGN) -> Iterator[None]:
    """Read the repeat groups under ``design``: what refuses them is said for that design
    (``uncounted``), so no refusal advises counting one individual several times."""
    try:
        yield
    except PairingRefused as refused:
        raise (uncounted(refused) if design == UNPAIRED_DESIGN else refused) from None


def design_line(compares: bool) -> str:
    """The declared design in one sentence; without a control, that nothing is compared."""
    return DESIGN_LINE if compares else DESIGN_WITHOUT_CONTROL


def declared_unpaired(code: str | None) -> bool:
    """Whether ``code``, why a screen's repeats were not paired (``_wording.unpaired_code``),
    is the declared design: the one code every result has under it."""
    return code == NEEDS_PAIRED_DESIGN


def not_paired(code: str) -> str:
    """Why the biological repeats were not paired with the control, for each place that says
    the paired t-test was not run: as declared, or the refusal's ``code``."""
    if declared_unpaired(code):
        return "the design is declared unpaired"
    return f"the biological repeats could not be paired with the control ({code})"


def declared_plan(unit: str, screened: bool = True) -> str:
    """The plan's line on repeats under the declared design (``unit``: one observation;
    ``screened``: the screen was run)."""
    return (
        "Unpaired design, declared: each comparison needs at least 3 biological repeats of the "
        "condition and 3 of its control, and more for smaller changes; more fields or "
        f"observations of the same repeats do not replace them.{features_to_watch(unit, screened)}"
    )


def understood_design(evidence: bool, compares: bool = True, refused: str = "") -> str:
    """The data check's line on the declared design (``evidence``: no biological repeat holds
    both a condition and its control, so the warning of a paired run is expected here;
    ``compares``: a control is declared; ``refused``: the code of why its test is not run)."""
    if not compares:
        return DESIGN_WITHOUT_CONTROL
    if refused:
        return f'Design: unpaired, declared (design = "unpaired"); its test is not run ({refused}).'
    seen = f" No biological repeat holds both ({UNPAIRED}), as declared." if evidence else ""
    return f"{DESIGN_LINE}{seen}"


def shared_repeats(repeats: list[str], several: bool = False) -> tuple[str, str]:
    """The data check's warning on the biological repeats in both arms, and its fix
    (``several``: the controls are a list, so which condition has which control is not known
    here)."""
    issue = (
        f"{count(len(repeats), 'biological repeat')} in both arms of the declared unpaired "
        f"design ({REPEAT_IN_BOTH_ARMS}): the conditions they share with the control are not "
        "tested across repeats."
    )
    if several:
        one = len(repeats) == 1
        issue = (
            f"{count(len(repeats), 'biological repeat')} {'holds' if one else 'hold'} both a "
            f"condition and one of the controls ({REPEAT_IN_BOTH_ARMS}): a condition that shares "
            "a biological repeat with its own control is not tested across repeats."
        )
    fix = (
        f'Declare design = "{PAIRED}" if the biological repeats are paired, or correct '
        f"{REPEAT_GROUP_COLUMN}."
    )
    return issue, fix


def near_identical(names: list[str]) -> tuple[str, str]:
    """The data check's warning on biological repeats whose names differ only by capitals,
    spaces or type (``P1``, ``p1``), and its fix."""
    issue = (
        "Biological repeats with nearly identical names: they are counted as different "
        "individuals, and one individual counted twice breaks the test."
    )
    fix = (
        f"Check {listing(names, 4)}: give one individual one {REPEAT_GROUP_COLUMN} name "
        "everywhere; leave them if they are different individuals."
    )
    return issue, fix


__all__ = [
    "DECLARE_UNPAIRED",
    "DESIGNS",
    "DESIGN_LINE",
    "DESIGN_WITHOUT_CONTROL",
    "INFLUENCE_KEY",
    "INFLUENCE_UNDER_UNPAIRED",
    "NEEDS_PAIRED_DESIGN",
    "NOT_UNDER_UNPAIRED",
    "ONE_TEST",
    "PAIRED",
    "REPEAT_IN_BOTH_ARMS",
    "UNPAIRED_DESIGN",
    "WITHOUT_REPEAT_GROUP",
    "check_design",
    "counted_repeats",
    "declared_plan",
    "declared_unpaired",
    "design_line",
    "near_identical",
    "not_paired",
    "shared_repeats",
    "uncounted",
    "understood_design",
    "without_repeat_group",
]
