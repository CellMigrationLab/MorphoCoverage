"""“What can this report not tell?”, “Where are my results?” and “About the input” (private;
``answers``)."""

from __future__ import annotations

from .words import Words

TITLE = "What can this report not tell?"
GENERAL = "What was not checked, or cannot be known from these data."
ANSWERS = {
    "unmeasured": "Whether something changed that you did not measure.",
    "staining": ("Whether a difference between repeats comes from staining, imaging or biology."),
    "preparation": (
        "Whether a difference between repeats comes from the preparation, the measurement or "
        "biology."
    ),
    "position": (
        "Whether the position on the plate plays a role. Change the wells between repeats."
    ),
    "order": "Whether something changed slowly during imaging.",
    "neighbours": "Whether neighbouring fields are alike.",
    "new kinds": "Whether there are new kinds of {many}. You can ask for it: see Details.",
    "overall": "Whether the conditions look different overall: at least 3 features are needed.",
}

FILES_TITLE = "Where are my results?"
FILES = {
    "files": "In {files}. Open Details to save them.",
    "linked": (
        "The {n} largest ({size}) open from the figures folder beside this page: keep the page "
        "with its folder."
    ),
    "missing": "Not found, so not attached: {files}.",
}

INPUT_TITLE = "About the input"
INPUT_GENERAL = "What the program left out, renamed or could not read before the analysis."
INPUT = {
    "left out": "{n} of {total} {many} were left out: {reasons}.",
    "border": "Large {many} touch the border more often.",
    "small": (
        "{n} of {total} {many} are very small and have no nucleus. Look at the outlines first."
    ),
    "rows": "Each row is one measurement: no fields are recorded.",
    "name fields": (
        "To use a field, a well or an animal instead, name its column in the settings file, under "
        '[entry.columns]: position_id = "...".'
    ),
    "unused": (
        "Columns that are not used: {names}. The analysis does not look at them: every row "
        "counts, whatever they say."
    ),
}
# The reasons of the feature extraction in plain words; any other is given as it is.
REASONS = {"border": "cut by the image border"}


def lines(
    words: Words,
    *,
    same_wells: bool,
    order: bool,
    positions: bool,
    new_kinds: bool,
    features: bool,
    mapped: bool,
) -> list[str]:
    """What the report cannot tell: ``same_wells``: each condition is in the same wells in every
    repeat; ``order``, ``positions``: named; ``new_kinds``: checked; ``features``: named;
    ``mapped``: the page has the maps."""
    told = {
        "unmeasured": True,
        "staining": words.fields,
        "preparation": not words.fields,
        "position": same_wells,
        "order": words.fields and not order,
        "neighbours": words.fields and not positions,
        "new kinds": words.fields and features and not new_kinds,
        "overall": not mapped,
    }
    return [words(ANSWERS[key]) for key, say in told.items() if say]
