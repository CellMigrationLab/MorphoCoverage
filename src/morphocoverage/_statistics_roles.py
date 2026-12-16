"""The roles of the two levels of testing, in words (private; owner decisions 67, 69 and 71).

One place for the labels that the report text, the page, ``feature_discovery.csv`` and the
notebook use:

- The multilevel tests are the exploratory route: the cell-level screen, and the
  randomization tests within one repeat (over wells, technical repeats or fields). They count
  cells or fields as replicates, so they give more false positives than
  their p says when the repeats differ, but they run with one or two biological repeats.
- The paired t-test on the biological repeat means assesses whether a difference is
  reproducible across biological repeats; it needs ``MIN_REPEATS`` repeats.

These role labels are permanent: they say what each level is for, not how far it has been
validated, and no benchmark result removes them. Whether an analysis has been validated by
the benchmark of ``docs/common/validation.md`` is a separate note, ``NOT_YET_BENCHMARKED``
(``workflows._exploratory``), which a benchmark module removes once it validates that
analysis; it never applies to the screen or to the tests within one repeat.
"""

from __future__ import annotations

import pandas as pd

from ._control import OWN
from .statistics import ALPHA

# The permanent role label of the multilevel tests (never removed by a benchmark).
EXPLORATORY_SCREEN = "exploratory"
# The label of a screen candidate that the paired t-test on the repeat means also passes.
REPRODUCIBLE = "reproducible"
# The label of a test that is not a candidate of the screen.
NOT_A_CANDIDATE = "not a candidate"
# The column of ``feature_discovery.csv`` that carries the label, per feature and condition.
EVIDENCE_COLUMN = "evidence_level"
EVIDENCE_LEVELS = (REPRODUCIBLE, EXPLORATORY_SCREEN, NOT_A_CANDIDATE)
# The column, said once in the report and on the page.
EVIDENCE_NOTE = (
    f"feature_discovery.csv labels each test in its column {EVIDENCE_COLUMN}: "
    f"{REPRODUCIBLE} (the screen and the paired t-test both pass), {EXPLORATORY_SCREEN} "
    f"(the screen only) or {NOT_A_CANDIDATE}; its column evidence_note says why a candidate "
    "is not reproducible (the t test not assessed, with a reason code, or not significant) "
    "or that a reproducible one rests on near-identical repeats."
)
# The same under a declared unpaired design (Spec ADR 0017, UD8).
UNPAIRED_EVIDENCE_NOTE = (
    f"feature_discovery.csv labels each test in its column {EVIDENCE_COLUMN}: {REPRODUCIBLE} "
    f"(the screen and the unpaired test both pass: the feature differs between these "
    f"biological repeats), {EXPLORATORY_SCREEN} (the screen only) or {NOT_A_CANDIDATE}; its "
    "column evidence_note says why a candidate does not reach it."
)
# The column beside it: why a label is not stronger, short and machine-readable.
EVIDENCE_NOTE_COLUMN = "evidence_note"
NOT_ASSESSED = "t test not assessed"
# The reason codes of NOT_ASSESSED: too few repeats hold both sides, or the paired test has
# no variance to test with (identical repeat effects or a missing value).
FEW_REPEATS_CODE = "few_repeats"
NO_VARIANCE_CODE = "no_variance"
NOT_SIGNIFICANT_NOTE = "t test not significant"
UNPAIRED_NOT_ASSESSED = "unpaired test not assessed"
UNPAIRED_NOT_SIGNIFICANT = "unpaired test not significant"
# A screened comparison the unpaired test has no row for (never an empty reason).
NO_UNPAIRED_ROW = "not_compared"
# The q of Welch's t-test beside each screened comparison, under a declared unpaired design.
Q_UNPAIRED = "q_unpaired"
NEAR_IDENTICAL_NOTE = "near-identical repeats"
# The benchmark note: separate from the role label, and removed once the benchmark validates.
NOT_YET_BENCHMARKED = "not yet validated by the benchmark"


def treating_as_replicates_meaning(units: str = "cells") -> str:
    """What treating the observations as replicates means, in plain words (``units``: the
    observations' plural word; the glossary's meaning)."""
    return (
        f"Each of the {units} is a unique individual, but the {units} of one field, and the "
        "fields of one well or repeat, share that repeat's culture, staining and imaging, so "
        f"they are not biological repeats: a difference measured on them describes the {units} "
        "imaged, and whether it is reproducible needs biological repeats. A test that counts "
        "each observation or field as a replicate "
        "leaves out the variance between repeats and between fields, so when repeats or fields "
        "differ it finds differences that do not repeat more often than its p says (a higher "
        "false-positive rate): its p and q are a check of the data's distribution, not of "
        "reproducibility."
    )


def treating_as_replicates(units: str = "cells") -> str:
    """Treating the observations as replicates, named and explained once in the report and on
    the page."""
    meaning = treating_as_replicates_meaning(units)
    return f"Treating {units} as replicates: {meaning[0].lower()}{meaning[1:]}"


REPRODUCIBILITY_ROLE = "assesses whether the difference is reproducible across biological repeats"
# Under a declared unpaired design (owner, 16 Dec 2026): two groups of individuals, each measured
# once, so a difference is said to differ between these biological repeats, never reproducible.
DIFFERS = "differs between these biological repeats"
UNPAIRED_ROLE = f"assesses whether the feature {DIFFERS}"


def screen_role(unit: str) -> str:
    """The cell-level screen's role (``unit``: the word for one observation)."""
    return (
        f"{EXPLORATORY_SCREEN}: every {unit} is treated as a replicate, which it is not, so "
        "it runs with few biological repeats but gives more false positives"
    )


WITHIN_REPEAT_ROLE = (
    f"{EXPLORATORY_SCREEN}: the wells, technical repeats or fields of one repeat are treated "
    "as replicates, which they are not: they are not biological repeats"
)

# The head of the tests within one repeat in the report (over wells, technical repeats or
# whole fields): labelled exploratory where they are given.
WITHIN_REPEAT_HEAD = f"Within each repeat ({EXPLORATORY_SCREEN})"


def ranking_name(units: str) -> str:
    """The name of the ranking within repeats (``units``: wells or fields)."""
    return f"Ranking within repeats ({units} as the unit, {EXPLORATORY_SCREEN})"


def screen_caution(unit: str, units: str, min_repeats: int, *, unpaired: bool = False) -> str:
    """The discovery's assumption: the two roles, treating observations as replicates and the
    CSV's label, said once in the report (``unit``, ``units``: the words for one and several
    observations; ``unpaired``: the design is declared unpaired, so its test is Welch's)."""
    test, note, needed = "The paired t-test on the repeat means", EVIDENCE_NOTE, "repeats"
    role = REPRODUCIBILITY_ROLE
    if unpaired:
        test, note = "Welch's t-test on the biological-repeat means", UNPAIRED_EVIDENCE_NOTE
        needed, role = "repeats on each side", UNPAIRED_ROLE
    return (
        f"Candidates come from the {unit}-level screen, which is {EXPLORATORY_SCREEN}: it "
        "treats every observation as independent and so finds differences that may "
        f"not repeat. {treating_as_replicates(units)} {test} "
        f"({min_repeats} or more {needed}) {role}. {note}"
    )


def evidence_level(passes: pd.Series, confirmed: pd.Series) -> pd.Series:
    """Per test, ``REPRODUCIBLE`` when the screen and the paired t-test both pass,
    ``EXPLORATORY_SCREEN`` when only the screen does, else ``NOT_A_CANDIDATE``."""
    passes = passes.fillna(False).astype(bool)
    confirmed = confirmed.fillna(False).astype(bool) & passes
    level = pd.Series(NOT_A_CANDIDATE, index=passes.index, dtype=object)
    level[passes] = EXPLORATORY_SCREEN
    level[confirmed] = REPRODUCIBLE
    return level


def evidence_note(tests: pd.DataFrame, min_repeats: int) -> pd.Series:
    """Per test of ``feature_discovery``, beside ``evidence_level`` (``tests`` holds that
    column, ``p_paired``, ``repeats`` and ``near_identical``): an exploratory test says why
    the paired t-test did not make it reproducible (``t test not assessed: few_repeats`` or
    ``: no_variance``, or ``t test not significant``); a reproducible one that rests on
    near-identical repeats says so; empty otherwise."""
    note = pd.Series("", index=tests.index, dtype=object)
    level = tests[EVIDENCE_COLUMN]
    exploratory = level == EXPLORATORY_SCREEN
    missing = tests["p_paired"].isna()
    few = tests["repeats"].fillna(0) < min_repeats
    note[exploratory & missing & few] = f"{NOT_ASSESSED}: {FEW_REPEATS_CODE}"
    note[exploratory & missing & ~few] = f"{NOT_ASSESSED}: {NO_VARIANCE_CODE}"
    note[exploratory & ~missing] = NOT_SIGNIFICANT_NOTE
    near = tests["near_identical"].fillna(False).astype(bool)
    note[(level == REPRODUCIBLE) & near] = NEAR_IDENTICAL_NOTE
    return note


def unpaired_note(tests: pd.DataFrame, code: str) -> pd.DataFrame:
    """``tests`` of the exploratory screen of an unpaired table (owner decision 68): the
    paired t-test was skipped because the repeats could not be paired, so every note that it
    was not assessed carries that refusal's ``code`` (``t test not assessed:
    repeat_group_absent``), never ``few_repeats``: the repeats are there, unpaired."""
    if EVIDENCE_NOTE_COLUMN not in tests:
        return tests
    note = tests[EVIDENCE_NOTE_COLUMN].astype(object)
    skipped = note.astype(str).str.startswith(f"{NOT_ASSESSED}:")
    return tests.assign(**{EVIDENCE_NOTE_COLUMN: note.where(~skipped, f"{NOT_ASSESSED}: {code}")})


def unpaired_evidence(
    tests: pd.DataFrame, unpaired: pd.DataFrame, refused: str | None = None
) -> pd.DataFrame:
    """``tests`` of the exploratory screen under a declared unpaired design (Spec ADR 0017,
    UD8), its evidence read from the screen and ``unpaired``, the tests of the biological-repeat
    means (``contrast_unpaired``): reproducible when both give q <= 0.05; a screen candidate
    alone says why (``unpaired test not assessed: <code>``, ``refused`` when none was run, or
    ``unpaired test not significant``). ``confirmed`` and ``q_unpaired`` agree with it. The
    screen names a comparison by its condition, or with several controls by its label
    (``tumour vs healthy``): both are read, the first with its control."""
    main = unpaired[unpaired["kind"] == OWN] if len(unpaired) else unpaired
    found = {}
    for r in main.itertuples():
        found[r.feature, r.comparison] = found[r.feature, r.condition] = (r.q, r.code)
    absent = (float("nan"), refused or NO_UNPAIRED_ROW)
    keys = zip(tests["feature"], tests["condition"], strict=True)
    read = [found.get(key, absent) for key in keys]
    q = pd.Series([r[0] for r in read], index=tests.index, dtype=float)
    level = evidence_level(tests["passes"], q <= ALPHA)
    note = pd.Series(
        [
            UNPAIRED_NOT_SIGNIFICANT if pd.notna(v) else f"{UNPAIRED_NOT_ASSESSED}: {code}"
            for v, code in read
        ],
        index=tests.index,
        dtype=object,
    ).where(level == EXPLORATORY_SCREEN, "")
    said = {EVIDENCE_COLUMN: level, EVIDENCE_NOTE_COLUMN: note}
    return tests.assign(confirmed=level == REPRODUCIBLE, **{Q_UNPAIRED: q}, **said)


__all__ = [
    "DIFFERS",
    "EVIDENCE_COLUMN",
    "EVIDENCE_LEVELS",
    "EVIDENCE_NOTE",
    "EVIDENCE_NOTE_COLUMN",
    "EXPLORATORY_SCREEN",
    "FEW_REPEATS_CODE",
    "NEAR_IDENTICAL_NOTE",
    "NOT_ASSESSED",
    "NOT_A_CANDIDATE",
    "NOT_SIGNIFICANT_NOTE",
    "NOT_YET_BENCHMARKED",
    "NO_UNPAIRED_ROW",
    "NO_VARIANCE_CODE",
    "Q_UNPAIRED",
    "REPRODUCIBILITY_ROLE",
    "REPRODUCIBLE",
    "UNPAIRED_ROLE",
    "WITHIN_REPEAT_HEAD",
    "WITHIN_REPEAT_ROLE",
    "evidence_level",
    "evidence_note",
    "ranking_name",
    "screen_caution",
    "screen_role",
    "treating_as_replicates",
    "treating_as_replicates_meaning",
    "unpaired_evidence",
    "unpaired_note",
]
