"""The roles of the two levels of testing, in words (private; owner decisions 67, 69 and 71).

One place for the labels that the report text, the page, ``feature_discovery.csv`` and the
notebook use:

- The multilevel tests are the exploratory route: the cell-level screen, and the
  randomization tests within one repeat (over wells, technical repeats or fields). They count
  cells or fields as replicates (pseudo-replication), so they give more false positives than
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
    f"(the screen only) or {NOT_A_CANDIDATE}."
)
# The benchmark note: separate from the role label, and removed once the benchmark validates.
NOT_YET_BENCHMARKED = "not yet validated by the benchmark"


def pseudo_replication_meaning(units: str = "cells") -> str:
    """What pseudo-replication is, in plain words (``units``: the observations' plural word;
    the glossary's meaning)."""
    return (
        f"The {units} of one field, and the fields of one well or repeat, share that repeat's "
        "culture, staining and imaging, so they are not independent biological replicates. A "
        "test that counts each observation or field as a replicate finds differences that do "
        "not repeat more often than its p says (a higher false-positive rate)."
    )


def pseudo_replication(units: str = "cells") -> str:
    """Pseudo-replication, named and explained once in the report and on the page."""
    meaning = pseudo_replication_meaning(units)
    return f"Pseudo-replication: {meaning[0].lower()}{meaning[1:]}"


REPRODUCIBILITY_ROLE = "assesses whether the difference is reproducible across biological repeats"


def screen_role(unit: str) -> str:
    """The cell-level screen's role (``unit``: the word for one observation)."""
    return (
        f"{EXPLORATORY_SCREEN}: every {unit} counts as a replicate (pseudo-replication), so "
        "it runs with few biological repeats but gives more false positives"
    )


WITHIN_REPEAT_ROLE = (
    f"{EXPLORATORY_SCREEN}: the wells, technical repeats or fields of one repeat are not "
    "biological repeats (pseudo-replication)"
)

# The head of the tests within one repeat in the report (over wells, technical repeats or
# whole fields): labelled exploratory where they are given.
WITHIN_REPEAT_HEAD = f"Within each repeat ({EXPLORATORY_SCREEN})"


def ranking_name(units: str) -> str:
    """The name of the ranking within repeats (``units``: wells or fields)."""
    return f"Ranking within repeats ({units} as the unit, {EXPLORATORY_SCREEN})"


def screen_caution(unit: str, units: str, min_repeats: int) -> str:
    """The discovery's assumption: the two roles, pseudo-replication and the CSV's label, said
    once in the report (``unit``, ``units``: the words for one and several observations)."""
    return (
        f"Candidates come from the {unit}-level screen, which is {EXPLORATORY_SCREEN}: it "
        "treats every observation as an independent draw and so finds differences that may "
        f"not repeat. {pseudo_replication(units)} The paired t-test on the repeat means "
        f"({min_repeats} or more repeats) {REPRODUCIBILITY_ROLE}. {EVIDENCE_NOTE}"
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


__all__ = [
    "EVIDENCE_COLUMN",
    "EVIDENCE_LEVELS",
    "EVIDENCE_NOTE",
    "EXPLORATORY_SCREEN",
    "NOT_A_CANDIDATE",
    "NOT_YET_BENCHMARKED",
    "REPRODUCIBILITY_ROLE",
    "REPRODUCIBLE",
    "WITHIN_REPEAT_HEAD",
    "WITHIN_REPEAT_ROLE",
    "evidence_level",
    "pseudo_replication",
    "pseudo_replication_meaning",
    "ranking_name",
    "screen_caution",
    "screen_role",
]
