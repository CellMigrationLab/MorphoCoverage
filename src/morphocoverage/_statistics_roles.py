"""The roles of the two levels of testing, in words (private; owner decisions 67, 69 and 71).

One place for the labels that the report text, the page, ``feature_discovery.csv`` and the
notebook use:

- The multilevel tests are the exploratory route: the cell-level screen, and the
  randomization tests within one repeat (over wells, technical repeats or fields). They
  describe the cells imaged and are good for finding candidates, with one or two biological
  repeats too; they give more false positives when the averages change between repeats.
- The paired t-test on the biological repeat means assesses whether a difference is
  reproducible across biological repeats; it needs ``MIN_REPEATS`` repeats.

These role labels are permanent: they say what each level is for, not how far it has been
validated, and no benchmark result removes them. Whether an analysis has been validated by
the benchmark of ``docs/common/validation.md`` is a separate note, ``NOT_YET_BENCHMARKED``
(``workflows._exploratory``), which a benchmark module removes once it validates that
analysis; it never applies to the screen or to the tests within one repeat.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._control import OWN
from ._observation_units import unit_plural
from .statistics import ALPHA

# The permanent role label of the multilevel tests (never removed by a benchmark).
EXPLORATORY_SCREEN = "exploratory"
# The label of a screen candidate that the paired t-test on the repeat means also passes.
REPRODUCIBLE = "reproducible"
# The label of a test that is not a candidate of the screen.
NOT_A_CANDIDATE = "not a candidate"
# The labels where too few values left the screen not run and the test across biological repeats
# does not pass (owner, 23 December 2026): from MIN_REPEATS repeats, and with 1 or 2.
NOT_REPRODUCIBLE = f"not {REPRODUCIBLE} ({EXPLORATORY_SCREEN} test not run)"
DESCRIBED_ONLY = "described only"
# The column of ``feature_discovery.csv`` that carries the label, per feature and condition.
EVIDENCE_COLUMN = "evidence_level"
EVIDENCE_LEVELS = (
    REPRODUCIBLE,
    EXPLORATORY_SCREEN,
    NOT_A_CANDIDATE,
    NOT_REPRODUCIBLE,
    DESCRIBED_ONLY,
)
_LEVELS_NOT_RUN = (
    f"where too few values left the screen not run, a feature that is not {REPRODUCIBLE} is "
    f'"{NOT_REPRODUCIBLE}" from {{repeats}}, "{DESCRIBED_ONLY}" with fewer'
)
# The column, said once in the report and on the page.
EVIDENCE_NOTE = (
    f"feature_discovery.csv labels each test in its column {EVIDENCE_COLUMN}: "
    f"{REPRODUCIBLE} (the screen and the paired t-test both pass; the paired t-test alone where "
    f"too few values left the screen not run), {EXPLORATORY_SCREEN} "
    f"(the screen only) or {NOT_A_CANDIDATE}; "
    f"{_LEVELS_NOT_RUN.format(repeats='3 biological repeats that hold both sides')}; "
    "its column evidence_note says why a candidate "
    "is not reproducible (the t test not assessed, with a reason code, or not significant) "
    "or that a reproducible one rests on near-identical repeats or has the screen and the "
    "repeat means in opposite directions."
)
# The same under a declared unpaired design (Spec ADR 0017, UD8).
UNPAIRED_EVIDENCE_NOTE = (
    f"feature_discovery.csv labels each test in its column {EVIDENCE_COLUMN}: {REPRODUCIBLE} "
    f"(the screen and the unpaired test both pass, or the unpaired test alone where too few "
    f"values left the screen not run: the feature differs between these "
    f"biological repeats), {EXPLORATORY_SCREEN} (the screen only) or {NOT_A_CANDIDATE}; "
    f"{_LEVELS_NOT_RUN.format(repeats='3 biological repeats on each side')}; its "
    "column evidence_note says why a candidate does not reach it, or that the screen and the "
    "repeat means are in opposite directions."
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
# The column of the screen's CSV files (``across_column``) when no repeat was paired.
TEST_ACROSS_COLUMN = "test_across_repeats"
# The screen not run (``contrast_cells.too_few_values``, #788), and its reason code: the test
# across biological repeats decides alone.
SCREEN_NOT_RUN = "exploratory test not run: too_few_values"
NEAR_IDENTICAL_NOTE = "near-identical repeats"
# Both levels pass, but the screen's d and the change across repeats point opposite ways (#738).
OPPOSITE_NOTE = "screen and repeat means in opposite directions"
# The benchmark note: separate from the role label, and removed once the benchmark validates.
NOT_YET_BENCHMARKED = "not yet validated by the benchmark"


def exploratory_reading(
    units: str = "observations", in_fields: bool = True
) -> tuple[str, str, str]:
    """What an exploratory test at the cell level says, in the owner's words of 22 December
    2026 (``AGENTS.md``, section 0): three clauses (``units``: the observations' plural
    word), joined here as sentences and in ``screen_role`` within one. ``in_fields=False``: no
    field of view was recorded, so the observations were measured, not imaged (owner, 24 December
    2026)."""
    seen = "imaged" if in_fields else "measured"
    return (
        f"it describes the {units} {seen} and is good for finding candidates",
        "it gives more false positives when the averages change between repeats",
        "whether a difference is reproducible is tested on the biological repeats",
    )


def exploratory_sentences(units: str = "observations", in_fields: bool = True) -> str:
    """``exploratory_reading`` as the owner wrote it, after the role's label."""
    says, positives, reproducible = exploratory_reading(units, in_fields)
    return (
        f"{EXPLORATORY_SCREEN.capitalize()}: {says}. {positives.capitalize()}. "
        f"{reproducible.capitalize()}."
    )


# What one observation is, as the sentence on comparing them begins: patches and tiles, pieces
# of an image, are no individuals (owner, 23 December 2026); every other unit keeps the
# owner's sentence.
_INDIVIDUALS = "Each of the {units} is a unique individual, but the"
_PIECES = "{units} are pieces of the images, not individuals; comparing them is exploratory. The"


def said_of_individuals(text: str, units: str) -> str:
    """``text``, written in ``units`` (the observations' plural word), with the sentence on
    individuals right for them: image patches and tiles (the declared unit ``patch`` or
    ``tile``, or one whose last word is, such as ``image tile``) are none."""
    last = units.replace("_", " ").split(" ")[-1]
    if last not in ("patches", "tiles"):
        return text
    pieces = _PIECES.format(units=last.capitalize())
    return text.replace(_INDIVIDUALS.format(units=units), pieces)


def comparing_observations_meaning(units: str = "cells", in_fields: bool = True) -> str:
    """What comparing the observations themselves means, in plain words (``units``: the
    observations' plural word; the glossary's meaning). ``in_fields=False``: no field of view
    was recorded, and what a repeat shares is its conditions (owner, 23 and 24 December 2026)."""
    shared = (
        f"{units} of one field, and the fields of one well or repeat, share that repeat's culture, "
        "staining and imaging"
        if in_fields
        else f"{units} of one repeat share that repeat's conditions"
    )
    sentences = exploratory_sentences(units, in_fields)
    meaning = (
        f"{_INDIVIDUALS.format(units=units)} {shared}, so they are not biological repeats. "
        f"A test on the {units} is "
        f"{sentences[0].lower()}{sentences[1:]} Its p and q are a check of the data's "
        "distribution, not of reproducibility."
    )
    return said_of_individuals(meaning, units)


def comparing_observations(units: str = "cells", in_fields: bool = True) -> str:
    """Comparing the observations themselves, named and explained once in the report and on
    the page (``in_fields`` as for ``comparing_observations_meaning``)."""
    meaning = comparing_observations_meaning(units, in_fields)
    return f"Comparing {units}: {meaning[0].lower()}{meaning[1:]}"


REPRODUCIBILITY_ROLE = "assesses whether the difference is reproducible across biological repeats"
# Under a declared unpaired design (owner, 16 Dec 2026): two groups of individuals, each measured
# once, so a difference is said to differ between these biological repeats, never reproducible.
DIFFERS = "differs between these biological repeats"
UNPAIRED_ROLE = f"assesses whether the feature {DIFFERS}"


def screen_role(unit: str) -> str:
    """The cell-level screen's role, within a sentence (``unit``: the word for one
    observation)."""
    return f"{EXPLORATORY_SCREEN}: {'; '.join(exploratory_reading(unit_plural(unit)))}"


WITHIN_REPEAT_ROLE = (
    f"{EXPLORATORY_SCREEN}: the wells, technical repeats or fields of one repeat are compared "
    "within one repeat: this describes that repeat"
)

# The head of the tests within one repeat in the report (over wells, technical repeats or
# whole fields): labelled exploratory where they are given.
WITHIN_REPEAT_HEAD = f"Within each repeat ({EXPLORATORY_SCREEN})"


def ranking_name(units: str) -> str:
    """The name of the ranking within repeats (``units``: wells or fields)."""
    return f"Ranking within repeats ({units} as the unit, {EXPLORATORY_SCREEN})"


def compares_the(units: str) -> str:
    """What a test on the observations does and does not show, as a clause (owner, 23 December
    2026; ``units``: the observations' plural word)."""
    return f"compares the {units} themselves; it does not show that the difference is reproducible"


def screen_caution(
    unit: str,
    units: str,
    min_repeats: int,
    *,
    unpaired: bool = False,
    screened: bool = True,
    in_fields: bool = True,
) -> str:
    """The discovery's assumption: the two roles, what comparing observations means and the
    CSV's label, said once in the report (``unit``, ``units``: the words for one and several
    observations; ``unpaired``: the design is declared unpaired, so its test is Welch's;
    ``screened``: False when the screen was run for no test, so nothing is said of it;
    ``in_fields``: False when no field of view was recorded)."""
    test, note, needed = "The paired t-test on the repeat means", EVIDENCE_NOTE, "repeats"
    role = REPRODUCIBILITY_ROLE
    if unpaired:
        test, note = "Welch's t-test on the biological-repeat means", UNPAIRED_EVIDENCE_NOTE
        needed, role = "repeats on each side", UNPAIRED_ROLE
    decides = f"{test} ({min_repeats} or more {needed}) {role}. {note}"
    if not screened:
        return decides
    return (
        f"Candidates come from the {unit}-level screen, which is {EXPLORATORY_SCREEN}: it "
        f"{compares_the(units)}. {comparing_observations(units, in_fields)} {decides}"
    )


def evidence_level(
    passes: pd.Series, confirmed: pd.Series, not_run: Any = False, enough: Any = False
) -> pd.Series:
    """Per test, ``REPRODUCIBLE`` when the screen and the paired t-test both pass, or the
    paired t-test alone where the screen was ``not_run`` for too few values (#788);
    ``EXPLORATORY_SCREEN`` when only the screen does, else ``NOT_A_CANDIDATE``; where the
    screen was ``not_run``, ``NOT_REPRODUCIBLE`` with ``enough`` biological repeats for the test
    across them, else ``DESCRIBED_ONLY`` (owner, 23 December 2026)."""
    passes = passes.fillna(False).astype(bool)
    confirmed = confirmed.fillna(False).astype(bool) & (passes | not_run)
    level = pd.Series(NOT_A_CANDIDATE, index=passes.index, dtype=object)
    level = level.mask(pd.Series(not_run, index=passes.index), DESCRIBED_ONLY)
    level = level.mask(pd.Series(enough, index=passes.index) & not_run, NOT_REPRODUCIBLE)
    level[passes] = EXPLORATORY_SCREEN
    level[confirmed] = REPRODUCIBLE
    return level


def _opposite(d: pd.Series, change: pd.Series, values: pd.Series) -> pd.Series:
    """Per test, whether the screen's ``d`` and the ``change`` across repeats point opposite
    ways (``values``: ``normalised`` for a fold change, whose no change is 1, else 0)."""
    shift = change.astype(float) - values.eq("normalised").astype(float)
    return d.astype(float) * shift < 0


def _with_not_run(note: pd.Series, not_run: Any) -> pd.Series:
    """``note`` opened by ``SCREEN_NOT_RUN`` where the screen was ``not_run``."""
    opened = f"{SCREEN_NOT_RUN}; " + note.astype(str)
    return note.mask(pd.Series(not_run, index=note.index), opened.str.removesuffix("; "))


def evidence_note(tests: pd.DataFrame, min_repeats: int, not_run: Any = False) -> pd.Series:
    """Per test of ``feature_discovery``, beside ``evidence_level`` (``tests`` holds that
    column, ``p_paired``, ``repeats``, ``near_identical``, ``d``, ``change`` and
    ``paired_values``): an exploratory test says why
    the paired t-test did not make it reproducible (``t test not assessed: few_repeats`` or
    ``: no_variance``, or ``t test not significant``); a reproducible one that rests on
    near-identical repeats, or whose two levels point opposite ways, says so (joined by
    ``; ``); one whose screen was ``not_run`` says that first, then why it is not reproducible;
    empty otherwise."""
    note = pd.Series("", index=tests.index, dtype=object)
    level = tests[EVIDENCE_COLUMN]
    exploratory = (level == EXPLORATORY_SCREEN) | (not_run & (level != REPRODUCIBLE))
    missing = tests["p_paired"].isna()
    few = tests["repeats"].fillna(0) < min_repeats
    note[exploratory & missing & few] = f"{NOT_ASSESSED}: {FEW_REPEATS_CODE}"
    note[exploratory & missing & ~few] = f"{NOT_ASSESSED}: {NO_VARIANCE_CODE}"
    note[exploratory & ~missing] = NOT_SIGNIFICANT_NOTE
    near = tests["near_identical"].fillna(False).astype(bool)
    reproducible = level == REPRODUCIBLE
    note[reproducible & near] = NEAR_IDENTICAL_NOTE
    opposite = reproducible & _opposite(tests["d"], tests["change"], tests["paired_values"])
    note[opposite] = np.where(near[opposite], f"{NEAR_IDENTICAL_NOTE}; ", "") + OPPOSITE_NOTE
    return _with_not_run(note, not_run)


def unpaired_note(tests: pd.DataFrame, code: str) -> pd.DataFrame:
    """``tests`` of the exploratory screen of an unpaired table (owner decision 68): the
    paired t-test was skipped because the repeats could not be paired, so every note that it
    was not assessed carries that refusal's ``code`` (``t test not assessed:
    repeat_group_absent``), never ``few_repeats``: the repeats are there, unpaired."""
    if EVIDENCE_NOTE_COLUMN not in tests:
        return tests
    note = tests[EVIDENCE_NOTE_COLUMN].astype(object)
    said = note.astype(str).str.replace(
        rf"{NOT_ASSESSED}: \w+", f"{NOT_ASSESSED}: {code}", regex=True
    )
    return tests.assign(**{EVIDENCE_NOTE_COLUMN: said.astype(object)})


def _unpaired_read(
    tests: pd.DataFrame, unpaired: pd.DataFrame, refused: str | None
) -> list[tuple[float, str, float, str, int]]:
    """Per row of ``tests``, its unpaired test's ``(q, code, effect, values, repeats)``, the
    last the biological repeats of the side that holds fewer: ``refused`` (or
    ``NO_UNPAIRED_ROW``) as the code where none was run. The screen names a comparison by its
    condition, or with several controls by its label (``tumour vs healthy``): both are read,
    the first with its control."""
    main = unpaired[unpaired["kind"] == OWN] if len(unpaired) else unpaired
    found = {}
    for r in main.itertuples():
        found[r.feature, r.comparison] = found[r.feature, r.condition] = (
            r.q,
            r.code,
            r.effect,
            r.values,
            min(r.n_condition, r.n_control),
        )
    absent = (float("nan"), refused or NO_UNPAIRED_ROW, float("nan"), "", 0)
    keys = zip(tests["feature"], tests["condition"], strict=True)
    return [found.get(key, absent) for key in keys]


def across_column(
    tests: pd.DataFrame, code: str | None, unpaired: Any = None
) -> dict[str, list[str]]:
    """``{TEST_ACROSS_COLUMN: ...}``, beside each row of the screen's CSV files whether a test
    across biological repeats was run (#727: a ``False`` or an empty q read apart from the
    report is not a negative test); empty when the repeats were paired (``code`` ``None``).
    ``code``: why they were not; ``unpaired``: the declared unpaired design's test."""
    if code is None:
        return {}
    if unpaired is None:
        return {TEST_ACROSS_COLUMN: [f"paired t-test not run: {code}"] * len(tests)}
    read = _unpaired_read(tests, unpaired.tests, unpaired.settings.get("refused"))
    said = ["Welch's t-test" + ("" if pd.notna(q) else f" not run: {c}") for q, c, *_ in read]
    return {TEST_ACROSS_COLUMN: said}


def unpaired_evidence(
    tests: pd.DataFrame,
    unpaired: pd.DataFrame,
    min_repeats: int,
    refused: str | None = None,
    not_run: Any = False,
) -> pd.DataFrame:
    """``tests`` of the exploratory screen under a declared unpaired design (Spec ADR 0017,
    UD8), its evidence read from the screen and ``unpaired``, the tests of the biological-repeat
    means (``contrast_unpaired``): reproducible when both give q <= 0.05; a screen candidate
    alone says why (``unpaired test not assessed: <code>``, ``refused`` when none was run, or
    ``unpaired test not significant``); two tests that pass in opposite directions say so.
    ``confirmed`` and ``q_unpaired`` agree with it. Where the screen was ``not_run`` for too few
    values (#788), the unpaired test decides alone, with ``min_repeats`` biological repeats on
    each side."""
    read = _unpaired_read(tests, unpaired, refused)
    q = pd.Series([r[0] for r in read], index=tests.index, dtype=float)
    enough = pd.Series([r[4] for r in read], index=tests.index) >= min_repeats
    level = evidence_level(tests["passes"], q <= ALPHA, not_run, enough)
    note = pd.Series(
        [
            UNPAIRED_NOT_SIGNIFICANT if pd.notna(v) else f"{UNPAIRED_NOT_ASSESSED}: {code}"
            for v, code, *_ in read
        ],
        index=tests.index,
        dtype=object,
    ).where((level == EXPLORATORY_SCREEN) | (not_run & (level != REPRODUCIBLE)), "")
    effect, values = (pd.Series([r[k] for r in read], index=tests.index) for k in (2, 3))
    note[(level == REPRODUCIBLE) & _opposite(tests["d"], effect, values)] = OPPOSITE_NOTE
    said = {EVIDENCE_COLUMN: level, EVIDENCE_NOTE_COLUMN: _with_not_run(note, not_run)}
    return tests.assign(confirmed=level == REPRODUCIBLE, **{Q_UNPAIRED: q}, **said)


__all__ = [
    "DESCRIBED_ONLY",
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
    "NOT_REPRODUCIBLE",
    "NOT_SIGNIFICANT_NOTE",
    "NOT_YET_BENCHMARKED",
    "NO_UNPAIRED_ROW",
    "NO_VARIANCE_CODE",
    "OPPOSITE_NOTE",
    "Q_UNPAIRED",
    "REPRODUCIBILITY_ROLE",
    "REPRODUCIBLE",
    "SCREEN_NOT_RUN",
    "TEST_ACROSS_COLUMN",
    "UNPAIRED_ROLE",
    "WITHIN_REPEAT_HEAD",
    "WITHIN_REPEAT_ROLE",
    "across_column",
    "compares_the",
    "comparing_observations",
    "comparing_observations_meaning",
    "evidence_level",
    "evidence_note",
    "exploratory_reading",
    "exploratory_sentences",
    "ranking_name",
    "said_of_individuals",
    "screen_caution",
    "screen_role",
    "unpaired_evidence",
    "unpaired_note",
]
