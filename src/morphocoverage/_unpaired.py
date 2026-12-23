"""The unpaired design: no biological repeat holds both a condition and its control.

MorphoCoverage tests a condition only against the control of the same biological repeat (the
paired t-test on the repeat means; the repeats paired by ``repeat_group``, MorphoBricks-Spec
experiment-v1 section 3.4). When no repeat holds both, as when each condition comes from
different patients, nothing is compared. The Spec names this warning ``W_REFERENCE_UNPAIRED``
(experiment-v1 sections 5 and 6): the condition and its control are not paired, and the report
says so (coverage-experiment-block section 4). This module holds those words once, for the
check, the answer at a glance and question 9: they name the design and what may still be
reported, the values per repeat, descriptive only. No unpaired test is offered: the cells and
the fields stay out of the unit of inference, and a test between repeats of different
conditions is not part of the contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ._statistics_roles import screen_role
from ._too_few import WHERE_ENOUGH
from ._wording import count, listing

# The Spec's warning code (``described`` reads it from here for the described export).
UNPAIRED = "W_REFERENCE_UNPAIRED"

# Question 9 at a glance when no repeat holds a condition and its control (➖, never "no
# consistent difference"; its first words are the chip's, "Nothing compared").
NOTHING_COMPARED = (
    "nothing compared: no biological repeat holds both a condition and its control, an "
    f"unpaired design ({UNPAIRED}); a condition is tested only against the control of its own "
    "repeat, so the values per repeat are descriptive only"
)

# Question 6: a group no comparison of its repeat holds has no result for its fields to sway,
# so its influence is not judged; with no group compared, influence is not assessed at all.
UNPAIRED_GROUP = "no condition and its control together in this biological repeat"
INFLUENCE_UNPAIRED = (
    "influence not assessed: no biological repeat holds both a condition and its control"
)
# With one paired biological repeat (n = 1) the result is that repeat's change alone, with no
# test across repeats, so no field's influence on it is assessed (owner, 2026-12-12).
ONE_REPEAT_GROUP = (
    "only one biological repeat holds both a condition and its control, so there is no "
    "result across repeats to sway"
)
INFLUENCE_ONE_REPEAT = "influence not assessed: one paired biological repeat"
# "Checked" means at least one group was weighed, a field left out and the result recomputed
# (owner decision 13 of 15 December 2026, #725). A group too small or with a mean of 0 is not.
ZERO_MEAN = "is 0 here, so a relative change is undefined"
INFLUENCE_NOT_WEIGHED = "no group could be tested by leaving one field out"


def one_repeat_group(conditions: Sequence[Any]) -> str:
    """Why a group is not judged when the comparisons that hold it (``conditions``) have one
    paired biological repeat, beside others with more: decided per comparison (#714)."""
    return (
        f"one paired biological repeat only for {listing(conditions)}, so there is no result "
        "across repeats to sway"
    )


NEGATIVE_VALUES = "has negative values, so a relative change is undefined"
MISSING_MEAN = "has no value on one side of this repeat's comparison, so there is no result to sway"


def _reasons(settings: Mapping[str, Any]) -> list[str]:
    """Every reason a group was set aside from the influence check, once each with its number of
    groups, in the order: too small, mean of 0, negative values, mean missing on one side, no
    condition with its control, one paired repeat (the conditions, when named)."""
    summaries = settings.get("skipped_summaries", [])
    small = settings.get("skipped_small", [])
    by = {r: [e for e in summaries if e.get("reason") == r] for r in (ZERO_MEAN, NEGATIVE_VALUES)}
    other = [e for e in summaries if e.get("reason") == MISSING_MEAN]
    unpaired = settings.get("skipped_unpaired", [])
    one = settings.get("skipped_one_repeat", [])
    lone = settings.get("one_repeat_conditions") or []
    found = [
        (f"{small[0]['reason']}" if small else "", small),
        ("a mean of 0", by[ZERO_MEAN]),
        ("negative values", by[NEGATIVE_VALUES]),
        ("no value on one side of the comparison", other),
        ("no condition and its control together in the same repeat", unpaired),
        ("one paired biological repeat only", [] if lone else one),
    ]
    words = [f"{what} in {count(len(groups), 'group')}" for what, groups in found if groups]
    if lone:
        words.append(f"one paired biological repeat for {listing(lone)}")
    return words


def influence_unweighed(settings: Mapping[str, Any]) -> str:
    """Why no group could be weighed for influence on the result, when some group was compared
    but set aside as too small or with a mean of 0 (``""`` when one was weighed, or when no
    group was compared: ``influence_note`` words those): ``no group could be tested by leaving
    one field out (fewer than 4 fields in 4 groups; no condition and its control together in
    the same repeat in 1 group)``. Every reason is said, none is dropped. Cells are never the
    units tested, so the reasons name fields and groups (#725)."""
    if settings.get("influence_on") != "result" or "influence" in settings.get("checked", []):
        return ""
    compared = settings.get("skipped_small") or any(
        e.get("reason") == ZERO_MEAN for e in settings.get("skipped_summaries", [])
    )
    return f"{INFLUENCE_NOT_WEIGHED} ({'; '.join(_reasons(settings))})" if compared else ""


def influence_note(settings: Mapping[str, Any]) -> str:
    """Why question 6 did not assess influence on the result, from the inspection's
    ``settings``. With some group compared but every one set aside, too small or with a mean
    of 0: ``influence not checked`` with every reason (#725). Otherwise, for the comparisons
    with one paired repeat, named, when the design has more than one paired repeat
    (``one_repeat_conditions``); one paired repeat in the whole design, or none; empty when
    influence was checked or the groups were never compared."""
    if declared := settings.get("influence_unpaired"):  # the declared design (Spec ADR 0017)
        return str(declared)
    if why := influence_unweighed(settings):
        return f"influence not checked: {why}"
    lone = settings.get("one_repeat_conditions")
    if lone:
        return f"influence not assessed for {listing(lone)}: one paired biological repeat"
    if "influence" in settings.get("checked", []):
        return ""
    if settings.get("skipped_one_repeat"):
        return INFLUENCE_ONE_REPEAT
    return INFLUENCE_UNPAIRED if settings.get("skipped_unpaired") else ""


def unpaired_design(readout: Any, word: str = "biological repeat") -> str:
    """Question 9's paragraph when nothing is compared: the design named, why nothing is
    tested, and what may be reported (``word``: what a repeat is called, ``readout``: the
    feature whose per-repeat values the page writes). Only what holds no difference
    between conditions is pointed to: panel A of the readout's figure and its per-repeat
    table; a Cohen's d between conditions imaged in different repeats is not shown, in the
    figure or its pairs table (``workflows.figures.paired_only``; owner, 2026-12-12), and the
    paragraph says why."""
    return (
        f"Unpaired design ({UNPAIRED}): no {word} holds both a condition and its control, as "
        "when each condition comes from different patients. A condition is tested only "
        f"against the control of the same {word} (the paired t-test on the repeat means), so "
        f"nothing is tested here. What may be reported: the values per {word}, descriptive "
        f"only (with the HTML page, panel A of the figure of {readout} and its table "
        f"figures/{readout}_repeats.csv). No Cohen's d between conditions imaged in different "
        f"{word}s is given, in the figure or in its tables: the difference between the "
        f"{word}s would be in it, so it is not a comparison."
    )


def unpaired_check(lacking: int, several: bool = False) -> tuple[str, str]:
    """The data check's warning when no repeat holds a condition and its control: the issue
    and its advice (``lacking``: the repeats without a control field, or with ``several``
    controls those without the control declared for a condition they hold)."""
    one = lacking == 1
    without = f"{'has' if one else 'have'} no control field"
    if several:
        hold = "lacks the {} it holds" if one else "lack the {} they hold"
        without = hold.format("control declared for a condition")
    issue = (
        f"The design pairs nothing ({UNPAIRED}): no repeat holds both a condition and its "
        f"control, and {count(lacking, 'repeat')} {without}; only the "
        "exploratory screen can run."
    )
    fix = (
        "MorphoCoverage tests a condition across repeats only against the control of the same "
        "biological repeat, so with these tables (an unpaired design, for example different "
        "patients per condition) the paired t-test on the repeat means, which assesses whether "
        "a difference is reproducible across biological repeats, is not run, and the report "
        f"says so. The exploratory screen still runs {WHERE_ENOUGH}: {SCREEN_WORDS}. The "
        "values per repeat are reported, descriptive only. If folders of different conditions are "
        "in fact one biological repeat, give them the same repeat_group."
    )
    return issue, fix


# The exploratory screen of an unpaired design (owner decision of 12 December 2026, #708
# question 5): it runs as it does when the repeats cannot be paired at all (decision 68), each
# condition against the control over the whole table, labelled exploratory: it describes the
# cells imaged; whether a difference is reproducible needs biological repeats.
SCREEN_WORDS = (
    f"each condition against the control over the whole table; {screen_role('observation')}"
)
# Question 9's headline, why the paired test was not run (``report_status_conditions``).
UNPAIRED_WHY = f"no biological repeat holds both a condition and its control, {UNPAIRED}"


def unpaired_screen_reason(readout: Any, word: str = "biological repeat") -> str:
    """Why the conditions of an unpaired design were screened, not tested across repeats: the
    reason ``_pairing.screen_reason`` gives after its own words on the screen (``readout``:
    the feature whose per-repeat values the page writes; ``word``: what a repeat is called)."""
    return (
        f"no {word} holds both a condition and its control, as when each condition comes "
        f"from different patients (an unpaired design). A condition is tested across "
        f"{word}s only against the control of the same {word}, so the paired t-test cannot "
        f"run on these tables. Beside these tests, the values per {word} may be reported, "
        f"descriptive only (with the HTML page, panel A of the figure of {readout} and its "
        f"table figures/{readout}_repeats.csv)"
    )


def features_to_watch(unit: str, screened: bool) -> str:
    """The sentence that ends a plan on repeats: the screen's candidates, when it was run
    (``screened``); empty when too few values left it run for no feature."""
    if not screened:
        return ""
    return (
        f" The candidates of the {unit}-level screen, in “Do the conditions differ?”, are "
        "exploratory: they say which features to watch."
    )


def unpaired_plan(unit: str, screened: bool = True) -> str:
    """The plan's line on repeats for an unpaired design (``unit``: what an observation is
    called; ``screened``: the screen was run, so its candidates are named): no repeat to
    declare, unlike repeats that could not be paired."""
    return (
        f"No biological repeat holds both a condition and its control ({UNPAIRED}, an "
        "unpaired design), so no difference can be called reproducible across repeats: the "
        "paired t-test on the repeat means needs a condition and its control in the same "
        "biological repeat." + features_to_watch(unit, screened)
    )


__all__ = [
    "INFLUENCE_ONE_REPEAT",
    "INFLUENCE_UNPAIRED",
    "NOTHING_COMPARED",
    "ONE_REPEAT_GROUP",
    "SCREEN_WORDS",
    "UNPAIRED",
    "UNPAIRED_GROUP",
    "UNPAIRED_WHY",
    "features_to_watch",
    "influence_note",
    "one_repeat_group",
    "unpaired_check",
    "unpaired_design",
    "unpaired_plan",
    "unpaired_screen_reason",
]
