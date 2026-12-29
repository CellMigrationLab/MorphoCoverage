"""One result, one answer: did I image enough, what do the repeats show, what should I add?
(owner decisions 53 to 56, 27 December 2026)

A result is one feature and one condition against its own control. All sizes are in SD: the SD of
the observations of both groups together, as Cohen's d (``d_objects``). The rules read the
per-repeat rows of ``condition_contrast`` (``contrast_sampling``) and never test anything.

**Did I image enough?** It asks whether the result would stay almost the same with other fields
of the same wells, not whether there is a difference.

- The difference is the mean of d over the repeats. ``movement``: half the width of its 95%
  range when whole fields are drawn again in their wells (``fields_se`` of each repeat; the
  repeats are independent, so the variances add; normal approximation).
- **Stable**: it moves by ``STABLE_SD`` or less, or by ``STABLE_SHARE`` of the difference or
  less (``stable_limit``).
- With 1 or 2 repeats it is judged for ``PLANNED_REPEATS`` repeats like these: the movement of
  now times ``sqrt(repeats / 3)`` (``expected_movement``).
- With 1 well on a side, fields can be enough and wells stay unknown (``WELLS_UNKNOWN``).
- The variance from the fields falls with ``1 / fields``: ``fields_for`` gives the fields in each
  well for a smaller movement.
- Repeats with fewer than ``contrast_sampling.MIN_FIELDS`` fields on a side are not judged.

**Can it be compared with its control?** (``compared``) One rule for every section: 3 repeats
that hold both, or different donors on each side (declared) with at least 3 each, and for blots
a gel that holds both in some repeat. Else why not.

**What does each repeat show?** (``repeat_shows``) Higher or lower: the 95% range of d leaves out
0. Almost no difference: the range lies inside -0.2 to +0.2. Not sure: anything else. The range
is never rounded first.

**What do the repeats show together?** (``result_of``, the first that is true) Reproducible: the
paired t-test says so. The repeats go in different directions: two of them do, with ranges that
do not overlap. The size differs: one shows the difference and another almost none (owner,
28 December 2026). Seen, in some repeats or all. Not seen.

**What should I add?** (``advice_of``) What comes first is said first: find out why the repeats
differ, when one is apart from all the others (``one_apart``), then the fields and the wells,
then the repeats. From 3 repeats: nothing when reproducible; more fields when not stable; more
repeats when all go in the same direction and the plan of the repeats (``repeat_plan``) asks for
at most ``MANY_TIMES`` times the repeats of now in addition; more wells in the next repeats when
the wells differ too much, or when the direction changes and ``LARGE_SD`` is not ruled out; else
nothing, and why; with no well to add, that the repeats vary too much to know. With one value for
each repeat the plan gives the repeats, whatever their directions: no repeat can be judged alone,
so nothing else can be advised (owner, 28 December 2026). With 1 or 2 repeats: at least 3
repeats, and which results to follow first (``follow_of``). Different donors: more donors.

The words of these answers are the words of the page, of its CSV file and of the text report.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._unpaired_declared import REPEAT_IN_BOTH_ARMS
from ..bounds import normal_quantile
from .contrast_repeats import MIN_REPEATS
from .contrast_sampling import LEVEL, MIN_FIELDS, PRACTICAL, SMALL_D

# A result is stable when it moves by this many SD or less, or by this share of the difference.
STABLE_SD, STABLE_SHARE = 0.2, 0.2
SHARE_WORDS = {0.2: "a fifth"}[STABLE_SHARE]  # another limit needs its own words
# Within this share of the limit, another set of draws could give the other answer.
NEAR = 0.1
# "Smaller differences" in the plan of the next experiment: every result moves by this or less.
FINE_SD = 0.1
# After 1 repeat, a difference that is seen is followed first from this size (owner).
FOLLOW_SD = 0.5
# A difference this large is ruled out when every repeat's range stays below it.
LARGE_SD = 0.8
# One or two repeats are judged for this many like them.
PLANNED_REPEATS = MIN_REPEATS
# Above this many times the repeats of now, no repeats are advised.
MANY_TIMES = 3

HIGHER, LOWER, ALMOST_NONE, NOT_SURE = "higher", "lower", "almost no difference", "not sure"
NOT_JUDGED = "not judged"

ENOUGH, WELLS_UNKNOWN = "enough", "enough fields, wells unknown"
SIZE_UNCERTAIN, NOT_ENOUGH = "exact size uncertain", "not enough"

# Rare observations, in the plan of the next experiment and in the code offered: in 1 of 10
# fields, seen in at least 2 of the fields imaged with a 95% chance (owner, 28 December 2026).
RARE_SHARE, RARE_CHANCE, RARE_FIELDS = 0.1, 0.95, 2
REPRODUCIBLE, DISAGREE = "reproducible", "the repeats go in different directions"
SIZE_DIFFERS = "the size differs between repeats"
SEEN, NOT_SEEN = "seen", "not seen"
NOT_REPRODUCIBLE = "not reproducible"  # tested, no repeat judged alone
NOT_KNOWN = "not known"
RESULTS = (REPRODUCIBLE, DISAGREE, SIZE_DIFFERS, SEEN, NOT_SEEN, NOT_REPRODUCIBLE, NOT_KNOWN)

# Whether a condition can be compared with its control.
COMPARED, DONORS = "yes", "yes, different donors"
FEW_REPEATS, FEW_DONORS = "fewer than 3 repeats", "fewer than 3 donors"
SHARED_DONOR, UNMATCHED = "a donor on both sides", "repeats not matched"
UNSHARED = "no shared repeat"
NO_GEL = "no shared gel"  # on different gels in every repeat (``_gels``)
DECLARED_DONORS = (DONORS, FEW_DONORS, SHARED_DONOR)

NOTHING = "shown with the data you have"
MORE_FIELDS = "more fields in each well"
MORE_REPEATS = "more repeats"
MORE_WELLS = "more wells in the next repeats"
CHECK_REPEATS = "find out why the repeats differ. Compare their figures and how they were prepared"
RULED_OUT = f"no large difference ({LARGE_SD:g} SD or more). To look for a smaller one, add repeats"
TOO_MANY = "very many repeats would be needed"
REPEATS_VARY = "not known: the direction or the size changes between repeats"
FIVE_FIELDS = f"at least {MIN_FIELDS} fields for each condition in each repeat"
CONTROL_TOO = "image the condition and its control in the same repeats"
MORE_DONORS = "more donors. How many is not known"
SAME_GEL = "put the condition and its control on the same gel"
CHECK_GROUPS = "check the column repeat_group"
ONE_VALUE = "the same value everywhere: this feature cannot show a difference"
TWO_WELLS = (
    "at least 2 wells for each condition: with 1, a difference can come from the well, not from "
    "the condition"
)
# Why more wells are advised (``_wells_wanted``).
WELLS_DIFFER, DIRECTION_CHANGES = (
    "the wells differ too much",
    "the direction changes between repeats",
)
ADVICE = (
    NOTHING,
    CHECK_GROUPS,
    MORE_DONORS,
    CONTROL_TOO,
    SAME_GEL,
    ONE_VALUE,
    CHECK_REPEATS,
    FIVE_FIELDS,
    MORE_FIELDS,
    MORE_WELLS,
    MORE_REPEATS,
    RULED_OUT,
    REPEATS_VARY,
    TOO_MANY,
    TWO_WELLS,
)

# Why the fields of a result cannot be judged.
DIFFERENT_DONORS = "different donors"
NO_SHARED = "no repeat holds both the condition and its control"
NOT_MATCHED = "the repeats of the condition and its control cannot be matched"
OTHER_GELS = "no gel holds both the condition and its control"
SINGLE_VALUES = "one value for each repeat"
FEW_FIELDS = f"{FIVE_FIELDS} are needed"
ONE_FIELD = "at least 2 fields in each well are needed"
ONE_REPEAT = "an embedding is judged by comparing repeats, and there is only 1"
NO_SPREAD = "too few different values"
NO_PLAN = "no number is calculated for an embedding"

# What 2 repeats say of the number needed (``repeats_guide``).
FEW_GUIDE, MANY_GUIDE = "3 to 6", "more than 6"
FOLLOW_FIRST, FOLLOW = "follow first", "follow"
LOOK_AGAIN, LITTLE_SO_FAR = "look again", "almost no difference so far"


def compared(shared: int, donors: tuple[int, int] | None = None, refused: str = "") -> str:
    """Whether a condition can be compared with its control: ``shared`` repeats hold both, or
    ``donors`` (the condition's, the control's), when they are declared to be different;
    ``refused``: the code of the pairing or of the donors' test when it was refused, or
    ``NO_GEL``."""
    if refused == NO_GEL:
        return refused
    if refused == REPEAT_IN_BOTH_ARMS:
        return SHARED_DONOR
    if donors is not None:
        return DONORS if min(donors) >= MIN_REPEATS else FEW_DONORS
    if not shared:
        return UNMATCHED if refused else UNSHARED
    return COMPARED if shared >= MIN_REPEATS else FEW_REPEATS


def movement(errors: Any) -> float:
    """Half the width of the 95% range of the mean over repeats whose standard errors from the
    fields are ``errors`` (``fields_se``); NaN without one or when one is missing."""
    errors = np.asarray(errors, dtype=float)
    if not len(errors):
        return np.nan
    z = normal_quantile((1 + LEVEL) / 2)
    return float(z * np.sqrt(np.square(errors).sum()) / len(errors))


def expected_movement(moves: float, repeats: int) -> float:
    """``moves`` of ``repeats`` repeats as expected with ``PLANNED_REPEATS`` like them; with as
    many or more, ``moves``."""
    return moves * float(np.sqrt(min(repeats / PLANNED_REPEATS, 1.0)))


def stable_limit(difference: float) -> float:
    """How far a result of this size may move and still be stable (NaN without a size)."""
    return float(np.maximum(STABLE_SD, STABLE_SHARE * abs(difference)))


def fields_for(fields: float, moves: float, limit: float) -> float:
    """The fields in each well at which a result that moves by ``moves`` with ``fields`` moves
    by ``limit``, rounded up."""
    # A number of fields that is whole up to rounding stays that number.
    return float(np.ceil(fields * (moves / limit) ** 2 - 1e-9))


def movement_with(fields: Any, moves: Any, have: Any) -> Any:
    """How much a result that moves by ``moves`` with ``have`` fields in each well moves with
    ``fields``: the inverse of ``fields_for``."""
    return moves * np.sqrt(have / fields)


class Stability(NamedTuple):
    """Whether a result is ``stable`` (None: it cannot be judged) and ``close`` to its limit, and
    the ``fields`` in each well that make it stable (``inf``: more than is practical)."""

    stable: bool | None = None
    close: bool = False
    fields: float = np.nan


def stability(moves: float, limit: float, fields: float) -> Stability:
    """The stability of a result that ``moves`` by so much with ``fields`` in each well."""
    if not np.isfinite([moves, limit]).all():
        return Stability()
    needed = fields_for(fields, moves, limit)
    needed = np.inf if needed > PRACTICAL * fields else needed
    return Stability(bool(moves <= limit), bool(abs(moves - limit) < NEAR * limit), needed)


def imaged_answer(stable: bool | None, reproducible: bool, wells: int) -> str:
    """The answer to "Did I image enough?" of a result that is ``stable`` or not (``Stability``);
    ``wells``: the fewest on a side of a repeat (0: none is named)."""
    if stable is None:
        return NOT_JUDGED
    if stable:
        return ENOUGH if wells > 1 else WELLS_UNKNOWN
    return SIZE_UNCERTAIN if reproducible else NOT_ENOUGH


def judged(row: Any) -> bool:
    """Whether one repeat can be judged alone: enough fields, and a range of d."""
    return bool(row["assessable"]) and bool(np.isfinite(row["d_low"]))


def repeat_shows(row: Any) -> str:
    """What one repeat shows (a row of ``ConditionContrast.table``)."""
    if not judged(row):
        return NOT_JUDGED
    if row["resolved"]:
        return HIGHER if row["d_low"] > 0 else LOWER
    return ALMOST_NONE if row["small"] else NOT_SURE


def wells_differ(row: Any) -> bool:
    """Whether a repeat is not sure because its wells differ: no number of fields, or none for
    4 experiments of 5, would settle it."""
    if repeat_shows(row) != NOT_SURE:
        return False
    return bool(row["between_wells"]) or bool(np.isposinf(row["power_fields_low"]))


def one_apart(repeats: pd.DataFrame) -> bool:
    """Whether the range (``low`` to ``high``) of a repeat is apart from that of every other one.
    Only then the advice is to find out why (owner, 29 December 2026): repeats go in different
    directions in 40% of the simulated experiments without any difference, from the usual
    variation between wells."""
    known = repeats.loc[repeats["shows"] != NOT_JUDGED, ["low", "high"]].to_numpy(float)
    apart = (known[:, None, 0] > known[None, :, 1]) | (known[:, None, 1] < known[None, :, 0])
    return len(known) > 1 and bool((apart.sum(axis=1) == len(known) - 1).any())


def disagree(repeats: pd.DataFrame) -> bool:
    """Whether two repeats go in opposite directions, their ranges apart (``difference``, ``low``,
    ``high``); a repeat with almost no difference has no direction."""
    ranges = repeats.loc[repeats["shows"] != ALMOST_NONE, ["difference", "low", "high"]].to_numpy(
        float
    )
    return any(a[0] * b[0] < 0 and (a[2] < b[1] or b[2] < a[1]) for a, b in combinations(ranges, 2))


def result_of(repeats: pd.DataFrame, reproducible: bool, tested: bool) -> str:
    """What the repeats show together, in one word of ``RESULTS``; ``repeats``: one row each with
    ``shows`` and its range (none with different donors); ``tested``: the test was run."""
    if reproducible:
        return REPRODUCIBLE
    known = repeats[repeats["shows"] != NOT_JUDGED]
    if not len(known):
        return NOT_REPRODUCIBLE if tested else NOT_KNOWN
    if disagree(known):
        return DISAGREE
    if not known["shows"].isin((HIGHER, LOWER)).any():
        return NOT_SEEN
    return SIZE_DIFFERS if known["shows"].eq(ALMOST_NONE).any() else SEEN


def one_value(repeats: pd.DataFrame) -> bool:
    """Whether the feature has the same value everywhere, so that no repeat has a size."""
    alike = repeats["same_mean"] & repeats["difference"].isna()
    return bool(len(repeats)) and bool(alike.all())


def large_ruled_out(repeats: pd.DataFrame) -> bool:
    """Whether every repeat judged leaves out a difference of ``LARGE_SD`` or more."""
    known = repeats[repeats["shows"] != NOT_JUDGED]
    ends = known[["low", "high"]].to_numpy(float)
    return bool(len(ends)) and bool((np.abs(ends) < LARGE_SD).all())


def more_repeats(needed: float, repeats: int) -> float:
    """The repeats to add when ``needed`` in all; at least 1, since these did not show it."""
    return needed if not np.isfinite(needed) else max(needed - repeats, 1.0)


def _repeats_wanted(result: str, repeats: pd.DataFrame, same: bool, needed: float) -> bool:
    """Whether more repeats are advised: all in the same direction (or none of them judged alone
    and a number planned), not all of them almost without a difference, and a number that is not
    very high (or not known)."""
    same = same or bool(repeats["shows"].eq(NOT_JUDGED).all() and not np.isnan(needed))
    if not same or result == DISAGREE or repeats["shows"].eq(ALMOST_NONE).all():
        return False
    more = more_repeats(needed, len(repeats))
    return bool(np.isnan(more)) or more <= MANY_TIMES * len(repeats)


def _wells_wanted(result: str, repeats: pd.DataFrame, same: bool, wells: int) -> bool:
    """Whether more wells are advised: the wells of a repeat differ too much, or the direction
    changes and a large difference is still possible. Never where no well is named."""
    known = repeats["shows"] != NOT_JUDGED
    if not wells or result == DISAGREE or not known.any():
        return False
    if repeats["shows"].eq(ALMOST_NONE).all():
        return False
    return bool(repeats["wells_differ"].any()) if same else not large_ruled_out(repeats)


def advice_of(
    result: str,
    repeats: pd.DataFrame,
    imaged: str,
    same: bool,
    needed: float,
    wells: int,
    can: str = COMPARED,
) -> tuple[str, ...]:
    """What to add for one result, words of ``ADVICE``, never empty: ``repeats`` as
    ``result_of`` takes them, with ``wells_differ``; ``same``: every repeat's mean goes the same
    way; ``needed``: the repeats in all by the plan (NaN: not known); ``can``: ``compared``."""
    two = (TWO_WELLS,) if wells == 1 else ()
    if result == REPRODUCIBLE:
        return (NOTHING, *two)
    if can in (SHARED_DONOR, UNMATCHED):
        return (CHECK_GROUPS,)
    if can in DECLARED_DONORS:
        return (MORE_DONORS,)
    if can == UNSHARED:
        return (CONTROL_TOO,)
    if can == NO_GEL:
        return (SAME_GEL,)
    if one_value(repeats):
        return (ONE_VALUE,)
    few = len(repeats) < MIN_REPEATS
    wanted = {
        CHECK_REPEATS: result in (DISAGREE, SIZE_DIFFERS) and one_apart(repeats),
        FIVE_FIELDS: bool(repeats["few_fields"].any()),
        MORE_FIELDS: imaged == NOT_ENOUGH,
        MORE_WELLS: _wells_wanted(result, repeats, same, wells),
        # Fewer than 3 repeats are never enough, whatever these show.
        MORE_REPEATS: few or _repeats_wanted(result, repeats, same, needed),
    }
    given = tuple(words for words, yes in wanted.items() if yes)
    if given:  # with one well, ``TWO_WELLS`` asks for more already
        return (*(words for words in given if not (two and words == MORE_WELLS)), *two)
    if large_ruled_out(repeats):
        return (RULED_OUT, *two)
    # A large difference is still possible, but the direction changes, or nothing says how many.
    alone = repeats["shows"].eq(NOT_JUDGED).all()
    if np.isnan(needed) if alone else not same:
        return (REPEATS_VARY, *two)
    return (TOO_MANY, *two)


def follow_of(result: str, repeats: pd.DataFrame, difference: float, enough: float) -> str:
    """With 1 or 2 repeats, how to treat a result until there are 3; empty from 3 repeats on.
    After 1: follow first when it is seen and at least ``enough`` SD. After 2: when both show it,
    in the same direction."""
    if len(repeats) >= MIN_REPEATS or result in (NOT_KNOWN, DISAGREE) or not len(repeats):
        return ""
    shows = repeats["shows"]
    if shows.eq(ALMOST_NONE).all():
        return LITTLE_SO_FAR
    seen = shows.isin((HIGHER, LOWER))
    if not seen.any():
        return LOOK_AGAIN
    if len(repeats) == 1:
        return FOLLOW_FIRST if abs(difference) >= enough else FOLLOW
    if seen.all():
        return FOLLOW_FIRST
    same = np.sign(repeats["difference"]).nunique() == 1
    return FOLLOW if same else LOOK_AGAIN


def repeats_guide(repeats: int, needed: float) -> str:
    """The repeats in all in words, where 1 or 2 repeats give no number to rely on: after 1 at
    least 3, after 2 a rough class of ``needed`` ("7 to 12" was right for 10 of 29 results only:
    audit of 28 December 2026); empty from 3 repeats on."""
    if repeats >= MIN_REPEATS or not repeats:
        return ""
    if repeats == 1 or np.isnan(needed):
        return f"at least {MIN_REPEATS}"
    return FEW_GUIDE if needed <= 6 else MANY_GUIDE


__all__ = [
    "ADVICE",
    "FINE_SD",
    "FOLLOW_SD",
    "LARGE_SD",
    "MIN_FIELDS",
    "PLANNED_REPEATS",
    "PRACTICAL",
    "RESULTS",
    "SMALL_D",
    "STABLE_SD",
    "STABLE_SHARE",
    "advice_of",
    "compared",
    "expected_movement",
    "fields_for",
    "follow_of",
    "imaged_answer",
    "judged",
    "large_ruled_out",
    "more_repeats",
    "movement",
    "movement_with",
    "repeat_shows",
    "repeats_guide",
    "result_of",
    "stability",
    "stable_limit",
    "wells_differ",
]
