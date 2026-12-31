"""One result, one answer: each rule of ``result_rules`` at its limits (owner, 27 December 2026)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from morphocoverage.sampling_unit import result_rules as rules


def repeats(*shown, wells_differ=False, few_fields=False):
    """Rows as ``result_of`` reads them, from (difference, low, high) of each repeat."""
    rows = []
    for d, low, high in shown:
        seen = rules.HIGHER if low > 0 else rules.LOWER if high < 0 else rules.NOT_SURE
        if seen == rules.NOT_SURE and low > -0.2 and high < 0.2:
            seen = rules.ALMOST_NONE
        rows.append((d, low, high, seen, wells_differ and seen == rules.NOT_SURE, few_fields))
    names = ["difference", "low", "high", "shows", "wells_differ", "few_fields"]
    return pd.DataFrame(rows, columns=names).assign(same_mean=False)


UP, UP_MORE, UNSURE = (0.6, 0.2, 1.0), (1.5, 1.1, 1.9), (0.3, -0.1, 0.7)
NONE, DOWN = (0.0, -0.1, 0.1), (-0.6, -1.0, -0.2)


@pytest.mark.parametrize(
    ("moves", "difference", "reproducible", "wells", "answer"),
    [
        (0.2, 0.4, False, 2, rules.ENOUGH),  # at 0.2 SD
        (0.201, 0.5, False, 2, rules.NOT_ENOUGH),
        (0.2799, -1.4, False, 2, rules.ENOUGH),  # within 20% of the difference, whatever its sign
        (0.2801, 1.4, False, 2, rules.NOT_ENOUGH),
        (0.35, 1.2, True, 2, rules.SIZE_UNCERTAIN),
        (0.15, 0.4, False, 1, rules.WELLS_UNKNOWN),
        (0.15, 0.4, True, 0, rules.WELLS_UNKNOWN),  # no well is named
        (np.nan, 0.4, True, 2, rules.NOT_JUDGED),
    ],
)
def test_imaged_enough(moves, difference, reproducible, wells, answer):
    held = rules.stability(moves, rules.stable_limit(difference), 6)
    assert rules.imaged_answer(held.stable, reproducible, wells) == answer


def test_movement_is_half_the_95_percent_range_of_the_mean_over_repeats():
    z = stats.norm.ppf(0.975)
    assert rules.movement([0.1]) == pytest.approx(0.1 * z)
    assert rules.movement([0.1] * 4) == pytest.approx(0.05 * z)
    assert np.isnan(rules.movement([])) and np.isnan(rules.movement([0.1, np.nan]))


@pytest.mark.parametrize(("held", "factor"), [(1, 1 / 3), (2, 2 / 3), (3, 1), (6, 1)])
def test_one_or_two_repeats_are_judged_for_three(held, factor):
    assert rules.expected_movement(0.3, held) == pytest.approx(0.3 * np.sqrt(factor))


def test_fields_fall_with_the_variance():
    assert rules.fields_for(9, 0.2, 0.1) == 36
    assert rules.fields_for(9, 0.1, 0.1) == 9  # whole up to rounding stays that number
    assert rules.fields_for(9, 0.1001, 0.1) == 10
    assert rules.movement_with(36, 0.2, 9) == pytest.approx(0.1)


def test_a_result_is_stable_close_to_its_limit_or_needs_more_fields():
    assert rules.stability(0.2, 0.2, 9) == (True, True, 9)  # at the limit
    assert rules.stability(0.4, 0.2, 9) == (False, False, 36)  # 4 times the fields: practical
    assert rules.stability(0.41, 0.2, 9) == (False, False, np.inf)
    assert rules.stability(np.nan, 0.2, 9).stable is None
    assert np.isnan(rules.stable_limit(np.nan))


@pytest.mark.parametrize(
    ("low", "high", "resolved", "small", "shows"),
    [
        (0.01, 0.5, True, False, rules.HIGHER),
        (-0.5, -0.01, True, False, rules.LOWER),
        (-0.19, 0.19, False, True, rules.ALMOST_NONE),
        (-0.19, 0.3, False, False, rules.NOT_SURE),
        (np.nan, np.nan, False, False, rules.NOT_JUDGED),
    ],
)
def test_what_one_repeat_shows(low, high, resolved, small, shows):
    row = {"assessable": True, "d_low": low, "d_high": high, "resolved": resolved, "small": small}
    assert rules.repeat_shows(row) == shows
    assert rules.repeat_shows({**row, "assessable": False}) == rules.NOT_JUDGED


@pytest.mark.parametrize(
    ("rows", "reproducible", "result"),
    [
        ((UP, DOWN), True, rules.REPRODUCIBLE),  # the test comes first
        ((UP, DOWN), False, rules.DISAGREE),
        ((UP, NONE), False, rules.SIZE_DIFFERS),  # seen in one, almost none in another
        ((DOWN, (0.05, -0.01, 0.15)), False, rules.SIZE_DIFFERS),  # almost none: no direction
        ((UP, NONE, DOWN), False, rules.DISAGREE),
        ((UP, UNSURE, UNSURE), False, rules.SEEN),
        ((UP, UP_MORE), False, rules.SEEN),  # apart, but in the same direction
        ((UNSURE, NONE), False, rules.NOT_SEEN),
        (((0.1, -0.3, 0.5), (-0.1, -0.5, 0.3)), False, rules.NOT_SEEN),  # they overlap
    ],
)
def test_what_the_repeats_show_together(rows, reproducible, result):
    assert rules.result_of(repeats(*rows), reproducible, tested=True) == result


def test_repeats_that_cannot_be_judged_alone():
    rows = repeats(UP, UP).assign(shows=rules.NOT_JUDGED)
    assert rules.result_of(rows, False, tested=True) == rules.NOT_REPRODUCIBLE
    assert rules.result_of(rows, False, tested=False) == rules.NOT_KNOWN
    assert rules.result_of(repeats(), False, tested=False) == rules.NOT_KNOWN


@pytest.mark.parametrize(
    ("shared", "donors", "can"),
    [
        (3, None, rules.COMPARED),
        (2, None, rules.FEW_REPEATS),
        (0, None, rules.UNSHARED),
        (0, (3, 3), rules.DONORS),
        (0, (3, 2), rules.FEW_DONORS),
    ],
)
def test_whether_a_condition_can_be_compared(shared, donors, can):
    assert rules.compared(shared, donors) == can


def advice(rows, result, *, imaged=rules.ENOUGH, same=True, needed=np.nan, wells=2, **can):
    return rules.advice_of(result, rows, imaged, same, needed, wells, **can)


def test_advice_nothing_when_reproducible_and_the_control_when_untested():
    assert advice(repeats(UP, UP, UP), rules.REPRODUCIBLE, imaged=rules.NOT_ENOUGH) == (
        rules.NOTHING,
    )
    unshared = advice(repeats(), rules.NOT_KNOWN, can=rules.UNSHARED)
    assert unshared == (rules.CONTROL_TOO,)
    assert advice(repeats(), rules.NOT_KNOWN, can=rules.FEW_DONORS) == (rules.MORE_DONORS,)
    one_well = advice(repeats(UP, UP, UP), rules.REPRODUCIBLE, wells=1)
    assert one_well == (rules.NOTHING, rules.TWO_WELLS)


@pytest.mark.parametrize(("needed", "given"), [(12, rules.MORE_REPEATS), (13, rules.TOO_MANY)])
def test_more_repeats_up_to_three_times_those_of_now(needed, given):
    assert advice(repeats(UP, UP, UP), rules.SEEN, needed=needed) == (given,)


def test_advice_can_be_two_things():
    rows = repeats(UP, UP, UNSURE, wells_differ=True)
    both = (rules.MORE_WELLS, rules.MORE_REPEATS)
    assert advice(rows, rules.SEEN, needed=6) == both
    assert advice(rows, rules.SEEN, needed=6, imaged=rules.NOT_ENOUGH)[0] == rules.MORE_FIELDS
    assert advice(rows, rules.SEEN, needed=6, wells=0) == both[1:]  # no well is named
    # With one well, a second one is asked for once.
    assert advice(rows, rules.SEEN, needed=6, wells=1) == (rules.MORE_REPEATS, rules.TWO_WELLS)
    apart = repeats(UNSURE, UNSURE, UNSURE, wells_differ=True)
    assert advice(apart, rules.NOT_SEEN, needed=99, wells=1) == (rules.TWO_WELLS,)


def test_advice_without_one_direction():
    wide, narrow = (0.1, -0.7, 0.9), (0.1, -0.5, 0.7)
    back = (-0.1, -0.7, 0.5)
    assert advice(repeats(wide, back, back), rules.NOT_SEEN, same=False) == (rules.MORE_WELLS,)
    assert advice(repeats(narrow, back, back), rules.NOT_SEEN, same=False) == (rules.RULED_OUT,)
    unnamed = advice(repeats(wide, back, back), rules.NOT_SEEN, same=False, wells=0)
    assert unnamed == (rules.REPEATS_VARY,)
    assert advice(repeats(UP, DOWN, UP), rules.DISAGREE, same=False) == (rules.CHECK_REPEATS,)
    # No repeat is apart from all the others: the usual variation, nothing to find out.
    given = advice(repeats(UP, DOWN, wide), rules.DISAGREE, same=False)
    assert given == (rules.REPEATS_VARY,)


def test_a_size_that_differs_keeps_the_advice_of_its_direction():
    rows = repeats(UP, NONE, UP)
    given = advice(rows, rules.SIZE_DIFFERS, needed=6)
    assert given == (rules.CHECK_REPEATS, rules.MORE_REPEATS)
    assert rules.follow_of(rules.SIZE_DIFFERS, repeats(UP, NONE), 0.3, 0.5) != ""


def test_few_repeats_and_few_fields_are_always_said():
    assert advice(repeats(UP), rules.SEEN) == (rules.MORE_REPEATS,)
    few = repeats(UP, few_fields=True).assign(shows=rules.NOT_JUDGED)
    assert advice(few, rules.NOT_KNOWN) == (rules.FIVE_FIELDS, rules.MORE_REPEATS)


@pytest.mark.parametrize(
    ("rows", "difference", "words"),
    [
        ((UP,), 0.5, rules.FOLLOW_FIRST),
        ((UP,), 0.49, rules.FOLLOW),
        ((UNSURE,), 0.9, rules.LOOK_AGAIN),
        ((NONE,), 0.0, rules.LITTLE_SO_FAR),
        ((UP, UP), 0.3, rules.FOLLOW_FIRST),  # clear in both, the same way, whatever the size
        ((UP, UNSURE), 0.9, rules.FOLLOW),
        ((UP, UP, UP), 0.9, ""),
    ],
)
def test_what_to_follow_first(rows, difference, words):
    assert rules.follow_of(rules.SEEN, repeats(*rows), difference, rules.FOLLOW_SD) == words


@pytest.mark.parametrize(
    ("held", "needed", "words"),
    [(1, 4, "at least 3"), (2, 6, "3 to 6"), (2, 7, "more than 6"), (2, 13, "more than 6"),
     (2, np.nan, "at least 3"), (3, 5, "")],
)  # fmt: skip
def test_the_guide_for_the_repeats(held, needed, words):
    assert rules.repeats_guide(held, needed) == words
