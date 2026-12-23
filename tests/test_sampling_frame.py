"""The fields imaged beside every position that could have been (retrospective.sampling_frame)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from morphocoverage.distances import share_above
from morphocoverage.retrospective import sampling_frame

SIDE = 12


def _frame(wells: int = 1) -> pd.DataFrame:
    """Every position of a 12 x 12 grid per well, its score rising from left to right."""
    y, x = np.divmod(np.arange(SIDE**2), SIDE)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "condition": "control",
                    "biological_repeat": "R1",
                    "technical_repeat": f"W{w}",
                    "position_id": [f"p{i}" for i in range(SIDE**2)],
                    "x": x * 1.0,
                    "y": y * 1.0,
                    "density": x + np.random.default_rng(w).normal(0, 0.1, SIDE**2),
                }
            )
            for w in range(wells)
        ],
        ignore_index=True,
    )


def _imaged(candidates: pd.DataFrame, rows) -> pd.DataFrame:
    return candidates.iloc[rows][
        ["condition", "biological_repeat", "technical_repeat", "position_id"]
    ].reset_index(drop=True)


def _random(candidates, n=16):
    return np.random.default_rng(3).permutation(len(candidates))[:n]


LOOK = {"score_cols": ["density"], "stage_cols": ("x", "y")}


def test_positions_chosen_at_random_are_supported_and_nothing_stands_out():
    table = _frame()
    found = sampling_frame(table, _imaged(table, _random(table)), selection="random", **LOOK)
    row = found.table.iloc[0]
    assert (row["candidates"], row["eligible"], row["acquired"]) == (144, 144, 16)
    assert row["verdict"] == "supported" and row["as_far"] > 0.05
    assert found.scores.iloc[0]["as_uneven"] > 0.05
    assert found.summary().startswith("✅")


def test_the_highest_scores_are_a_preference_and_the_text_says_what_it_does_to_an_average():
    table = _frame()
    top = np.argsort(-table["density"].to_numpy())[:16]
    found = sampling_frame(table, _imaged(table, top), selection="ranked", **LOOK)
    assert found.table.iloc[0]["verdict"] == "preferential"
    assert found.scores.iloc[0]["imaged_higher"] == 1 and found.scores.iloc[0]["as_uneven"] <= 0.002
    text = " ".join(found.summary().split())
    assert text.startswith("⚠️") and "in 100% of pairs (50% for a random choice)" in text
    assert "describe the choice as well as the sample; nothing is corrected" in text


def test_a_choice_declared_random_that_follows_a_score_is_pointed_out():
    table = _frame()
    top = np.argsort(-table["density"].to_numpy())[:16]
    text = sampling_frame(table, _imaged(table, top), selection="random", **LOOK).summary()
    assert text.startswith("⚠️") and "but look at this" in " ".join(text.split())


def test_without_a_declared_choice_nothing_is_claimed_even_when_it_looks_random():
    table = _frame()
    found = sampling_frame(table, _imaged(table, _random(table)))
    assert found.table.iloc[0]["verdict"] == "unknown"
    assert found.summary().startswith("➖") and "not declared" in found.summary()
    assert any("selection" in m for m in found.settings["missing"])
    assert len(found.settings["missing"]) == 5


def test_every_eligible_position_imaged_needs_no_declaration():
    table = _frame()
    table["eligible"] = table["x"] < 10
    table["exclusion_reason"] = np.where(table["eligible"], None, "bubble")
    found = sampling_frame(table, _imaged(table, np.flatnonzero(table["eligible"])), **LOOK)
    row = found.table.iloc[0]
    assert (row["candidates"], row["eligible"], row["verdict"]) == (144, 120, "supported")
    assert row["excluded_without_reason"] == 0 and "as_far" not in found.table


def test_an_exclusion_is_not_a_preference_and_one_without_a_reason_is_said():
    table = _frame()
    table["eligible"] = table["x"] < 10
    eligible = np.flatnonzero(table["eligible"])
    chosen = np.random.default_rng(4).permutation(eligible)[:16]
    found = sampling_frame(table, _imaged(table, chosen), selection="random", **LOOK)
    row = found.table.iloc[0]
    assert row["verdict"] == "supported" and row["excluded_without_reason"] == 24
    # Compared with the eligible positions only: the excluded right edge is not "left out".
    assert found.scores.iloc[0]["as_uneven"] > 0.05
    assert "exclusion_reason" in found.summary()


def test_fields_side_by_side_leave_parts_of_the_well_far_away():
    table = _frame()
    found = sampling_frame(table, _imaged(table, range(16)), selection="systematic", **LOOK)
    row = found.table.iloc[0]
    assert row["distance"] > 2 * row["random_distance"] and row["as_far"] <= 0.002
    assert "far from any of them" in " ".join(found.summary().split())


def test_a_ranking_over_all_wells_can_leave_a_well_without_a_field():
    table = _frame(wells=2)
    found = sampling_frame(table, _imaged(table, _random(table.iloc[:144])), selection="ranked")
    assert list(found.table["acquired"]) == [16, 0]
    assert "No field was imaged in control · repeat R1 · W1" in found.summary()


@pytest.mark.parametrize(("chances", "verdict"), [(0.1, "supported"), (None, "preferential")])
def test_known_chances_are_fair_only_when_they_are_equal(chances, verdict):
    table = _frame()
    table["inclusion_probability"] = chances or (table["x"] + 1) / 20
    found = sampling_frame(table, _imaged(table, _random(table)), selection="probability")
    assert found.table.iloc[0]["verdict"] == verdict


def test_a_chosen_position_that_failed_is_counted():
    table = _frame()
    chosen = _random(table)
    table["selected"] = np.isin(np.arange(len(table)), chosen)
    found = sampling_frame(table, _imaged(table, chosen[:14]), selection="random")
    assert found.table.iloc[0][["selected", "acquired", "selected_not_acquired"]].tolist() == [
        16, 14, 2,
    ]  # fmt: skip
    assert "2 chosen positions not imaged" in found.summary()


def test_neither_the_order_nor_the_index_of_the_rows_changes_the_answer():
    table = _frame(wells=2)
    fovs = _imaged(table, _random(table, 30))
    first = sampling_frame(table, fovs, selection="random", **LOOK)
    shuffled = table.sample(frac=1, random_state=1)
    again = sampling_frame(shuffled, fovs.iloc[::-1], selection="random", **LOOK)
    pd.testing.assert_frame_equal(first.table, again.table)
    pd.testing.assert_frame_equal(first.scores, again.scores)
    assert first.settings["acquisition"] == again.settings["acquisition"]


@pytest.mark.parametrize(
    ("change", "options", "says"),
    [
        (lambda t: t.iloc[20:], {}, "not in the candidate table"),
        (lambda t: pd.concat([t, t.iloc[:1]]), {}, "lists a position twice"),
        (lambda t: t.drop(columns="technical_repeat"), {}, "no column 'technical_repeat'"),
        (lambda t: t.assign(eligible="yes"), {}, "must hold true or false"),
        (lambda t: t, {"selection": "nicest"}, "selection must be one of"),
        (lambda t: t, {"selection": "probability"}, "inclusion_probability"),
        (lambda t: t, {"score_cols": ["focus"]}, "no score column 'focus'"),
    ],
)
def test_a_table_that_cannot_be_compared_is_refused(change, options, says):
    table = _frame()
    with pytest.raises(ValueError, match=says):
        sampling_frame(change(table), _imaged(table, range(30)), **options)


def test_the_full_text_has_a_row_per_group():
    table = _frame(wells=2)
    found = sampling_frame(table, _imaged(table, _random(table, 30)), selection="random", **LOOK)
    assert found.summary("full").count("control · repeat R1 · W") == 2


def test_the_share_of_pairs_is_the_mann_whitney_u_over_its_pairs():
    values = np.random.default_rng(6).integers(0, 6, 30).astype(float)
    chosen = np.arange(30) < 11
    expected = stats.mannwhitneyu(values[chosen], values[~chosen]).statistic / (11 * 19)
    assert share_above(values, chosen[None])[0] == pytest.approx(expected)
