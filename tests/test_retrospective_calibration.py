"""Tests of ``retrospective.calibration``: the stops of the replays against what they preserved."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from _helpers_sufficiency import POPULATION

from morphocoverage import FixedFOVStrategy
from morphocoverage.outcomes import RelativeMeanError
from morphocoverage.retrospective._run_identity import holdout_identity
from morphocoverage.retrospective.adequacy import adequacy_points
from morphocoverage.retrospective.calibration import (
    StoppingCalibration,
    _median_stop_se,
    _table,
    calibration_summary,
    stopping_calibration,
)
from morphocoverage.retrospective.criteria import OutcomeCriterion
from morphocoverage.retrospective.replay import replay_acquisitions


def _calibration_runs(premature: int, beyond: int, correct: int, unjudged: int = 0) -> pd.DataFrame:
    """Runs of one rule: stops fixed later (premature), not fixable, preserved, and
    not preserved at a stop whose stream could not be judged at its end."""
    rows = []
    kinds = [("not_preserved", "preserved")] * premature
    kinds += [("not_preserved", "not_preserved")] * beyond
    kinds += [("preserved", "preserved")] * correct
    kinds += [("not_preserved", "undefined")] * unjudged
    for i, (at_stop, at_end) in enumerate(kinds):
        rows.append(
            {
                "split": i,
                "order_id": "permuted-0",
                "order": "permuted",
                "strategy": "rule",
                "config_id": "c1",
                "criterion": "mean",
                "stopped": True,
                "stop_fovs": 3 + i % 3,
                "stream_fovs": 20,
                "status_at_stop": at_stop,
                "status_at_end": at_end,
                "holdout": str(i),
            }
        )
    return pd.DataFrame(rows)


def test_p2_9_calibration_headlines_the_stops_not_preserved_with_bounds():
    runs = _calibration_runs(premature=2, beyond=4, correct=4)
    table = _table(runs, [])
    row = table.iloc[0]
    assert row["not_preserved_at_stop"] == pytest.approx(0.6)
    assert row["premature"] == pytest.approx(0.2)
    total = row["premature"] + row["not_preserved_by_stream"]
    assert total == pytest.approx(row["not_preserved_at_stop"])
    text = calibration_summary(StoppingCalibration(runs, table, (), {"labels": {}}))
    assert "60%, 20% to 60% too early" in text
    assert "held-back fields' own noise can also cause" in " ".join(text.split())
    # A median stop carries its Monte Carlo error.
    assert "median (MC SE)" in text and re.search(r"  4 \(\d", text)


def _short_group_replay():
    rng = np.random.default_rng(0)
    rows = [
        {"condition": group, "biological_repeat": "r", "image_file": f"{group}{j}", "a": value}
        for group, n in (("A", 8), ("B", 20))
        for j in range(n)
        for value in rng.normal(10, 1, 20)
    ]
    objects = pd.DataFrame(rows)
    fovs = objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    return replay_acquisitions(
        objects,
        fovs.reset_index(drop=True),
        feature_cols=["a"],
        strategies=[FixedFOVStrategy(3)],
        criteria=[OutcomeCriterion(RelativeMeanError("a"), 0.05, "lower_is_better")],
        objective=POPULATION,
        reservoir_fraction=0.5,
        min_fovs=6,
        n_splits=2,
    )


def test_e2_a_group_too_short_to_decide_never_stopped_rather_than_vanishing():
    replay = _short_group_replay()
    calibration = stopping_calibration(replay)
    short = calibration.table[calibration.table["condition"] == "A"]
    assert len(short) and (short["never_stopped"] == 1.0).all()
    assert "fewer than the 6 fields it waits for before deciding" in calibration.summary(
        detail="full"
    )
    assert "never stopped" in calibration.summary()
    apparent = adequacy_points(replay).apparent
    assert set(apparent["condition"]) == {"A", "B"}
    assert apparent.loc[apparent["condition"] == "A", "first_apparent"].isna().all()


def test_dispersed_orders_are_named_in_every_summary(gradient_replay):
    calibration = stopping_calibration(gradient_replay).summary(detail="full")
    adequacy = adequacy_points(gradient_replay).summary()
    # The full form names the dispersed orders "spread out" in its tables' order column.
    assert re.search(r"\n +spread out +\d+% of \d+", calibration)
    short = stopping_calibration(gradient_replay).summary()
    assert "spread out" in short and "dispersed" not in short
    assert "the same positions spread out" in adequacy and "dispersed" not in adequacy
    full = adequacy_points(gradient_replay).summary(detail="full")
    assert "  Spreading the same positions out: judged on held-back fields" in full
    assert "\n  dispersed:" not in calibration and "\n  dispersed:" not in adequacy


@pytest.mark.parametrize(
    ("runs", "premature", "unjudged", "cell"),
    [
        # One stop fixed, one not, two whose stream could not be judged at its last field.
        (_calibration_runs(1, 1, 0, 2), 0.25, 0.5, "100%, 25% to 100% too early (50% not judged"),
        # No stop shown to be too early: "100%, all too early" before.
        (_calibration_runs(0, 0, 0, 4), 0.0, 1.0, "100%, 0% to 100% too early (100% not judged"),
    ],
)
def test_a_stop_not_judged_at_the_end_is_not_counted_as_too_early(runs, premature, unjudged, cell):
    table = _table(runs, [])
    row = table.iloc[0]
    assert row["not_preserved_at_stop"] == 1.0  # the headline risk is unchanged
    assert row["premature"] == premature and row["not_judged_by_stream"] == unjudged
    kinds = ["premature", "not_preserved_by_stream", "not_judged_by_stream"]
    assert row[kinds].sum() == pytest.approx(row["not_preserved_at_stop"])
    text = " ".join(
        calibration_summary(StoppingCalibration(runs, table, (), {"labels": {}})).split()
    )
    assert cell in text and "whether later fields fixed those stops is unknown" in text


def _stops(by_holdout: list[list[float]], repeated: int = 1) -> pd.DataFrame:
    """Runs of one rule from each hold-out's stops (NaN: never stopped), every hold-out
    drawn again by ``repeated`` splits."""
    rows = [
        {"holdout": str(h), "stopped": not np.isnan(stop), "stop_fovs": stop}
        for _ in range(repeated)
        for h, stops in enumerate(by_holdout)
        for stop in stops
    ]
    return pd.DataFrame(rows)


def test_splits_holding_back_the_same_fields_add_no_precision_to_the_median_stop():
    errors = [_median_stop_se(_stops([[3.0], [15.0]], n), 0) for n in (1, 10, 100)]
    assert errors[0] == pytest.approx(errors[1]) == pytest.approx(errors[2])
    assert _median_stop_se(_stops([[3.0, 9.0]], 10), 0) is None  # one reference
    nan = float("nan")
    assert _median_stop_se(_stops([[3.0, 9.0], [nan, nan]]), 0) is None  # one with a stop


def test_the_error_of_the_median_stop_is_that_of_the_median_shown():
    # The median over all runs, with hold-outs that stop in few or in all of their orders:
    # the bootstrap error against how much that median moves between replays.
    rng = np.random.default_rng(228)

    def replay():
        centres = rng.normal(12, 3, 12)
        return _stops(
            [list(rng.normal(c, 1, 20 if i % 3 else 2).round()) for i, c in enumerate(centres)]
        )

    drawn = [replay() for _ in range(300)]
    actual = np.std([runs["stop_fovs"].median() for runs in drawn], ddof=1)
    errors = [_median_stop_se(runs, 0) for runs in drawn[:60]]
    assert np.mean(errors) == pytest.approx(actual, rel=0.3)


def test_the_holdout_of_a_split_does_not_depend_on_row_order_and_tells_1_from_text():
    fovs = pd.DataFrame({"position_id": [1, 2, 3]})
    assert holdout_identity(fovs, ["position_id"]) == holdout_identity(
        fovs.iloc[::-1], ["position_id"]
    )
    assert holdout_identity(fovs, ["position_id"]) != holdout_identity(
        fovs.astype(str), ["position_id"]
    )
