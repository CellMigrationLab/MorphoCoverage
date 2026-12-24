"""``feature_discovery`` called directly on repeats that each hold one condition (#793)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage._statistics_roles import EXPLORATORY_SCREEN
from morphocoverage.sampling_unit import feature_discovery
from morphocoverage.workflows import Setup, report

FEATURES = ["size", "speed"]
CONTROL = {"condition": "healthy"}


def _patients(shared: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three patients per condition, five fields each; the ill patients' cells are larger.
    ``shared``: the first patient also gave ill cells."""
    rng = np.random.default_rng(0)
    held = [("healthy", f"p{i}") for i in range(3)] + [("ill", f"p{i}") for i in range(3, 6)]
    if shared:
        held.append(("ill", "p0"))
    rows = [
        (condition, patient, patient, f"f{field}", size + (condition == "ill"), speed)
        for condition, patient in held
        for field in range(5)
        for size, speed in rng.normal((10, 5), 1, (8, 2))
    ]
    key = ["condition", "biological_repeat", "repeat_group", "position_id"]
    objects = pd.DataFrame(rows, columns=[*key, *FEATURES])
    return objects, objects[key].drop_duplicates(ignore_index=True)


def _found(objects, fovs, **changes):
    asked = {"features": FEATURES, "control": CONTROL, "observation_unit": "cell", **changes}
    return feature_discovery(objects, fovs, **asked)


def test_unpaired_repeats_get_the_comparison_the_report_gives():
    objects, fovs = _patients()
    found = _found(objects, fovs)
    setup = Setup(readout="size", features=FEATURES, control=CONTROL, observation_unit="cell")
    reported = report(objects, fovs, setup).results["discovery"]
    pd.testing.assert_frame_equal(found.tests, reported.tests[found.tests.columns])
    assert found.settings["acquisition"] == reported.settings["acquisition"]


def test_it_is_exploratory_and_says_why_no_test_across_repeats_ran():
    found = _found(*_patients())
    size = found.tests.set_index("feature").loc["size"]
    assert size["evidence_level"] == EXPLORATORY_SCREEN and not size["confirmed"]
    assert size["evidence_note"] == "t test not assessed: W_REFERENCE_UNPAIRED"
    assert found.tests["p_paired"].isna().all()
    assert "W_REFERENCE_UNPAIRED" in found.summary() and "could be tested" not in found.summary()


def test_a_column_of_the_users_own_may_name_the_repeats():
    names = {"biological_repeat": "patient"}
    objects, fovs = (t.drop(columns="repeat_group").rename(columns=names) for t in _patients())
    found = _found(objects, fovs, repeat_col="patient", group_cols=["condition", "patient"])
    whole = _found(*_patients()).tests
    for column in ("d", "p_cells", "q_cells", "evidence_level"):
        pd.testing.assert_series_equal(found.tests[column], whole[column])


def test_one_shared_repeat_is_still_compared_within_that_repeat():
    found = _found(*_patients(shared=True))
    assert set(found.tests["repeats"]) == {1} and set(found.tests["observations"]) == {40}
    assert found.settings["repeat_col"] == "biological_repeat"
    assert "repeats_unpaired" not in found.settings


def test_a_control_no_field_holds_is_not_an_unpaired_design():
    with pytest.raises(ValueError, match="control"):
        _found(*_patients(), control={"condition": "absent"})
