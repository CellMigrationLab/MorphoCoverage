"""The pure rules behind the answers: whether a difference is reproducible across the repeats, and
the fields for a precise mean of each well."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit import experiment_needs as needs
from morphocoverage.sampling_unit import repeats_verdict as rule
from morphocoverage.workflows.answers import next_time
from morphocoverage.workflows.answers.words import Words


@pytest.mark.parametrize(
    ("p", "lower", "higher", "n", "confirmed", "verdict"),
    [
        (0.01, 0, 3, 3, None, rule.CONFIRMED),
        (0.01, 1, 6, 7, None, rule.CONFIRMED),  # one repeat the other way: the test decides
        (0.01, 1, 6, 7, False, rule.NO_CANDIDATE),
        (0.3, 1, 6, 7, None, rule.MIXED),
        (np.nan, 1, 1, 2, None, rule.MIXED),
        (0.01, 0, 2, 2, None, rule.NOT_TESTED),
        (np.nan, 0, 3, 3, None, rule.NOT_ASSESSED),
        (0.01, 0, 3, 3, False, rule.NO_CANDIDATE),
        (0.3, 0, 3, 3, None, rule.NOT_SIGNIFICANT),
    ],
)
def test_one_rule_says_what_is_reproducible(p, lower, higher, n, confirmed, verdict):
    assert rule.repeats_verdict(p, lower, higher, n, confirmed) == verdict


def _wells(*needed):
    return pd.DataFrame(
        {
            "feature": "area",
            "fields": 6.0,
            "filled": 6,
            "error": 0.1,
            "needs": needed,
            "precise_with": np.nan_to_num(needed, nan=5.0),
            "target": 0.05,
        }
    )


@pytest.mark.parametrize(
    ("needed", "counted", "asked", "said"),
    [
        ((np.nan, 20.0, 12.0), (3, 1, 0, 20.0), 20, "20"),
        # One well needs more than any number that is given: so does the plan, and never the most
        # of the others.
        ((np.nan, 20.0, np.inf), (3, 1, 1, np.inf), np.inf, "more than 1000"),
        ((np.nan, np.nan, np.nan), (3, 3, 0, np.nan), 5, "about 5 in the well"),
    ],
)
def test_the_fields_for_a_precise_mean_are_those_of_the_well_that_needs_most(
    needed, counted, asked, said
):
    wells = needs.precise_wells(_wells(*needed))
    assert tuple(wells) == pytest.approx(counted, nan_ok=True)
    table = needs.experiment_needs(pd.DataFrame(), _wells(*needed), "area", 18.0, True)
    row = table.set_index("about").loc[needs.MEANS]
    assert row["fields_per_well"] == asked and row["limit"] == 0.05
    assert said in next_time.answer(Words(), table, pd.DataFrame())
