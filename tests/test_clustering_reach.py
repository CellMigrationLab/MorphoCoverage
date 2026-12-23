"""State clustering runs only where it can reach 0.05 (owner, 2026-10-06, audit 10, A4): a
group whose smallest possible p cannot reach 0.05 after Bonferroni over the tests kept is
left out, as every test the design cannot make informative, and a state not found clustered
reads "no clustering shown", never "spread like random"."""

from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from morphocoverage.retrospective._new_states import _null
from morphocoverage.retrospective.report_sampling import profile_answer
from morphocoverage.sampling_unit import fov_clustering
from morphocoverage.sampling_unit.clustering import _chance_of_fewest


def _labelled(planted: bool, seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """18 groups of 10 fields of 20 cells: 14 groups hold one or two labelled cells, which no
    shuffle can show clustered; 4 hold 12, spread at random, or, with ``planted``, the first
    holds them in one field."""
    rng = np.random.default_rng(seed)
    rows, fov_rows = [], []
    for g in range(18):
        labelled = 1 + g % 2 if g < 14 else 12
        cells = np.zeros(200, dtype=bool)
        if planted and g == 14:
            cells[:12] = True  # field 0 holds all of them
        else:
            cells[rng.choice(200, size=labelled, replace=False)] = True
        for f in range(10):
            fov_rows.append({"condition": f"c{g}", "biological_repeat": "R1", "position_id": f})
        for i, state in enumerate(cells):
            rows.append(
                {"condition": f"c{g}", "biological_repeat": "R1", "position_id": i // 20}
                | {"rare": bool(state)}
            )
    return pd.DataFrame(rows), pd.DataFrame(fov_rows)


def test_groups_that_cannot_reach_005_are_left_out_of_the_family():
    objects, fovs = _labelled(planted=True)
    result = fov_clustering(objects, fovs, label_col="rare", states=[True])
    table = result.table
    small = table["state_objects"] < 3
    # One or two cells: no shuffle reaches fewer fields than chance, so never tested.
    assert not table.loc[small, "tested"].any()
    assert table.loc[small, "p_clustered"].isna().all()
    assert table.loc[~small, "tested"].all()
    planted = table[table["condition"] == "c14"].iloc[0]
    # Corrected over the 4 tests that can reach 0.05, not 18: the planted state is clustered.
    assert planted["q_clustered"] <= 0.05
    text = " ".join(result.summary().split())
    assert "in 1 of 4 groups where tested (c14 · repeat R1)" in text
    assert "Not tested in c0 · repeat R1, c1 · repeat R1, c2 · repeat R1 and 11 more" in text


def test_a_state_not_found_clustered_shows_no_clustering_rather_than_random():
    objects, fovs = _labelled(planted=False)
    result = fov_clustering(objects, fovs, label_col="rare", states=[True])
    parts = profile_answer(pd.DataFrame(), [result], None)
    assert any(
        part.startswith("no clustering shown for rare cells in the 4 groups") for part in parts
    )
    assert not any("spread like random" in part for part in parts)


@pytest.mark.parametrize(
    ("sizes", "c"), [((4, 4, 4, 4), 3), ((5, 3, 2, 1), 6), ((6, 1, 1), 5), ((3, 0, 3, 2), 8)]
)
def test_the_chance_of_the_fewest_fields_is_the_exact_one(sizes, c):
    # Every way to place the state's objects among all the objects, one by one.
    field_of = np.repeat(np.arange(len(sizes)), sizes)
    filled = [len(set(field_of[list(chosen)])) for chosen in combinations(range(len(field_of)), c)]
    exact = np.mean(np.array(filled) == min(filled))
    assert _chance_of_fewest(np.array(sizes), c) == pytest.approx(exact, rel=1e-9)


def test_the_tests_kept_do_not_depend_on_the_seed():
    # 18 groups of 8 fields of 20 cells, 4 of them labelled: the best such a group can show is
    # 0.0025, so all 18 can reach 0.05; with the smallest p read from the shuffles drawn, 7 to
    # 13 were kept, depending on the seed (#535).
    rows, rng = [], np.random.default_rng(0)
    for g in range(18):
        labelled = np.isin(np.arange(160), rng.choice(160, size=4, replace=False))
        rows += [
            {
                "condition": f"c{g}",
                "biological_repeat": "R1",
                "position_id": i // 20,
                "rare": bool(x),
            }
            for i, x in enumerate(labelled)
        ]
    objects = pd.DataFrame(rows)
    fovs = objects.drop(columns="rare").drop_duplicates()
    tables = [
        fov_clustering(objects, fovs, label_col="rare", states=[True], random_state=seed).table
        for seed in range(3)
    ]
    for table in tables:
        assert table["tested"].all()
        assert table["p_floor"].tolist() == tables[0]["p_floor"].tolist()


def test_the_new_states_of_chance_count_each_group_at_its_own_rate():
    def most(*groups):
        listed = [{"rate": rate, "fields": fields} for rate, fields in groups]
        return _null(SimpleNamespace(settings={"novelty_null": listed}))[1]

    # 40 fields that are almost never new beside 3 that almost always are: at most 4 by
    # chance (6 with one pooled rate, #533), against every outcome of the 43 fields.
    assert most((0.01, 40), (0.9, 3)) == 4
    low, high = stats.binom(40, 0.01).pmf(range(41)), stats.binom(3, 0.9).pmf(range(4))
    chance = np.outer(low, high)
    total = np.add.outer(np.arange(41), np.arange(4))
    assert chance[total <= 3].sum() < 0.95 <= chance[total <= 4].sum()
    # Groups at one rate, a rate of 0 and a rate of 1: the binomial, 0 and every field.
    assert most((0.05, 60), (0.05, 10)) == stats.binom.ppf(0.95, 70, 0.05)
    assert most((0.0, 12)) == 0 and most((1.0, 12)) == 12
