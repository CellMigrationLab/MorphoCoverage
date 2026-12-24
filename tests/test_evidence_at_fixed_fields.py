"""``data/crick_idr/evidence_at_fixed_fields.py`` on made-up wells whose answer is known."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA = Path(__file__).resolve().parents[1] / "data" / "crick_idr"


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(DATA))
    try:
        yield importlib.import_module("evidence_at_fixed_fields")
    finally:
        sys.path.remove(str(DATA))


def _wells(script, known: bool) -> pd.DataFrame:
    """Half of the wells are hard: right only from field 10; ``known``: the rules' numbers say
    which, else they are noise."""
    rng = np.random.default_rng(0)
    rows = []
    for plate in "ABC":
        for well in range(80):
            hard = well % 2 == 0
            for k in script.LOOKS:
                wrong = hard and k < 10
                number = float(wrong) if known else rng.random()
                named = dict.fromkeys([script.CELLS, *script.rules()], number)
                rows.append(["c", plate, well, k, 0.02 if wrong else 0.001, *named.values()])
    columns = [*script.WELL, "k", "error", script.CELLS, *script.rules()]
    return pd.DataFrame(rows, columns=columns)


def test_a_number_that_knows_the_hard_wells_scores_and_saves_fields(script):
    table = _wells(script, known=True)
    found = script.at_fixed_fields(table[table["k"] == 6], 0.01)
    assert found["brier_gain"].min() == pytest.approx(1)
    assert (found["quarter_1"] == 1).all() and (found["quarter_4"] == 0).all()
    fields = script.adaptive(table, 0.01).groupby("rule")["fields"].mean()
    assert fields.pop("fixed number of fields") == 10
    assert fields.max() < 7  # 3 fields in the easy half, 10 in the hard one


def test_a_number_that_knows_nothing_scores_nothing(script):
    table = _wells(script, known=False)
    found = script.at_fixed_fields(table[table["k"] == 6], 0.01)
    assert found["brier_gain"].max() < 0.05
