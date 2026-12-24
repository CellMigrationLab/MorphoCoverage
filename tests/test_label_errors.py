"""The simulation of wrong labels (data/simulations/label_errors.py) does what it says, on few
samples."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "simulations"))

import label_errors


def test_the_count_asked_of_a_field_is_the_smallest_that_mislabels_rarely_reach():
    for n in (10, 40, 200):
        m = int(label_errors.needed(np.array([n]), 0.01, "more than mislabels give")[0])
        reach = [stats.binom.sf(k - 1, n, 0.01) for k in (m - 1, m)]
        assert reach[1] <= label_errors.FALSE_FIELD < reach[0]
    assert label_errors.needed(np.array([40]), 0.01, "one cell")[0] == 1


def test_a_state_that_does_not_exist_is_seen_as_soon_as_labels_are_wrong(monkeypatch):
    monkeypatch.setattr(label_errors, "REPLICATES", 40)
    found = label_errors.rare(np.random.default_rng(0)).set_index(
        ["state", "cells", "errors", "counted"]
    )
    wrong = found.loc[("absent", 40, "1% false", "one cell")]
    assert wrong["said_seen"] == wrong["seen_wrongly"] == 1 and wrong["fields"] < 15
    expected = 1 - np.exp(-40 * 0.01)
    assert wrong["field_called_positive"] == pytest.approx(expected, abs=0.03)
    right = found.loc[("absent", 40, "perfect", "one cell")]
    assert right["said_seen"] == 0 and right["ruled_out"] == 1 and right["fields"] == 28
    assert found.loc[("present", 40, "perfect", "one cell")]["seen_wrongly"] == 0


def test_wrong_labels_invent_states_and_leave_the_coverage_high(monkeypatch):
    monkeypatch.setattr(label_errors, "REPLICATES", 40)
    found = label_errors.states(np.random.default_rng(0)).set_index(["cells", "error"])
    assert found.loc[(40, 0.0)]["states_seen"] == found.loc[(40, 0.0)]["real_states_seen"]
    assert found.loc[(40, 0.01)]["chao2"] > 10 and found.loc[(40, 0.01)]["coverage"] > 0.95
