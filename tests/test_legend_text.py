"""Tests of ``sampling_unit.legend_text``: what a figure legend says for each plotted feature."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest


def _legend_none():
    from morphocoverage.sampling_unit.legend_text import figure_legend

    return figure_legend(None, pd.DataFrame(), "cells")


EXPECTED_LEGEND_NONE = None


def test_legend_none():
    assert _legend_none() == EXPECTED_LEGEND_NONE


def _paired(condition="drug", repeats=3, values="raw", p=0.01):
    """One condition's row of the table across repeats, as ``figure_legend`` reads it."""
    return {
        "feature": "area",
        "condition": condition,
        "repeats": repeats,
        "values": values,
        "change": 4.0,
        "d": 1.0,
        "few_repeats": "",
        "p": p,
    }


def _legend(rows, **drawn):
    from morphocoverage.sampling_unit.legend_text import Drawn, figure_legend

    table = pd.DataFrame(
        [
            {
                "condition": row["condition"],
                "biological_repeat": f"R{r}",
                "observations": 10,
                "control_observations": 10,
                "technical": 1,
                "control_technical": 1,
            }
            for row in rows
            for r in range(row["repeats"])
        ]
    )
    settings = {"control": {"condition": "ctrl"}, "repeat_col": "biological_repeat"}
    contrast = SimpleNamespace(table=table, settings=settings)
    return figure_legend(contrast, pd.DataFrame(rows), "cells", drawn=Drawn(**drawn))


@pytest.mark.parametrize(
    ("scale", "why"), [("difference", "the scale declared"), (None, "a value is not positive")]
)
def test_the_legend_says_why_differences_were_compared(scale, why):
    """A scale the user declared is not a value that is not positive: the sentence goes into a
    paper."""
    said = _legend([_paired()], scale=scale)
    assert "as differences" in said and why in said


def test_each_condition_gets_its_own_reason_for_no_test():
    """One condition in 2 repeats made the legend say of another, in 6, that a test needs 3."""
    nothing = float("nan")
    text = _legend([_paired("A", 2, p=nothing), _paired("B", 6, p=nothing)])
    assert "(A: fewer than 3; B: the repeat effects do not vary or a value is missing)" in text
    assert "Not tested across repeats (fewer than 3)." in _legend([_paired("A", 2, p=nothing)])
