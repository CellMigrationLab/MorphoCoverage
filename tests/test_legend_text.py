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
    ("scale", "why"),
    [("difference", "as declared for this feature"), (None, "some values are not positive")],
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
    assert "(A: fewer than 3 repeats; B: the difference does not vary between repeats" in text
    assert "No test was performed across repeats (fewer than 3 repeats)." in _legend(
        [_paired("A", 2, p=nothing)]
    )


def test_a_figure_without_a_comparison_has_a_legend_in_prose():
    from morphocoverage.sampling_unit.legend_text import plain_legend

    counts = pd.DataFrame({"condition": ["a", "a", "b"], "repeat": ["1", "2", "1"], "n": [9, 7, 8]})
    said = plain_legend("area", counts, "cells")
    assert said.startswith("area in a and b. Dots show individual cells (values as measured)")
    assert said.endswith(
        "n = 2 biological repeats (24 cells in total, at least 7 per condition and repeat)."
    )
    assert "(A)" not in said


def test_the_legend_of_an_unpaired_design_names_no_panel_that_is_not_drawn():
    row = {
        "condition": "drug", "biological_repeat": None, "observations": 10,
        "control_observations": 10, "technical": 1, "control_technical": 1,
    }  # fmt: skip
    from morphocoverage.sampling_unit.legend_text import figure_legend

    settings = {"control": {"condition": "ctrl"}, "repeat_col": None}
    settings["design"] = settings["repeat_pairing_code"] = "unpaired"
    contrast = SimpleNamespace(table=pd.DataFrame([row]), settings=settings)
    said = figure_legend(contrast, pd.DataFrame([_paired(p=float("nan"))]), "cells")
    assert ("(B)" in said) == ("because the design is unpaired" not in said)


def test_many_conditions_are_counted_not_listed():
    said = _legend([_paired(f"si{i}") for i in range(9)])
    assert said.startswith("area in 10 conditions.") and "Mean relative to" not in said


def test_values_divided_by_the_control_are_counted_only_where_they_are_drawn():
    """b1 has no cB in one repeat: 16 cells that a normalised figure does not draw."""
    from morphocoverage.sampling_unit.legend_text import n_sentence

    held = [("cB", "1"), ("cB", "2"), ("b1", "1"), ("b1", "2"), ("b1", "3")]
    counts = pd.DataFrame(held, columns=["condition", "repeat"]).assign(n=16)
    raw, _ = n_sentence(counts, None, "cells", pairs=[("b1", "cB")])
    drawn, _ = n_sentence(counts, None, "cells", pairs=[("b1", "cB")], divided=True)
    assert raw.startswith("80 cells in total") and "not compared" in raw
    assert drawn.startswith("64 cells in total") and "not shown" in drawn


def test_the_panels_of_a_figure_without_a_control_are_in_its_legend():
    from morphocoverage.sampling_unit.legend_text import plain_legend

    counts = pd.DataFrame({"condition": list("baba"), "repeat": list("1122"), "n": 9})
    pairs = pd.DataFrame(
        {"d": [1.0, 0.5], "p_paired": 0.01, "paired_values": "log ratios", "shared_repeats": 3}
        | {"normalised": True, "balanced": [True, False]}
    )
    said = plain_legend("area", counts, "cells", pairs=pairs)
    assert said.startswith("area in a and b. (A) Dots")
    assert "by the mean of the condition in the column" in said and "numbers differed. (C)" in said
    assert "(D) P values" in said and said.endswith("not corrected for multiple comparisons.")
