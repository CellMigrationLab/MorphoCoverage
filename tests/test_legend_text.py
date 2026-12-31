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
    [("difference", "compared as differences."), (None, "some values are not positive")],
)
def test_the_legend_says_why_differences_were_compared(scale, why):
    """A scale the user declared is not a value that is not positive: the sentence goes into a
    paper."""
    said = _legend([_paired()], scale=scale)
    assert "as differences" in said and why in said


def test_green_is_explained_only_where_a_panel_draws_it():
    row = {"shared_repeats": 3, "d": 1.0, "p": 0.2, "p_paired": 0.3, "status": "ok"}
    panels = {"size": "B", "cells": "C", "paired": "D"}
    for p, green in ((0.2, False), (0.01, True)):
        said = _legend([_paired()], panels=panels, pairs=pd.DataFrame([{**row, "p": p}]))
        assert ("Green, p ≤ 0.05." in said) is green


def test_the_heatmap_legend_names_only_the_marks_drawn():
    from morphocoverage.workflows._html_static import marks_text

    given = ("a two-sided paired t-test", "n = 3 biological repeats", "No test.")
    both, ticks, none = (marks_text("cells", m, *given) for m in ("●✓", "✓–", "–"))
    assert "Dots (●)" in both and "Ticks (✓), p ≤ 0.05 also in a two-sided" in both
    assert "●" not in ticks and "randomization test on the cells (exploratory) and in a" in ticks
    assert none == "" and marks_text("cells", "", "", "", "No test.") == "No test."


def test_too_few_values_for_a_heatmap_are_said_without_a_wrong_reason():
    from morphocoverage.workflows._html_heatmap import heatmap

    row = {"feature": "area", "condition": "a", "d": float("nan"), "change": float("nan")}
    tests = pd.DataFrame([row])
    said = heatmap(SimpleNamespace(tests=tests), ["a"])
    assert "No heatmap: too few values for Cohen's d. The figures below" in said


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
    assert drawn.startswith("64 cells in total") and "not shown in A" in drawn


def test_the_panels_of_a_figure_without_a_control_are_in_its_legend():
    from morphocoverage.sampling_unit.legend_text import Drawn, plain_legend

    counts = pd.DataFrame({"condition": list("baba"), "repeat": list("1122"), "n": 9})
    pairs = pd.DataFrame(
        {"d": [1.0, 0.5], "p_paired": 0.01, "paired_values": "log ratios", "shared_repeats": 3}
        | {"normalised": True, "balanced": [True, False]}
    )
    pairs = pairs.assign(p=0.01, status="ok")
    letters = {"size": "B", "cells": "C", "paired": "D"}
    drawn = Drawn(pairs=pairs, panels=letters)
    said = plain_legend("area", counts, "cells", drawn)
    assert said.startswith("area in a and b. (A) Dots")
    assert "by the mean of the condition in the column" in said and "numbers differed. (C)" in said
    assert "(D) P values" in said and said.endswith("not corrected for multiple comparisons.")


def test_the_legend_names_the_panels_and_the_marks_that_the_figure_draws():
    """A figure without panels names none; a pair without a control can be the only one tested,
    and a dash or an equals sign is explained where it is drawn."""
    nothing = float("nan")
    row = {"d": nothing, "p": nothing, "status": "ok", "paired_values": "", "shared_repeats": 2}
    pairs = pd.DataFrame([row | {"p_paired": nothing}, row | {"p_paired": 0.2}])
    pairs.loc[1, ["d", "p", "shared_repeats", "paired_values"]] = [1.0, 0.1, 3, "log ratios"]
    untested = [_paired("A", 2, p=nothing)]
    alone = _legend(untested, panels={})
    assert "(" not in alone.split(" n = ")[0].replace("(values as measured)", "")
    assert "Cohen's d was calculated on the cells" in alone and "(B)" not in alone
    letters = {"size": "B", "cells": "C", "paired": "D"}
    said = _legend(untested, panels=letters, pairs=pairs, wells=2)
    assert "(D) P values of two-sided paired t-tests" in said and "No test was" not in said
    assert "–, not calculated." in said and "=, not" not in said and "Marker shapes, wells" in said


def test_a_repeat_without_the_control_is_used_in_the_other_comparisons():
    from morphocoverage.sampling_unit.legend_text import n_sentence

    held = [("ctrl", "1"), ("a", "1"), ("b", "1"), ("a", "2"), ("b", "2")]
    counts = pd.DataFrame(held, columns=["condition", "repeat"]).assign(n=5)
    said, _ = n_sentence(counts, "ctrl", "cells")
    assert said.count("used only in the other comparisons") == 2
    assert said.index("ctrl, n = 1") < said.index("a, n = 1")  # as in the figure


def test_without_a_condition_the_title_says_all_fields():
    from morphocoverage.sampling_unit.legend_text import plain_legend

    counts = pd.DataFrame({"condition": ["single"], "repeat": ["single"], "n": [7]})
    assert plain_legend("area", counts, "images").startswith("area in all fields. ")
