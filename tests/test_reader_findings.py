"""What two readers of the reports found on 25 December 2026: a label, a table or a page that said
something else than the sentence beside it, or left out what it holds for. Only words: no number,
answer or limit is tested here."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from _helpers_workflows import _scenario_report

from morphocoverage.retrospective.report_sampling import _unusual_share
from morphocoverage.retrospective.report_status_conditions import _discovery_headline
from morphocoverage.sampling_unit.reagents_text import reagents_parts
from morphocoverage.workflows._population_rule_words import rule_words


def test_the_unusual_cells_are_read_against_the_controls_own_share() -> None:
    groups = pd.DataFrame(
        {
            "condition": ["ctrl", "drug"],
            "status": "ok",
            "reference_group": [True, False],
            "scored": 100,
            "unusual": [4, 9],
            "unusual_share": [0.04, 0.09],
        }
    )
    settings = {"reference": {"condition": "ctrl"}, "quantile": 0.99, "feature_cols": ["a", "b"]}
    said = _unusual_share(SimpleNamespace(groups=groups, settings=settings), "cells")
    end = "against 4% of the controls' own cells, each scored against the other controls)"
    assert said.endswith(end)


def test_a_rule_on_values_divided_by_the_control_says_so() -> None:
    row = pd.Series({"rule": "area > 1.5", "rule_recall": np.nan})
    words = rule_words(row, "cells", True)
    assert "area > 1.5 (times the control's mean)" in words
    assert "control" not in rule_words(row, "cells")


# --- the conditions a difference holds for -------------------------------------------------------


def _headline(shown: dict[tuple[str, str], bool | None]) -> str:
    """The headline of a screen whose tests are ``(feature, condition) -> shown`` (None: no test
    across repeats)."""
    tests = pd.DataFrame(
        [
            {
                "feature": feature,
                "condition": condition,
                "p_paired": np.nan if held is None else 0.01,
                "confirmed": held is True,
                "repeats": 3,
                "status": "ok",
            }
            for (feature, condition), held in shown.items()
        ]
    )
    features = list(dict.fromkeys(tests["feature"]))
    discovery = SimpleNamespace(
        tests=tests,
        ranking=pd.DataFrame({"feature": features, "score": 1.0}),
        settings={},
        confirmed=lambda: list(dict.fromkeys(tests.loc[tests["confirmed"], "feature"])),
    )
    return _discovery_headline(SimpleNamespace(settings={}), discovery)[0]


def test_the_glance_names_the_condition_a_difference_holds_for() -> None:
    said = _headline({("area", "A"): True, ("area", "B"): False, ("area", "C"): None})
    assert "(area), for A; B not shown yet; C not tested across repeats; " in said
    several = _headline(
        {("area", "A"): True, ("area", "B"): False, ("speed", "A"): False, ("speed", "B"): True}
    )
    assert "(area and speed), at least one for A and B; " in several
    assert "(area); " in _headline({("area", "A"): True})  # one condition: nothing to tell apart


def test_the_reagents_name_the_feature_they_are_compared_on() -> None:
    targets = pd.DataFrame(
        [{"target": "KD", "reagents": ["a", "b"], "repeats": 2, "agree": 2, "direction": "lower"}]
    )
    lines, _ = reagents_parts(SimpleNamespace(targets=targets, settings={"feature": "area"}))
    assert "one target (target), on area, against the control" in " ".join(lines[0].split())


# --- a rule not judged ---------------------------------------------------------------------------


def test_the_tables_of_each_group_say_not_judged_where_the_summary_does() -> None:
    # Three fields per group, too few for the per-field bootstrap bound in every group.
    text = _scenario_report("e01_two_repeats").summary("full")
    rows = [x for x in text.splitlines() if "mean-precision rule, per field, 5%  " in x]
    assert "none judged; 4 too few fields" in rows[0]
    assert len(rows) > 1
    for row in rows[1:]:
        assert "not judged" in row and "  no  " not in row
