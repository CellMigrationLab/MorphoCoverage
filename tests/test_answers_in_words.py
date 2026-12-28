"""The answers in words say no more, and no less, than the numbers: whole tables apart from
features, what holds now with 1 or 2 repeats, and what was never tested (audit, 28 December
2026)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from morphocoverage._plots_clusters import _draw_cluster
from morphocoverage._style import Status
from morphocoverage.plots_pairwise import PANEL_TITLES
from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.sampling_unit._discovery_tests import POOLED_CONTROL
from morphocoverage.workflows import PositiveControl, Setup, _html_figures, default_novelty
from morphocoverage.workflows._answers_text import (
    advice_line,
    enough_words,
    result_answer,
    result_line,
)
from morphocoverage.workflows._before_compare import Checks, checked_tables
from morphocoverage.workflows._html_cards import _condition_words, table_checks, tables_first
from morphocoverage.workflows._html_fields import new_states_line
from morphocoverage.workflows._html_figures import TOO_FEW
from morphocoverage.workflows._html_heatmap import NO_SQUARE, heatmap
from morphocoverage.workflows._html_map_sets import only_features
from morphocoverage.workflows._html_needs import MORE_REPRODUCIBLE, next_table
from morphocoverage.workflows._html_style import CSS
from morphocoverage.workflows._populations import _enriched, _headline
from morphocoverage.workflows._positive_measures import control_answer

SETUP = Setup(readout="area", features=("area",), observation_unit="cell")


def _rows(n=3, **given):
    """``n`` results of one condition, as ``ResultAnswers.table`` holds them."""
    row = {
        "feature": [f"f{i}" for i in range(n)],
        "kind": "feature",
        "condition": "drug",
        "repeats": 3,
        "repeats_judged": 3,
        "imaged": rules.ENOUGH,
        "imaged_reason": "",
        "stable_now": True,
        "result": rules.NOT_SEEN,
        "advice": rules.RULED_OUT,
        "more_repeats": np.nan,
        "follow_first": False,
    }
    return pd.DataFrame(row | given)


def test_whole_tables_and_features_are_counted_apart():
    rows = _rows(
        4,
        kind=["feature"] * 3 + ["image embedding"],
        result=[rules.REPRODUCIBLE, rules.REPRODUCIBLE, rules.NOT_SEEN, rules.REPRODUCIBLE],
    )
    assert result_line(rows) == "2 of 3 features, 1 of 1 whole table"
    assert enough_words(rows) == "Yes, for 3 of 3 features, 1 of 1 whole table."


def test_in_short_never_says_yes_for_0_features():
    found = [rules.NOT_SEEN] * 3 + [rules.REPRODUCIBLE]
    rows = _rows(4, kind=["feature"] * 3 + ["image embedding"], result=found)
    assert result_answer(rows) == "0 of 3 features. Whole table: yes."
    assert result_answer(rows[3:]) == "Yes." and enough_words(rows[3:]) == "Yes."
    assert result_answer(rows[:3]) == "No (0 of 3 features)."


def test_a_control_in_other_repeats_asks_for_the_control_not_for_more_repeats():
    rows = _rows(repeats=0, result=rules.CANNOT_TEST, advice=rules.CONTROL_TOO)
    assert advice_line(rows) == "Image the control in every repeat."


def test_one_value_for_each_repeat_never_says_nothing_to_add():
    alone = pd.DataFrame({"shows": [rules.NOT_JUDGED] * 5, "low": np.nan, "high": np.nan})
    alone = alone.assign(few_fields=False, wells_differ=False)
    for same, needed in ((False, np.nan), (True, 40.0)):
        given = rules.advice_of(rules.NOT_REPRODUCIBLE, alone, rules.NOT_JUDGED, same, needed, 0)
        assert given == (rules.REPEATS_VARY,)
    said = advice_line(_rows(repeats=5, advice=rules.REPEATS_VARY))
    assert said == (
        "Not known: the repeats vary too much. More repeats may help; first check why they vary."
    )
    some = _rows(advice=[rules.NOTHING, rules.REPEATS_VARY, rules.NOTHING])
    assert advice_line(some).startswith("Not known for 1 feature: ")


def test_a_ruled_out_large_difference_leaves_smaller_ones_open():
    said = "Nothing, if you look only for large differences (0.8 SD or more)."
    assert advice_line(_rows()) == said


@pytest.mark.parametrize(
    ("repeats", "yes", "now", "said"),
    [
        (1, 3, 1, "Yes, with 3 repeats like this one. Now: 1 of 3 features."),
        (2, 2, 1, "Yes, for 2 of 3 features, with 3 repeats like these. Now: 1 of 3 features."),
        (1, 0, 0, "No (0 of 3 features), even with 3 repeats like this one."),
        (3, 2, 2, "Yes, for 2 of 3 features."),
        (3, 0, 0, "No (0 of 3 features)."),
    ],
)
def test_with_few_repeats_enough_says_what_holds_now(repeats, yes, now, said):
    imaged = [rules.ENOUGH] * yes + [rules.NOT_ENOUGH] * (3 - yes)
    rows = _rows(repeats=repeats, repeats_judged=repeats, imaged=imaged)
    assert enough_words(rows.assign(stable_now=[i < now for i in range(3)])) == said


def test_few_repeats_and_few_fields_are_asked_for_together():
    rows = _rows(repeats=1, advice=f"{rules.FIVE_FIELDS}; {rules.MORE_REPEATS}")
    assert advice_line(rows) == (
        "Repeats: at least 3 in all, each with at least 5 fields for each condition."
    )
    one_well = _rows(repeats=2, imaged=rules.WELLS_UNKNOWN, advice=rules.MORE_REPEATS)
    assert advice_line(one_well).endswith("Use at least 2 wells for each condition.")
    exact = _rows(
        result=rules.REPRODUCIBLE,
        advice=rules.NOTHING,
        imaged=rules.NOT_JUDGED,
        imaged_reason=rules.FEW_FIELDS,
    )
    assert "For their exact size: at least 5 fields" in advice_line(exact)


def test_a_check_that_cannot_conclude_names_the_declared_control():
    positive = PositiveControl({"condition": "known"}, fovs_seen=5)
    judged = {"positive": positive, "novelty": default_novelty(("area",))}
    setup = replace(SETUP, control={"condition": "ctrl"}, **judged)
    rates = pd.DataFrame({"candidate": ["positive", "reference"], "rate": [0.3, 0.3]})
    document = SimpleNamespace(statuses={"controls": Status.NOT_ASSESSED})
    results = {"controls": SimpleNamespace(pooled=rates)}
    answer, none_given = control_answer(
        SimpleNamespace(results=results, setup=setup, document=document), ""
    )
    assert (
        not none_given and "Your positive control known was recognised in 30% of checks" in answer
    )
    answer, none_given = control_answer(
        SimpleNamespace(results={}, setup=SETUP, document=document), ""
    )
    assert none_given and "no positive control was given" in answer


def _tests(**given):
    row = {"feature": ["area"], "condition": "drug", "control_condition": "ctrl", "d": np.nan}
    row |= {"status": POOLED_CONTROL, "q_paired": np.nan, "q_cells": np.nan, "p_cells": np.nan}
    row |= {"confirmed": False, "passes": False, "repeats": 1, "lower": 0, "higher": 1}
    return pd.DataFrame(row | given)


def test_a_condition_that_was_not_screened_has_no_result():
    words, listed = _condition_words(_tests(), [], "cell", "0 of 1")
    assert words == f"not screened: {POOLED_CONTROL}" and not listed


def test_the_heatmap_explains_a_square_without_a_test_and_is_left_out_when_all_are():
    ranking = pd.DataFrame({"feature": ["area", "speed"]})
    both = pd.concat([_tests(), _tests(feature=["speed"], d=0.5, status="tested")])
    drawn = heatmap(SimpleNamespace(tests=both, ranking=ranking, settings={}), ["drug"])
    assert "<svg" in drawn and "Not tested." in drawn
    empty = heatmap(SimpleNamespace(tests=_tests(), ranking=ranking, settings={}), ["drug"])
    assert "<svg" not in empty and NO_SQUARE in empty


def _groups(repeats, context):
    shares = pd.DataFrame(
        {
            "feature": "G1",
            "condition": ["weak", "strong"],
            "share": [0.03, 0.99],
            "control_share": [0.0, 0.0],
            "d": [9.0, 4.0],
            "p_paired": [0.001, 0.02],
            "q_paired": [0.002, 0.02] if repeats >= 3 else np.nan,
            "higher": repeats,
            "lower": 0,
            "repeats": repeats,
        }
    )
    table = pd.DataFrame({"population": ["P1", "G1"], "kind": ["main", "group"]})
    populations = SimpleNamespace(names=["G1"], table=table, settings={})
    return SimpleNamespace(populations=populations, enrichment=shares, context=context, label=None)


def test_the_most_different_condition_has_the_largest_difference_of_shares():
    assert _enriched(_groups(3, {}), "G1").startswith("strong: higher in 3 of 3, 99% vs 0%")


def test_a_group_with_few_repeats_is_described_and_said_not_tested(monkeypatch):
    monkeypatch.setattr("morphocoverage.workflows._populations._found_words", lambda _: "1 group")
    found = _groups(2, {"G1": {"mostly": ("strong", 0.99)}})
    status, said = _headline(found, SETUP, [], [], [])
    assert status is Status.NOT_ASSESSED and "no condition consistently enriched" not in said
    assert "G1: mostly strong, 99% of its cells" in said
    assert said.endswith("the shares are not tested: 2 repeats")


def test_a_warning_of_the_tables_is_said_without_its_code_and_wraps():
    text = "⚠️ Data checks: 1 warning (The design pairs nothing (W_REFERENCE_UNPAIRED): no repeat)."
    checks = table_checks(text, True)
    assert checks.problems == (("The tables", "The design pairs nothing: no repeat"),)
    said, body, _ = checked_tables(checks)
    assert (
        "Please check 1 thing in the tables" in said
        and "Image the control in every repeat." in body
    )
    empty = Checks((("The tables", "4 fields of the FOV table hold no observation"),))
    assert "Normal if nothing was there" in checked_tables(empty)[1]
    assert ".findings td { white-space: normal" in CSS


def test_new_kinds_of_cells_have_a_line_and_an_embedding_no_arrow(monkeypatch):
    found = [("ctrl · 1", "3 new cells"), ("ctrl · 2", "2 new cells")], []
    monkeypatch.setattr("morphocoverage.workflows._html_fields.new_state_fields", lambda _: found)
    line = new_states_line(None, lambda text: text.replace("cell", "nucleus"))
    assert ">2 fields</a> may hold a new kind of nucleus (exploratory)." in line
    sets = {"raw": {"PCA": {"arrows": [["area", 1, 0], ["dino_7", 0, 1]]}, "UMAP": None}}
    only_features(sets, ["area"])
    assert sets["raw"]["PCA"]["arrows"] == [["area", 1, 0]]


def test_the_front_of_a_card_keeps_the_tables_and_the_details_the_method():
    table = '<div class="table-wrap"><table><tr><td>G1</td></tr></table></div>'
    assert tables_first(f"<p>How.</p>{table}<p>Why.</p>") == (table, "<p>How.</p><p>Why.</p>")


def test_the_plan_names_no_repeats_that_bring_nothing():
    row = {"about": MORE_REPRODUCIBLE, "feature": "", "reason": "", "have_repeats": 3, "of": 3}
    row |= dict.fromkeys(("fields_per_well", "fields_per_condition", "have_fields"), np.nan)
    for now, said in ((3, "Nothing to gain: all are reproducible."), (2, "No more are expected")):
        needs = pd.DataFrame([row | {"repeats": 6.0, "now": now, "results": now}])
        assert said in next_table(needs, {}, str)


@pytest.mark.parametrize(("each", "lines"), [(1, 0), (4, 2)])
def test_a_repeat_with_one_value_has_its_point_and_no_median(each, lines):
    rows = pd.DataFrame({"condition": "drug", "area": np.arange(float(each))})
    layout = SimpleNamespace(technical_col=None, pooled_cols=())
    ax = Figure().add_subplot()
    slot, every = (0.0, 1.0), np.ones(each, dtype=bool)
    values = rows["area"].to_numpy()
    _draw_cluster(ax, slot, every, values, rows, layout, "red", np.random.default_rng(0))
    assert len(ax.collections) - 1 == lines


def test_a_panel_of_dashes_only_is_not_drawn(monkeypatch):
    pairs = pd.DataFrame({"status": [TOO_FEW, TOO_FEW]})
    monkeypatch.setattr(_html_figures, "panel_words", lambda *_: dict.fromkeys(PANEL_TITLES, ""))
    figure = SimpleNamespace(pairwise=pairs)
    drawn = _html_figures._pair_row("area", {"raw": figure}, [("raw", None)])
    assert "every value" not in drawn and drawn.count("pl-pair") == 1
    pairs.loc[0, "status"] = "tested"
    drawn = _html_figures._pair_row("area", {"raw": figure}, [("raw", None)])
    assert "Not drawn" not in drawn and drawn.count("pl-pair") == 3
