"""The rules behind the answers in words say no more, and no less, than the numbers: image
embeddings apart from features, what holds with 1 or 2 repeats, and what was never tested (audit,
28 December 2026)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from morphocoverage._condition_ids import PairingRefused
from morphocoverage._plots_clusters import _draw_cluster
from morphocoverage._style import Status
from morphocoverage.plots_pairwise import PANEL_TITLES
from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.sampling_unit._discovery_tests import NO_SPREAD
from morphocoverage.workflows import _html_figures, _html_next, _html_plan
from morphocoverage.workflows._html_answers import glance_table, next_table
from morphocoverage.workflows._html_figures import TOO_FEW
from morphocoverage.workflows._html_heatmap import heatmap
from morphocoverage.workflows._html_map_sets import only_features
from morphocoverage.workflows._html_style import CSS
from morphocoverage.workflows._populations import enriched
from morphocoverage.workflows._said import _share, _to_add, in_tables
from morphocoverage.workflows.answers import (
    compared,
    conditions,
    enough,
    fields,
    known,
    next_time,
    plan,
    short,
)
from morphocoverage.workflows.answers.next_time import REPRODUCIBLE
from morphocoverage.workflows.answers.words import Words

WORDS = Words()


def _rows(n=3, **given):
    """``n`` results of one condition, as ``ResultAnswers.table`` holds them."""
    row = {
        "feature": [f"f{i}" for i in range(n)],
        "kind": "feature",
        "condition": "drug",
        "control": "ctrl",
        "compared": rules.COMPARED,
        "repeats": 3,
        "repeats_judged": 3,
        "donors": 0,
        "control_donors": 0,
        "wells": 2,
        "difference": 1.0,
        "imaged": rules.ENOUGH,
        "imaged_reason": "",
        "result": rules.NOT_SEEN,
        "advice": rules.RULED_OUT,
        "d": np.nan,
        "change": "",
        "more_repeats": np.nan,
        "repeats_needed": np.nan,
        "repeats_guide": "",
        "fields_needed": np.nan,
        "fields_per_well": 4.0,
        "one_well": "",
        "follow_first": False,
    }
    return pd.DataFrame(row | given)


def test_the_features_with_the_largest_difference_are_named_first():
    """By d, whatever its sign; without a d by the fold change (owner, 2026-12-29)."""
    rows = _rows(4, result=[rules.REPRODUCIBLE] * 3 + [rules.NOT_SEEN], d=[0.2, -1.5, 0.9, 3.0])
    assert conditions.counted(rows)["names"] == "f1, f2 and f0"
    folds = _rows(3, result=[rules.REPRODUCIBLE] * 3, change=["×0.86", "×0.28", "×1.50"])
    assert conditions.counted(folds)["names"] == "f1, f2 and f0"
    neither = _rows(3, result=[rules.REPRODUCIBLE] * 3, change=["+2.1", "", "-0.4"])
    assert conditions.counted(neither)["names"] == "f0, f1 and f2"


def test_an_image_embedding_is_counted_apart_from_the_features():
    rows = _rows(
        4,
        kind=["feature"] * 3 + ["image embedding"],
        result=[rules.NOT_SEEN] * 3 + [rules.REPRODUCIBLE],
    )
    features, whole = sorted(conditions.groups(rows), key=lambda g: g.whole)
    assert (features.name, whole.name) == ("drug", "drug, f3")
    assert conditions.short(WORDS, features) == "No (0 of 3 features)."  # never "Yes, for 0"
    assert conditions.short(WORDS, whole) == "Yes."
    assert enough.line(WORDS, features.rows) == "Yes, for all 3 features."
    assert enough.line(WORDS, whole.rows, "embedding") == "Yes."


@pytest.mark.parametrize(
    ("repeats", "yes", "said"),
    [
        (1, 3, "Yes, for all 3 features, if you image 3 repeats like this one."),
        (2, 2, "Yes, for 2 of 3 features, if you image 3 repeats like these."),
        (1, 0, "No (0 of 3 features), even with 3 repeats like this one."),
        (3, 2, "Yes, for 2 of 3 features."),
        (3, 0, "No (0 of 3 features)."),
    ],
)
def test_with_few_repeats_enough_is_said_for_3_repeats(repeats, yes, said):
    imaged = [rules.ENOUGH] * yes + [rules.NOT_ENOUGH] * (3 - yes)
    rows = _rows(repeats=repeats, repeats_judged=repeats, imaged=imaged)
    assert enough.line(WORDS, rows) == said


@pytest.mark.parametrize(
    ("given", "said"),
    [
        (
            {"repeats": 0, "advice": rules.CONTROL_TOO},
            "Image drug and its control in the same repeats.",
        ),
        (
            {"repeats": 5, "advice": rules.REPEATS_VARY},
            (
                "The number of repeats is not known. The direction or the size changes between "
                "repeats."
            ),
        ),
        ({}, "No large difference (0.8 SD or more). To look for a smaller one, add repeats."),
        (
            {"repeats": 1, "advice": f"{rules.FIVE_FIELDS}; {rules.MORE_REPEATS}"},
            (
                "At least 5 fields for each condition in each repeat. Repeats: at least 3 in all, "
                "each with its control."
            ),
        ),
        (
            {
                "repeats": 2,
                "advice": f"{rules.MORE_REPEATS}; {rules.TWO_WELLS}",
                "repeats_guide": ["3 to 6", "more than 6", "more than 6"],
            },
            (
                "Repeats: at least 3 in all, each with its control; more than 6 for 2 features. At "
                "least 2 wells for each condition in each repeat: with 1, a difference can come "
                "from the well, not from drug."
            ),
        ),
        (
            {"advice": rules.MORE_FIELDS, "fields_needed": [22, 71, 30]},
            "More fields in each well for 3 features (about 22 to 71).",
        ),
        (
            {"advice": rules.MORE_FIELDS, "fields_needed": [8, np.inf, np.inf]},
            (
                "More fields in each well for 3 features (about 8; more than "
                f"{rules.PRACTICAL} times for 2)."
            ),
        ),
        (
            {"repeats": 3, "advice": rules.MORE_REPEATS, "more_repeats": [2, np.nan, np.nan]},
            "More repeats for 3 features (about 5 in all; not known for 2).",
        ),
        (
            {"advice": rules.TOO_MANY, "repeats_needed": [22, np.inf, 28]},
            (
                "Many more repeats than you have would be needed (about 22 to 28, or more than 30 "
                "in all)."
            ),
        ),
    ],
)
def test_what_to_add_is_asked_for_together(given, said):
    assert " ".join(plan.lines(WORDS, _rows(**given))) == said


def test_the_repeats_are_those_of_the_next_experiment():
    """One number of repeats in the advice and in the plan, and how many results it brings."""
    needed = pd.Series([4.0, 6.0, 11.0])
    rows = _rows(repeats=3, advice=rules.MORE_REPEATS, more_repeats=needed - 3).assign(
        repeats_needed=needed
    )
    for planned, said in (
        (6, "(about 4 to 11 in all; with 6, about 2 of them reproducible)."),
        (12, "(about 4 to 11 in all)."),
        (3, "(about 4 to 11 in all)."),
        (np.nan, "(about 4 to 11 in all)."),
    ):
        [line] = plan.lines(WORDS, rows, planned=planned)
        assert line.startswith("More repeats for 3 features") and line.endswith(said)


def test_more_wells_have_their_reason():
    rows = _rows(repeats=3, advice=rules.MORE_WELLS, wells=2)
    rows["same_direction"], rows["follow"] = [True, False, False], ""
    wells = "More wells in the next repeats"
    said = "the wells differ too much or the direction changes between repeats"
    assert plan.lines(WORDS, rows) == [f"{wells} for 3 features: {said}."]
    first = plan.add(WORDS, next(rows.itertuples()))[0]
    assert first == f"{wells} (you have 2): the wells differ too much"
    rows["result"] = rules.SIZE_DIFFERS  # the odd repeat shows almost no difference
    assert "too much or the size changes between repeats" in plan.lines(WORDS, rows)[0]


def test_in_short_gives_each_advice_a_line_without_its_reasons():
    rows = _rows(repeats=3, advice=rules.MORE_WELLS, wells=2)
    rows["same_direction"], rows["more_repeats"] = [True, False, False], 6.0
    rows["advice"] = [
        f"{rules.CHECK_REPEATS}; {rules.MORE_WELLS}",
        f"{rules.MORE_WELLS}; {rules.MORE_REPEATS}",
        rules.REPEATS_VARY,
    ]
    said = plan.lines(WORDS, rows, brief=True)
    assert sorted(said) == [
        "Find out why the repeats differ: 1 feature.",
        "More repeats (about 9 in all): 1 feature.",
        "More wells in the next repeats: 2 features.",
        "The number of repeats is not known: 1 feature.",
    ]


def test_the_copies_and_the_other_fields_have_a_count_each():
    status, said = fields.answer(WORDS, 4, 133, copies=6)
    assert said == "6 copies of fields and 4 of 133 fields to check."
    assert status is Status.PROBLEM
    assert fields.answer(WORDS, 0, 133, copies=1)[1] == "1 copy of a field to check."
    found = {"images": 0, "copies": 6, "fields": 4, "tables": 0}
    assert short.first_line(WORDS, found) == "To check first: 6 copies of fields and 4 fields."
    said = short.first_line(WORDS, {"fields": 1}, per_field=2)
    assert said == "To check first: 1 field and the number of cells per field in 2 conditions."


def test_one_value_for_each_repeat_has_the_repeats_of_the_plan():
    alone = pd.DataFrame({"shows": [rules.NOT_JUDGED] * 5, "low": np.nan, "high": np.nan})
    alone = alone.assign(few_fields=False, wells_differ=False, same_mean=False, difference=1.0)
    for needed, said in (
        (np.nan, rules.REPEATS_VARY),
        (18.0, rules.MORE_REPEATS),
        (22.0, rules.TOO_MANY),
        (np.inf, rules.TOO_MANY),
    ):
        given = rules.advice_of(rules.NOT_REPRODUCIBLE, alone, rules.NOT_JUDGED, False, needed, 0)
        assert given == (said,)


def test_the_fields_there_are_never_the_number_that_is_asked():
    rows = _rows(1, advice=rules.MORE_FIELDS, fields_needed=22.0, fields_per_well=21.6, follow="")
    said = plan.add(WORDS, next(rows.itertuples()))
    assert said == ["Fields: about 22 in each well (you have 21.6)"]


@pytest.mark.parametrize(
    ("condition", "given", "said"),
    [
        (None, {}, known.TEXT.answers["unnamed"]),
        ("other", {}, known.TEXT.answers["not compared"]),
        ("drug", {"result": [rules.REPRODUCIBLE, rules.NOT_SEEN]}, "Yes: 1 of 2 results is"),
        (
            "drug",
            {"compared": rules.FEW_REPEATS, "seen": 1},
            "Seen for drug: 2 of 2 results. Reproducible: not",
        ),
        ("drug", {}, "No: 0 of 2 results for drug."),
    ],
)
def test_a_known_effect_is_answered_from_the_positive_controls_results(condition, given, said):
    table = _rows(2, **{"seen": 0} | given)
    assert known.answer(WORDS, table, condition)[1].startswith(said)


@pytest.mark.parametrize(
    ("can", "said"),
    [
        (
            rules.UNSHARED,
            (
                "Not known: no repeat holds both drug and its control. If the repeats are "
                'different patients or animals, write design = "unpaired" under [entry] in the '
                "settings file."
            ),
        ),
        (rules.FEW_DONORS, "Not known: 2 and 4 donors, at least 3 each are needed."),
    ],
)
def test_why_a_condition_has_no_result(can, said):
    rows = _rows(compared=can, donors=2, control_donors=4)
    assert compared.why_not(WORDS, rows) == said
    assert compared.nothing_compared(WORDS, 1) == "Only one condition: nothing to compare."
    assert "name your control" in compared.nothing_compared(WORDS, 2)


def _tests(**given):
    row = {"feature": ["area"], "condition": "drug", "control_condition": "ctrl", "d": np.nan}
    row |= {"status": NO_SPREAD, "p_paired": np.nan, "p_cells": np.nan, "change": np.nan}
    row |= {"confirmed": False, "passes": False, "repeats": 1, "lower": 0, "higher": 1}
    return pd.DataFrame(row | given)


def test_the_heatmap_explains_a_square_without_a_test_and_is_left_out_when_all_are():
    ranking = pd.DataFrame({"feature": ["area", "speed"]})
    both = pd.concat([_tests(), _tests(feature=["speed"], d=0.5, status="tested")])
    drawn = heatmap(SimpleNamespace(tests=both, ranking=ranking, settings={}), ["drug"])
    assert "<svg" in drawn and "Not tested." in drawn
    empty = heatmap(SimpleNamespace(tests=_tests(), ranking=ranking, settings={}), ["drug"])
    assert "<svg" not in empty and conditions.TEXT.heatmap["none"] in empty


@pytest.mark.parametrize(("repeats", "untested"), [(3, False), (2, True)])
def test_the_most_different_condition_has_the_largest_difference_of_shares(repeats, untested):
    shares = pd.DataFrame(
        {
            "feature": "G1",
            "condition": ["weak", "strong"],
            "share": [0.03, 0.99],
            "control_share": [0.0, 0.0],
            "d": [9.0, 4.0],
            "p_paired": [0.002, 0.02] if repeats >= 3 else np.nan,
            "higher": repeats,
            "lower": 0,
            "repeats": repeats,
            "found": 10.0,
            "expected": 0.0,
            "middle": "day2" if repeats == 3 else "day1 and day2",
        }
    )
    said = enriched(SimpleNamespace(enrichment=shares), "G1")
    rare = enriched(SimpleNamespace(enrichment=shares.assign(found=4)), "G1", "nuclei")
    assert rare.count("too few nuclei") == (1 if untested else 2)  # with a warning, never left out
    assert said.startswith(f"strong: higher in {repeats} of {repeats}, 99% vs 0%")
    assert ("99% vs 0% in day2" in said) != ("99% vs 0%, the mean of day1 and day2" in said)
    assert said.endswith(", not tested") == untested
    # Another condition with p ≤ 0.05 is named too, as in the Details.
    assert ("; weak: higher in 3 of 3, 3.0% vs 0% in day2, p 0.002" in said) != untested


def test_what_to_check_in_the_tables_is_said_without_its_code_and_wraps():
    warnings = [
        SimpleNamespace(code="W_REFERENCE_UNPAIRED", title="The design pairs nothing"),
        SimpleNamespace(code="fields_without_observations", title="4 fields hold nothing"),
    ]
    overview = SimpleNamespace(warnings=warnings, value_checks=[])
    first, second = in_tables(WORDS, {"overview": overview})
    assert first[0] == "The design pairs nothing" and "W_" not in " ".join(first)
    assert second == ("4 fields hold nothing", fields.TEXT.tables["empty"])
    assert ".findings td { white-space: normal" in CSS


def test_an_embedding_has_no_arrow_on_the_map():
    sets = {"raw": {"PCA": {"arrows": [["area", 1, 0], ["dino_7", 0, 1]]}, "UMAP": None}}
    only_features(sets, ["area"])
    assert sets["raw"]["PCA"]["arrows"] == [["area", 1, 0]]


def test_the_plan_names_no_repeats_that_bring_nothing():
    row = {"about": REPRODUCIBLE, "feature": "", "reason": "", "have_repeats": 3, "of": 3}
    row |= dict.fromkeys(
        ("limit", "fields_per_well", "fields_per_condition", "have_fields"), np.nan
    )
    for now, said in (
        (3, ">Enough<"),
        (2, "Even with 6 repeats, no more reproducible"),
    ):
        needs = pd.DataFrame([row | {"repeats": 6.0, "now": now, "results": now}])
        assert said in next_table(WORDS, needs)
    # A condition with fewer than 3 repeats can still bring some.
    table = _rows(repeats=[3, 3, 2], advice=rules.MORE_REPEATS)
    assert "Even with" not in (shown := next_table(WORDS, needs, table))
    assert "<td>At least 3 in all, each with its control.</td>" in shown
    assert next_time.repeats(WORDS, needs, table).startswith("Repeats: at least 3 in all")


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
    pairs = pd.DataFrame({"status": [TOO_FEW, TOO_FEW], "few_repeats": ["", ""]})
    monkeypatch.setattr(_html_figures, "panel_words", lambda *_: dict.fromkeys(PANEL_TITLES, ""))
    figure = SimpleNamespace(pairwise=pairs)
    drawn = _html_figures._pair_row("area", figure, SimpleNamespace(unit_words="cells"))
    assert "every value" not in drawn and drawn.count("pl-pair") == 1
    pairs.loc[0, "status"] = "tested"
    drawn = _html_figures._pair_row("area", figure, SimpleNamespace(unit_words="cells"))
    assert "Not drawn" not in drawn and drawn.count("pl-pair") == 3


@pytest.mark.parametrize(("p", "said"), [(0.01, "share yes"), (0.2, "share no")])
def test_the_rare_share_is_reproducible_by_the_rule_of_the_features(p, said):
    """The test decides, also with one repeat the other way (owner, 29 December 2026)."""
    row = {"feature": ["mitotic share"], "condition": "drug", "control_condition": "ctrl"}
    row |= {"p_paired": p, "lower": 1, "higher": 6, "repeats": 7, "confirmed": p <= 0.05}
    settings = {"share": "mitotic share", "shares": {"drug": 0.2, "ctrl": 0.1}}
    found = {"discovery": SimpleNamespace(tests=pd.DataFrame(row), settings=settings)}
    setup = SimpleNamespace(rare_label="mitotic")
    named, held = ("drug", "ctrl"), (0.2, 0.1)
    expected = conditions.share(WORDS, "mitotic", named, held, said == "share yes")
    assert _share(WORDS, found, setup, "drug") == expected


def test_the_next_experiment_and_did_i_image_enough_give_the_same_condition():
    """3 repeats of which 2 can be judged: one said "if you image 3 repeats", the other not."""
    rows = _rows(repeats=3, repeats_judged=2)
    assert "if you image 3 repeats" in enough.line(WORDS, rows)
    assert next_time._planned(rows) == next_time.TEXT.planned
    assert next_time._planned(_rows()) == ""


def test_the_advice_of_one_report_agrees_with_itself():
    """A number of fields says more than "at least 5"; the repeats of the next experiment are
    never left out of the short line; one uncertain result is not "0 of 1" (audit, 29 Dec 2026)."""
    asked = f"{rules.FIVE_FIELDS}; {rules.MORE_FIELDS}"
    rows = _rows(1, advice=asked, fields_needed=15, fields_per_well=9, follow="")
    assert plan.add(WORDS, next(rows.itertuples())) == [
        "Fields: about 15 in each well (you have 9)"
    ]
    others = [rules.MORE_FIELDS, rules.MORE_FIELDS, rules.MORE_WELLS, rules.MORE_REPEATS]
    rows = _rows(4, advice=others, fields_needed=np.inf, same_direction=True, repeats_needed=8.0)
    rows["more_repeats"] = [np.nan, np.nan, np.nan, 5]
    said = plan.lines(WORDS, rows, planned=12, brief=True, most=1)
    assert said[-2:] == ["More repeats (about 8 in all): 1 feature.", "And 1 more: see Details."]
    rows = _rows(1, imaged=rules.SIZE_UNCERTAIN)
    assert enough.line(WORDS, rows) == enough.TEXT.lines["one uncertain"]


def test_conditions_with_few_repeats_say_how_many_are_needed():
    groups = [conditions.Group(c, c, _rows(compared=rules.FEW_REPEATS), False) for c in ("a", "b")]
    assert conditions.total(WORDS, groups).startswith("Not known: at least 3 repeats")


def test_a_group_is_planned_for_only_with_a_rule(monkeypatch):
    """The clearest group of all, found by an embedding, has none: the next one is planned."""
    table = pd.DataFrame({"population": ["G1", "G2"], "rule": ["", "area > 40"]})
    found = SimpleNamespace(populations=SimpleNamespace(table=table), enrichment=None, context={})
    monkeypatch.setattr(_html_next, "one_image_groups", lambda _: [])
    monkeypatch.setattr(_html_next, "tested_populations", lambda _: ["G1", "G2"])
    assert _html_next._chosen_population(found).name == "G1"
    assert _html_next._chosen_population(found, ruled=True).name == "G2"


def test_no_group_is_planned_for_where_its_rule_cannot_be_read(monkeypatch):
    """Values relative to the control of a repeat, and no repeat: the page stopped."""

    def refused(*_):
        raise PairingRefused("no repeat", "no-column")

    row = pd.Series({"rule": "area > 1", "rule_terms": [("area", ">", 1)]}, name="G1")
    monkeypatch.setattr(_html_plan, "_group", lambda _: row)
    monkeypatch.setattr(_html_plan, "group_labels", refused)
    assert _html_plan._group_goals(None, pd.DataFrame(), pd.DataFrame(), [2]) == ([], [])


def _need(about, **given):
    row = dict.fromkeys(("limit", "fields_per_well", "fields_per_condition", "have_fields"), np.nan)
    return pd.DataFrame([{"about": about, "feature": "", "reason": "", **row, **given}])


def test_the_first_advice_stays_in_the_short_line_and_the_cut_is_said():
    advices = [rules.CHECK_REPEATS, *[rules.MORE_FIELDS] * 2, *[rules.RULED_OUT] * 2]
    rows = _rows(5, advice=advices, fields_needed=9.0)
    said = plan.lines(WORDS, rows, brief=True, most=2)
    assert said[0] == "Find out why the repeats differ: 1 feature."
    assert said[-1] == "And 1 more: see Details."


def test_a_difference_of_uncertain_size_has_the_fields_for_its_size():
    given = {"result": rules.REPRODUCIBLE, "advice": rules.NOTHING, "fields_needed": 10.0}
    rows = _rows(1, imaged=rules.SIZE_UNCERTAIN, fields_per_well=6.0, follow="", **given)
    shown = "Shown with the data you have"
    size = "For the exact size: more fields in each well for 1 feature (about 10)."
    assert plan.lines(WORDS, rows) == [f"{shown}.", size]
    size = "For its exact size: about 10 fields in each well (you have 6)"
    assert plan.add(WORDS, next(rows.itertuples())) == [shown, size]


@pytest.mark.parametrize(
    ("now", "results", "of", "said"),
    [
        (1, 1, 3, "Fields: the 4 that you have are enough for 1 of 3 results; for the other 2, "),
        (3, 3, 3, "Fields: you have enough (4 in each well). With 1 field in each well, all "),
        (1, 1598, 1598, "To trust the size of the differences that you see now, you need"),
    ],
)
def test_the_fields_of_the_next_experiment(now, results, of, said):
    counts = {"now": now, "results": results, "of": of, "fields_per_well": 1.0, "have_fields": 4.0}
    needs = _need(next_time.NOW, **counts)
    assert next_time.fields(WORDS, needs, _rows(fields_per_well=4.0)).startswith(said)


def test_the_repeats_that_the_plan_does_not_reach_are_named():
    needs = _need(REPRODUCIBLE, repeats=12.0, have_repeats=6, now=1, results=1, of=3)
    table = _rows(repeats=6, advice=rules.MORE_REPEATS, repeats_needed=[20.0, 24.0, np.nan])
    said = next_time.repeats(WORDS, needs, table)
    assert "more results reproducible; about 20 to 24 are needed for 2 results." in said
    few = _rows(repeats=[3, 2, 2], repeats_guide=["", "at least 3", "at least 3"])
    said = next_time.repeats(WORDS, needs.assign(reason="the repeats vary too much"), few)
    assert said.startswith("Repeats: at least 3 in all, each with its control. How many more is")


_DONORS = {rules.REPRODUCIBLE: "Shown to differ", rules.NOT_REPRODUCIBLE: "Not shown"}


def test_different_donors_are_never_asked_for_a_control_of_their_own():
    rows = _rows(compared=rules.DONORS, seen=0, same_way=0)
    assert next_time.general(WORDS, rows, True) == next_time.TEXT.general_donors
    assert "own control" not in next_time.TEXT.general_donors + plan.TEXT.general_donors
    assert plan.texts(rows)["assumes"] == plan.TEXT.assumes_donors and not plan.texts(_rows())
    for kind, said in _DONORS.items():
        assert plan.result(WORDS, next(rows.assign(result=kind).itertuples())) == said
    needs = _need(REPRODUCIBLE, of=2, now=0, results=0, repeats=6.0, have_repeats=np.nan)
    needs["reason"] = "different donors"
    ((goal, _, told),) = next_time.aims(WORDS, needs, rows)
    assert goal == "More differences shown" and told[0][0].endswith("has different donors")
    assert next_time.general(WORDS, _rows(), True) == ""
    assert "table" not in next_time.general(WORDS, None, False)


def test_what_to_write_in_the_settings_is_in_details():
    group = conditions.Group("drug", "drug", _rows(compared=rules.UNSHARED), False)
    assert "design =" not in short.row(WORDS, group, np.nan)[0]
    assert "design =" in short.row(WORDS, group, np.nan, full=True)[0]


def test_a_table_of_whole_wells_is_advised_in_wells_and_once():
    """ "At least 5 fields" stood beside "At least 2 wells", though one field was one well."""
    rows = _rows(advice=f"{rules.FIVE_FIELDS}; {rules.TWO_WELLS}", wells=1, follow="")
    wells = Words("well", "wells", alone=True)
    (line,) = plan.lines(wells, rows, brief=True)
    assert line == (
        f"At least 2 wells for each condition in each repeat ({rules.MIN_FIELDS} or more to see if "
        "you imaged enough)."
    )
    assert plan.add(wells, next(rows.itertuples())) == [line.removesuffix(".")]
    (alone,) = plan.lines(wells, rows.assign(advice=rules.FIVE_FIELDS), brief=True)
    assert alone.startswith(f"At least {rules.MIN_FIELDS} wells for each condition in each repeat")
    assert wells(line) == line  # said again, the number of wells is not added twice
    # Several cells in a well, or several fields, keep both.
    assert len(plan.lines(WORDS, rows, brief=True)) == 2
    assert len(plan.lines(Words(alone=True), rows, brief=True)) == 2


def test_the_advice_that_is_the_same_for_every_condition_is_said_once():
    """ "At least 2 wells" stood in each of the 62 rows of "In short"."""
    few = ["More repeats.", "At least 2 wells."]
    said = [few, few[1:], *[[f"More fields for {n} features.", few[1]] for n in range(5)]]
    every, own = plan.by_condition(said)
    assert every == "To add for every condition: At least 2 wells."
    assert own == [few[:1], [], *[[f"More fields for {n} features."] for n in range(5)]]
    # With few conditions each keeps its own, and what is not an advice is never moved.
    assert plan.by_condition(said[: conditions.FEW]) == ("", said[: conditions.FEW])
    shown = [["Shown with the data you have."]] * 9
    assert plan.by_condition(shown) == ("", shown)
    # The whole table: each condition's line still names it, and an empty one is a dash.
    names = [f"drug{i}" for i in range(conditions.FEW + 1)]
    rows = [_rows(condition=name, advice=rules.TWO_WELLS, wells=1) for name in names]
    rows[0] = rows[0].assign(advice=f"{rules.MORE_REPEATS}; {rules.TWO_WELLS}")
    held = conditions.groups(pd.concat(rows, ignore_index=True))
    page = glance_table(WORDS, held, np.nan, "ctrl")
    assert page.count("At least 2 wells") == 1 and page.count("<td>–</td>") == conditions.FEW
    add = _to_add(WORDS, None, held)
    assert add.text.endswith("can come from the well, not from the condition.")
    assert [line for _, (line,) in add.lines][1:] == ["–"] * conditions.FEW
    (_, (line,)), *_ = _to_add(WORDS, None, held[:1]).lines
    assert line.endswith("can come from the well, not from drug0.")
