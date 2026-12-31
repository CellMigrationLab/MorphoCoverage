"""The sentences of the page: each is in the module of its section, none names an observation."""

from __future__ import annotations

import re
from math import nan

import pandas as pd
import pytest
from _helpers_answers import MODULES, answers_of, templates, unwritten

from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.workflows.answers import conditions, overall, plan, short
from morphocoverage.workflows.answers.sections import SECTIONS
from morphocoverage.workflows.answers.words import Words, of

LANES = Words("lane", "lanes", fields=False, wells=False)


def _name(module) -> str:
    return module.__name__.rsplit(".", 1)[-1]


@pytest.mark.parametrize("module", MODULES, ids=_name)
def test_no_sentence_names_an_observation(module) -> None:
    """What was measured is a cell, a nucleus, a track or a lane: a place, never a word."""
    texts = [re.sub(r"\{\w+\}", "", text) for text in templates(module)]
    named = [text for text in texts if re.search(r"\b(cells?|nucle\w+)\b", text, re.IGNORECASE)]
    # "rare cells" joins the rows of the plan and is not shown; a speck is a cell without nucleus;
    # the rules of the literature count cells; a compartment is measured with its nucleus.
    known = ("rare cells", "have no nucleus", "objects such as cells", "overlap", "whose nucleus")
    assert [text for text in named if not any(word in text for word in known)] == []


def test_the_rules_words_name_no_observation() -> None:
    assert not [text for text in (*rules.ADVICE, *rules.RESULTS) if "cell" in text]


@pytest.mark.parametrize("key", SECTIONS)
def test_every_section_speaks_of_what_was_registered(key: str) -> None:
    section = SECTIONS[key]
    for text in (section.title, section.general, section.assumes):
        said = LANES(text)
        assert "{" not in said and not re.search(r"\bcells?\b", said)
    assert section.title.endswith("?") or key in ("glance", "input-notes", "dataset")


@pytest.mark.parametrize(
    ("words", "said"),
    [
        (Words(), "Did I image enough? a cell, cells in each well"),
        (Words("nucleus", "nuclei"), "Did I image enough? a nucleus, nuclei in each well"),
        (LANES, "Did I measure enough? a lane, lanes for each condition in each repeat"),
        (Words("axon", "axons"), "Did I image enough? an axon, axons in each well"),
    ],
)
def test_words_change_with_what_was_measured(words: Words, said: str) -> None:
    assert words("Did I {image} enough? {a} {one}, {many} {place}") == said


def test_an_answer_that_no_table_holds_is_found() -> None:
    card = '<section class="card" id="dataset"><p class="answer">{}</p></section>'
    good, bad = card.format("2 groups (exploratory)."), card.format("The largest group is G1.")
    assert list(answers_of(good)) == [("dataset", "2 groups (exploratory).")]
    assert unwritten(good) == []
    assert unwritten(bad) == [("dataset", "The largest group is G1.")]


def test_the_features_and_the_embedding_of_a_condition_have_their_own_names() -> None:
    """Both rows of "In short" had the same name."""
    rows = [
        ("area", "feature", "drug vs DMSO", "DMSO"),
        ("area", "feature", "si vs siC", "siC"),
        ("dino", "image embedding", "drug vs DMSO", "DMSO"),
    ]
    table = pd.DataFrame(rows, columns=["feature", "kind", "condition", "control"])
    table["result"], table["difference"] = rules.NOT_REPRODUCIBLE, 0.1
    table["d"], table["change"] = 0.1, ""
    named = sorted(group.name for group in conditions.groups(table))
    assert named == ["drug vs DMSO", "drug vs DMSO, dino", "si vs siC"]


def test_the_embeddings_come_after_the_features_in_one_order_of_the_conditions() -> None:
    rows = [
        (feature, kind, condition, size)
        for feature, kind, sizes in (
            ("area", "feature", (0.1, 0.9)),
            ("dino2", "image embedding", (0.2, 0.3)),
            ("dino1", "image embedding", (0.8, 0.1)),
        )
        for condition, size in zip(("a", "b"), sizes, strict=True)
    ]
    table = pd.DataFrame(rows, columns=["feature", "kind", "condition", "d"])
    table["result"], table["difference"] = rules.NOT_REPRODUCIBLE, table["d"]
    table["change"] = ""
    named = [group.name for group in conditions.groups(table)]
    assert named == ["b", "a", "b, dino2", "b, dino1", "a, dino2", "a, dino1"]


def test_without_a_d_the_conditions_go_by_their_fold_change() -> None:
    """One well per condition and repeat gives no d: they were in the order of the alphabet."""
    changes = {"a": "×1.10", "b": "×0.20", "c": "×3.00", "d": "+9.0", "e": "×9.00"}
    table = pd.DataFrame({"condition": list(changes), "change": list(changes.values())})
    table["feature"], table["kind"], table["d"], table["difference"] = "x", "feature", nan, nan
    table["result"] = rules.REPRODUCIBLE
    table.loc[4, "result"] = rules.NOT_REPRODUCIBLE
    assert [group.name for group in conditions.groups(table)] == ["b", "c", "a", "d", "e"]
    # A d comes first where there is one.
    sized = conditions.groups(table.assign(d=[0.1, 0.2, 0.3, 0.4, 0.5]))
    assert [group.name for group in sized] == ["d", "c", "b", "a", "e"]


def test_the_number_of_features_stands_with_the_advice() -> None:
    small = next(advice for advice in rules.ADVICE if ". " in advice)
    rows = pd.DataFrame({"advice": [small, small, rules.MORE_WELLS], "condition": "drug"})
    rows["same_direction"] = True
    said = " ".join(plan.lines(Words(), rows.assign(follow_first=False)))
    first, rest = small.split(". ")
    assert f"{first[:1].upper()}{first[1:]} for 2 features. {rest}." in said


def test_one_is_singular() -> None:
    assert of(0, 1, "feature")["are"] == of(1, 2, "feature")["are"] == "is"
    assert of(0, 2, "feature")["are"] == "are"
    assert overall.left_out(LANES, 1).startswith("1 lane is not on the map")
    assert overall.left_out(LANES, 2).startswith("2 lanes are not on the map")


def test_a_repeat_in_the_other_direction_is_counted_beside_reproducible() -> None:
    """The test decides (owner, 29 December 2026); the page says in how many repeats."""
    row = pd.Series(
        {"compared": rules.COMPARED, "advice": rules.NOTHING, "result": rules.REPRODUCIBLE}
        | {"repeats": 7, "repeats_judged": 7, "seen": 4, "same_direction": False, "same_way": 6}
    )
    assert plan.result(Words(), row) == "Reproducible, in 6 of 7 repeats"
    every = pd.Series(row.to_dict() | {"same_direction": True, "same_way": 7})
    assert plan.result(Words(), every) == "Reproducible"


R, NO = rules.REPRODUCIBLE, rules.NOT_REPRODUCIBLE


def _results(n: int, **given) -> pd.DataFrame:
    """``n`` results of one condition, with the columns that the sentence on chance reads."""
    row = {"kind": "feature", "compared": rules.COMPARED, "p": 0.5, "result": NO}
    return pd.DataFrame(row | given, index=range(n))


@pytest.mark.parametrize(
    "n, given, said",
    [
        (
            2232,
            {"result": [R] * 710 + [NO] * 1522},
            (
                "710 of 2,232 tested comparisons are reproducible. If nothing differed, "
                "up to about 112 would be on average, by chance."
            ),
        ),
        (
            3,
            {"result": [R, NO, NO]},
            (
                "1 of 3 tested comparisons is reproducible. If nothing differed, "
                "fewer than 1 would be on average, by chance."
            ),
        ),
        (
            20,
            {"result": NO},
            (
                "0 of 20 tested comparisons are reproducible. If nothing differed, up to about 1 "
                "would be on average, by chance."
            ),
        ),
        # Half up: 2.5 is 3.
        (
            50,
            {"result": NO, "kind": ["feature"] * 49 + ["image embedding"]},
            (
                "0 of 50 tested comparisons are reproducible. If nothing differed, up to about 3 "
                "would be on average, by chance."
            ),
        ),
        # Never called reproducible under a design declared unpaired.
        (
            40,
            {"result": [R] * 4 + [NO] * 36, "compared": rules.DONORS},
            (
                "4 of 40 tested comparisons are shown to differ. If nothing differed, "
                "up to about 2 would be on average, by chance."
            ),
        ),
        (1, {"result": R}, ""),  # one comparison: its own p says it
        (40, {"p": nan}, ""),  # nothing was tested
        (40, {"compared": rules.FEW_REPEATS}, ""),
        (40, {"compared": rules.NO_GEL}, ""),  # has a p, and is never reproducible
    ],
)
def test_in_short_says_how_many_reproducible_results_chance_gives(n, given, said):
    """Owner, 31 December 2026: it informs and corrects nothing."""
    assert short.by_chance(Words(), _results(n, **given)) == said


def test_only_the_tested_comparisons_are_counted_for_chance():
    rows = _results(60, p=[0.01] * 40 + [nan] * 20, result=[R] * 40 + [NO] * 20)
    assert short.by_chance(Words(), rows).startswith("40 of 40 tested comparisons are")
    assert "up to about 2 " in short.by_chance(Words(), rows)
    assert short.by_chance(Words(), None) == ""
