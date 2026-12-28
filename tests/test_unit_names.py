"""The report in the words of a sampling unit that is not a field of view."""

import html
import re

import numpy as np
import pandas as pd
import pytest
from _helpers_guided import Script, _cells

from morphocoverage.workflows import Setup, guide, html_report, load_answers, report
from morphocoverage.workflows._unit_names import in_unit_names, markup_in_unit_names, unit_names

WELL = ("well", "wells")


def _plate(column: str = "well") -> pd.DataFrame:
    """Four repeats of four wells per condition, 12 cells each; no field recorded."""
    rng = np.random.default_rng(5)
    rows = [
        {"condition": c, "biological_repeat": f"r{r}", "repeat_group": f"r{r}"}
        | {column: f"{c[0]}{w}", "area": 5 + shift + base + noise}
        for r in range(4)
        for c, shift in (("ctrl", 0), ("drug", 0.8))
        for w in range(4)
        for base in (rng.normal(0, 0.3),)
        for noise in rng.normal(0, 1, 12)
    ]
    return pd.DataFrame(rows)


def _report(table: pd.DataFrame, column: str = "well"):
    setup = Setup(readout="area", control={"condition": "ctrl"}, fov_col=column, n_jobs=1)
    return report(table, None, setup)


def _visible(page: str) -> str:
    """The page's text without its scripts, styles and code."""
    page = re.sub(r"(?s)<(script|style|pre)\b.*?</\1>", " ", page)
    return html.unescape(re.sub(r"<[^>]+>", " ", page))


def test_the_report_and_its_page_say_well_and_never_field(tmp_path):
    table = _plate()
    found = _report(table)
    page = _visible(html_report(found, table, None, tmp_path).read_text("utf-8"))
    for text in (found.summary(), found.summary("full"), page):
        assert "Any issues with your measurements?" in text
        left = re.findall(r"[^.\n]*\bfields?\b[^.\n]*", text.replace("field of view", ""))
        assert left == []


def test_the_unit_and_the_level_above_it_are_never_one_word(tmp_path):
    """The answers call a technical repeat a well: beside a sampled well or mouse, they do not."""
    for column in ("well", "mouse"):
        table = _plate(column)
        found = _report(table, column)
        page = _visible(html_report(found, table, None, tmp_path / column).read_text("utf-8"))
        for text in (found.summary(), found.summary("full"), page):
            text = " ".join(text.split()).replace("A well, dish or coverslip", "")
            assert "technical repeat" in text and "culture, staining and imaging" not in text
            for wrong in ("wells of one well", "of every well", "well and well", "each well stops"):
                assert wrong not in text.lower()
            if column == "mouse":
                assert re.findall(r"[^.]*\bwells?\b[^.]*", text) == []
                assert "mice' " not in text


@pytest.mark.parametrize(
    ("written", "said"),
    [
        ("the fields of one well or repeat, share", "the mice of one repeat, share"),
        ("that repeat's culture, staining and\n  imaging, so", "that repeat's\n  conditions, so"),
        ("in at least 3 fields of every well", "in at least 3 mice of every technical repeat"),
        ("its repeat, well and field", "its repeat, technical repeat and mouse"),
        ("Each well stops once G1", "Each technical repeat stops once G1"),
        ("the fields' wells or dishes", "the mice's technical repeats"),
        ("as well as well 3, well within reach", "as well as well 3, well within reach"),
        (
            "To use a\n  field, a well or an animal instead",
            "To use a\n  field, a well or an animal instead",
        ),
    ],
)
def test_sentences_that_name_a_well(written, said):
    assert in_unit_names(written, ("mouse", "mice")) == said


def test_only_the_words_differ_from_a_table_with_fields():
    """The same table, its column called a position: the same report, field for well."""
    table = _plate()
    wells = _report(table).summary("full")
    fields = _report(table.rename(columns={"well": "position_id"}), None).summary("full")
    numbers = [re.findall(r"\d[\d.,]*", text) for text in (wells, fields)]
    assert numbers[0] == numbers[1]
    assert "wells" not in in_unit_names("no word of it", WELL)
    assert "fields with cells" in fields and "fields with cells" not in wells


@pytest.mark.parametrize(
    ("column", "names"),
    [
        ("well", WELL),
        ("Mouse_ID", ("mouse", "mice")),
        ("lane number", ("lane", "lanes")),
        ("fov_nr", None),
        ("image", None),
        ("w1", None),
    ],
)
def test_the_word_comes_from_the_column(column, names):
    assert unit_names(column, _plate(column)) == names


def test_a_label_of_the_table_is_never_reworded():
    """A condition called "bright field" keeps its name, so the report keeps its words."""
    table = _plate().replace({"condition": {"drug": "bright field"}})
    found = _report(table)
    said = found.summary()
    assert "bright field" in said and "Any issues with your measurements?" in said
    assert "Where this report says field, read well." in said


def test_two_levels_named_together_stay_two_levels():
    """It read "not technical or repeats"."""
    said = in_unit_names("these fields and cells, not wells or repeats: a share", WELL)
    assert said == "these wells and cells, not technical or biological repeats: a share"


@pytest.mark.parametrize(
    ("was", "now"),
    [
        ("the repeats that imaged both conditions", "the repeats that hold both conditions"),
        ("in every repeat imaged both", "in every repeat that holds both"),
        ("fewer than 3 repeats imaged both", "fewer than 3 repeats hold both"),
        ("conditions imaged in different repeats", "conditions measured in different repeats"),
    ],
)
def test_a_repeat_holds_and_an_observation_is_measured(was, now):
    assert in_unit_names(was, WELL) == now


def test_kept_phrases_columns_and_code():
    text = (
        "Fields: 3 fields imaged, no\n  field recorded, a field of view, 'field'.\n"
        "  group   fields  cells\n  ctrl         4    120"
    )
    assert in_unit_names(text, WELL) == (
        "Wells: 3 wells measured, no\n  field recorded, a field of view, 'field'.\n"
        "  group   wells   cells\n  ctrl         4    120"
    )
    assert in_unit_names(text, None) == text
    markup = '<p class="field">A field</p><pre>field = 1</pre><script>var field;</script>'
    assert markup_in_unit_names(markup, WELL) == markup.replace("A field", "A well")


def _guided(tmp_path, table, answers):
    script = Script(answers)
    done = guide(table, folder=tmp_path, ask=script.ask, say=script.say, run_report=False)
    return done, script


def test_the_guided_session_asks_what_was_sampled(tmp_path):
    table = _plate()
    # loaded?, one row, sampled, one control?, control, positive control, aim, features
    done, script = _guided(tmp_path, table, ["y", "", "well", "", "", "", "", "area"])
    assert "What was sampled" in script.text and done.setup.fov_col == "well"
    assert load_answers(tmp_path).sampling_unit == "well"
    assert done.scan.design["fields"] == 32
    said = report(done.scan.objects, done.scan.fovs, done.setup, fovs_from_observations=True)
    assert "Any issues with your measurements?" in said.summary()
    # Continued: the saved choice is used, and not asked again.
    again, script = _guided(tmp_path, table, [""])
    assert again.setup.fov_col == "well" and "What was sampled" not in script.text


def test_the_guided_session_asks_only_without_a_field(tmp_path):
    _, script = _guided(tmp_path, _cells(), ["y", "", "", "", "", "", "all", ""])
    assert "What was sampled" not in script.text
