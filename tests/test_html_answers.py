"""The page's cards that read ``report.results["answers"]``: imaged enough, what to add, the next
experiment; the same words in the text report; and the code to open a report's data."""

from __future__ import annotations

import html
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.workflows import Setup, html_report, report
from morphocoverage.workflows._html_answers import _matrix, next_table, plan_view
from morphocoverage.workflows._html_heatmap import heatmap
from morphocoverage.workflows._html_map_text import NO_NEIGHBOURS, neighbours_part, separation_table
from morphocoverage.workflows._html_plotly import one_column
from morphocoverage.workflows._html_plotly_script import PLOTLY_SCRIPT
from morphocoverage.workflows._result_answers import as_saved
from morphocoverage.workflows.answers import enough
from morphocoverage.workflows.answers.next_time import NOW, RARE, REPRODUCIBLE
from morphocoverage.workflows.answers.words import Words
from morphocoverage.workflows.open_entry import open_folder

SETUP = Setup(
    readout="area",
    features=("area", "speed", "aspect"),
    control={"condition": "ctrl"},
    observation_unit="cell",
)


def _tables(repeats=3):
    """Two conditions, 6 fields of 8 cells in each repeat; area differs by 2 SD."""
    rng, rows = np.random.default_rng(0), []
    for r in range(repeats):
        for condition, shift in (("ctrl", 0.0), ("drug", 2.0)):
            for f in range(6):
                field = f"r{r}_{condition}_{f}"
                for _ in range(8):
                    area, speed, aspect = rng.normal(10, 1, 3)
                    rows.append((condition, f"r{r}", field, area + shift, speed, aspect))
    names = ["condition", "biological_repeat", "image_file", "area", "speed", "aspect"]
    objects = pd.DataFrame(rows, columns=names)
    objects["repeat_group"] = objects["biological_repeat"]
    names.insert(0, "repeat_group")
    return objects, objects[names[:4]].drop_duplicates().reset_index(drop=True)


def _made(tmp_path, setup=SETUP, repeats=3):
    objects, fovs = _tables(repeats)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup)
        page = html_report(result, objects, fovs, tmp_path).read_text()
    return result, page


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    return _made(tmp_path_factory.mktemp("three"))


@pytest.fixture(scope="module")
def one(tmp_path_factory):
    return _made(tmp_path_factory.mktemp("one"), repeats=1)


def _words(page, key):
    """The text of one card, without the glossary's tooltips."""
    start = page.index(f'id="{key}"')
    markup = page[start : page.index("</section>", start)]
    text = re.sub(r'<span class="tip".*?</span>|<[^>]+>', " ", markup, flags=re.DOTALL)
    return " ".join(html.unescape(text).split())


def test_each_feature_has_its_answer_and_what_to_add(three):
    _, page = three
    enough, plan = _words(page, "enough"), _words(page, "plan")
    assert "Did I image enough?" in enough and "This assumes:" in enough
    assert "drug Yes, for 1 of 3 features." in enough and "drug area Yes." in enough
    assert "for each condition in each repeat for 2 features (about 9)." in plan
    assert "Reproducible" in plan and "Each repeat alone" in plan


def test_a_table_whose_cells_all_agree_is_one_line():
    rows = pd.DataFrame({"feature": ["x", "y"], "condition": "drug", "kind": "feature"})
    assert _matrix(rows, lambda _: ("Not known", "")) == (
        "<p>For every feature and condition: Not known</p>"
    )
    assert "<td" in _matrix(rows, lambda row: (row._f, ""))


def test_one_repeat_is_never_called_reproducible_and_says_what_to_add(one):
    result, page = one
    assert "Not known: 1 repeat holds both drug and its control" in _words(page, "glance")
    assert "at least 3 in all" in _words(page, "glance")
    assert "Repeats: at least 3 in all, each with its control." in _words(page, "next")
    assert "✓" not in heatmap(result.discovery, ["drug"])


def test_the_text_report_says_the_same_and_the_numbers_are_a_file(three):
    result, page = three
    imaged = result.results["answers"].table["imaged"]
    said = f"Yes, for {int(imaged.isin(enough.YES).sum())} of 3 results"
    assert result.document.headlines["enough"] == said
    assert f"{said}. To add: drug: " in " ".join(result.summary().split())
    assert "results_and_advice.csv" in page


def test_what_chance_gives_is_said_once_on_the_page_and_in_the_text_report(three, one):
    result, page = three
    table = result.results["answers"].table
    yes = int(table["result"].eq(rules.REPRODUCIBLE).sum())
    said = f"{yes} of 3 tested comparisons {'is' if yes == 1 else 'are'} reproducible. "
    said += "If nothing differed, fewer than 1 would be on average, by chance."
    assert said in _words(page, "glance") and page.count("If nothing differed") == 1
    for detail in ("short", "full"):
        assert " ".join(result.summary(detail=detail).split()).count(said) == 1
    assert "If nothing differed" not in one[1] + one[0].summary()


def test_the_file_never_calls_a_result_of_different_donors_reproducible():
    compared = [rules.COMPARED, rules.DONORS, rules.DONORS]
    result = [rules.REPRODUCIBLE, rules.REPRODUCIBLE, rules.NOT_REPRODUCIBLE]
    saved = as_saved(pd.DataFrame({"compared": compared, "result": result, "difference": 1.0}))
    apart = ["differs between these biological repeats", "not shown to differ"]
    assert saved["result"].tolist() == ["reproducible", *apart]
    assert "mean_of_the_d_of_each_repeat" in saved


def test_without_a_control_the_card_gives_the_precise_means(tmp_path):
    result, page = _made(tmp_path, Setup(readout="area", observation_unit="cell"))
    assert not len(result.results["answers"].table)
    assert "precise mean" in _words(page, "enough")
    assert "More reproducible differences" not in _words(page, "next")


def test_the_selection_table_is_beside_the_map_and_computes_no_effect_size():
    # Every d of the report is statistics.cohen_d's, in Python (owner, 2026-11-30).
    assert "/ sd" not in PLOTLY_SCRIPT and "Cohen" not in PLOTLY_SCRIPT
    assert "plotly_selected" in PLOTLY_SCRIPT
    # An empty text loses its place for good: the heatmap lost marks when its order changed.
    assert "if (!mark) return;" in PLOTLY_SCRIPT


def test_open_folder_gives_the_tables_and_the_setup_of_the_report(tmp_path):
    objects, _ = _tables()
    path = tmp_path / "features.csv"
    objects.to_csv(path, index=False)
    columns = {"condition": "condition", "biological_repeat": "biological_repeat"}
    columns |= {"position_id": "image_file", "repeat_group": "repeat_group"}
    names = ["area", "speed", "aspect"]
    said = {"aim": "population", "features": names, "readout": "area", "observation_unit": "cell"}
    opened = open_folder(
        path, settings={"entry": {**said, "control": {"condition": "ctrl"}, "columns": columns}}
    )
    assert opened.setup.readout == "area" and len(opened.objects) == len(objects)
    assert len(opened.fovs) == 36


def test_the_menu_has_the_sign_of_each_card(three):
    _, page = three
    menu = page[page.index('<nav class="toc"') : page.index("</nav>")]
    signs = dict(re.findall(r'href="#([\w-]+)"><span class="icon"[^>]*>([^<]*)<', menu))
    for key, sign in signs.items():
        start = page.index(f'id="{key}"')
        chip = re.search(r'<span class="chip[^>]*><span aria-hidden="true">([^<]*)<', page[start:])
        inside = chip and chip.start() < page[start:].index("</h2>")
        assert sign.strip() == (chip.group(1) if inside else ""), key


def test_a_next_experiment_without_any_number_says_why():
    nan = float("nan")
    needs = {"about": REPRODUCIBLE, "feature": "", "of": 2, "now": 1, "have_repeats": 5}
    needs |= {"reason": "the repeats vary too much", "repeats": nan, "fields_per_well": nan}
    needs |= {"limit": nan, "fields_per_condition": nan, "have_fields": nan, "results": 0}
    said = next_table(Words(fields=False), pd.DataFrame([needs]))
    assert "Not known: the repeats vary too much" in said


def test_a_view_whose_neighbours_were_not_counted_leaves_the_page_without_them(tmp_path):
    """Tables with missing values, or without a condition, hold ``None`` for a view."""
    assert separation_table({"raw": None}) == ""
    assert neighbours_part({"raw": None}, "raw", ["all"], (Words(), {}), tmp_path) == NO_NEIGHBOURS


def test_a_plan_with_nothing_but_rare_cells_says_what_to_image():
    nan = float("nan")
    row = {"feature": "", "of": 0, "now": 0, "have_repeats": 3, "repeats": nan, "results": 0}
    row |= {"limit": nan}
    row |= {"fields_per_well": nan, "fields_per_condition": nan, "have_fields": 3.0}
    needs = pd.DataFrame(
        [
            row | {"about": NOW, "of": 4, "reason": rules.FEW_FIELDS},
            row | {"about": RARE, "fields_per_condition": 46.0, "reason": ""},
        ]
    )
    said = next_table(Words(), needs)
    assert "46 fields for each condition" in said
    assert "at least 5 fields for each condition in each repeat" in said


def test_few_values_in_each_repeat_share_one_column():
    summaries = pd.DataFrame(
        {"condition": ["a", "a", "b", "b"], "biological_repeat": ["1", "2"] * 2, "n": [1] * 4}
    )
    figure = SimpleNamespace(cluster_summaries=summaries)
    assert one_column(figure)
    figure.cluster_summaries = summaries.assign(n=30)
    assert not one_column(figure)
    figure.cluster_summaries = summaries.assign(biological_repeat="1")
    assert not one_column(figure)


def test_what_every_result_needs_is_said_once_above_the_table():
    rows = {"feature": ["x", "y"], "condition": ["a", "b"], "kind": "feature", "control": "ctrl"}
    rows |= {"result": [rules.SEEN, rules.NOT_SEEN], "compared": rules.COMPARED, "change": ""}
    rows |= {"d": 1.0, "difference": 1.0, "repeats": 3, "repeats_judged": 3, "same_way": 3}
    rows |= {"same_direction": True, "seen": [1, 0], "imaged": rules.ENOUGH, "follow": ""}
    rows |= {"advice": [f"{rules.RULED_OUT}; {rules.TWO_WELLS}", rules.TWO_WELLS]}
    drawn = pd.DataFrame(columns=["feature", "condition", "repeat", "shows", "kind"])
    page = plan_view(Words(), SimpleNamespace(table=pd.DataFrame(rows), repeats=drawn))[0]
    above, table = page.split("<table", 1)
    assert above.count("To add for every result: At least 2 ") == 1 and "At least 2 " not in table
