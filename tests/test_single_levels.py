"""A table without a condition or biological-repeat column (owner decision 82; issue #481).

The missing level is read as morphobricks-preprocessing reads a missing folder level: one
member, ``single``. The data check asks first (name the column with ``[entry.columns]``, or
accept one level), as a warning; the report then reads the level as ``single`` and says so in
its settings and on the page; one condition leaves nothing to compare, one repeat no t test.
The same rule on every route: ``check_tables``, ``check_table`` and the entry's ``check``, the
library ``report`` and ``html_report``, the entry's ``run`` and the guided session.
"""

from __future__ import annotations

import html
import json
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from _helpers_entry import certain_identity
from _helpers_guided import Script

from morphocoverage import _brick_settings as brick
from morphocoverage import check_tables
from morphocoverage._single_levels import missing_levels, with_single_levels
from morphocoverage.workflows import entry, guide
from morphocoverage.workflows._setup_parts import PositiveControl, default_novelty
from morphocoverage.workflows.cli import main
from morphocoverage.workflows.html_report import html_report
from morphocoverage.workflows.retrospective import report
from morphocoverage.workflows.setup import Setup
from morphocoverage.workflows.table_input import check_table, load_table

FEATURES = ["area", "eccentricity", "intensity"]
CONDITION_ASKED = "No condition column was found."
REPEAT_ASKED = "No biological repeat column was found."
NO_CONDITION = "No condition column: all rows are read as one condition, named 'single'."
NO_REPEAT = (
    "No biological repeat column: all rows are read as one biological repeat, named 'single'; "
    "reproducibility across biological repeats cannot be assessed."
)


def _tables(
    conditions=("ctrl",), repeats=("rep1", "rep2", "rep3"), fields=6, cells=12, seed=503
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells and their FOV table: each condition in each repeat, ``fields`` fields each."""
    # A seed outside _generator_match.SEEDS, which the data check would rightly report.
    rng = np.random.default_rng(seed)
    cell_rows, field_rows = [], []
    for c, condition in enumerate(conditions):
        for r, repeat in enumerate(repeats):
            for f in range(fields):
                field = {
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                    "image_file": f"{condition}_{repeat}_{f:02d}.tif",
                }
                field_rows.append(field)
                for label in range(1, cells + 1):
                    cell_rows.append(
                        {
                            **field,
                            "label_id": label,
                            "area": rng.normal(100 + 12 * c + 2 * r, 10),
                            "eccentricity": rng.normal(0.6, 0.05),
                            "intensity": rng.normal(5 + 0.3 * c, 1),
                        }
                    )
    return pd.DataFrame(cell_rows), pd.DataFrame(field_rows)


def _without(tables, *columns):
    """The tables without ``columns`` (and ``repeat_group`` with the repeat)."""
    if "biological_repeat" in columns:
        columns = (*columns, "repeat_group")
    return tuple(t.drop(columns=list(columns)) for t in tables)


LEAN = {
    "no condition": ("condition",),
    "no repeat": ("biological_repeat",),
    "neither": ("condition", "biological_repeat"),
}
SAID = {
    "no condition": ([CONDITION_ASKED], [NO_CONDITION]),
    "no repeat": ([REPEAT_ASKED], [NO_REPEAT]),
    "neither": ([CONDITION_ASKED, REPEAT_ASKED], [NO_CONDITION, NO_REPEAT]),
}


def _flat(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    """The installed code's identity, certain (the suite runs from the source tree)."""
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


@pytest.fixture(scope="module")
def reported(tmp_path_factory):
    """``report`` and ``html_report`` on each lean table, computed once per case."""
    done = {}
    for case, columns in LEAN.items():
        objects, fovs = _without(_tables(), *columns)
        setup = Setup(readout="area", features=tuple(FEATURES), observation_unit="cell")
        result = report(objects, fovs, setup)
        folder = tmp_path_factory.mktemp(case.replace(" ", "_"))
        page = html_report(result, objects, fovs, folder)
        done[case] = (result, page.read_text(encoding="utf-8"))
    return done


# --- 1. Ask first: the data check names both answers, as a warning ---------------------------


@pytest.mark.parametrize("case", list(LEAN))
def test_the_check_asks_for_the_column_or_one_level(case) -> None:
    objects, fovs = _without(_tables(), *LEAN[case])
    found = check_tables(objects, fovs, feature_cols=FEATURES, observation_unit="cell")
    asked, assumed = SAID[case]
    assert found.ok  # a warning, never a refusal
    assert [p.title for p in found.warnings] == asked
    for problem in found.warnings:
        level = "condition" if problem.title == CONDITION_ASKED else "biological_repeat"
        assert f'[entry.columns] {level} = "<column>"' in problem.fix
        assert "Or accept one" in problem.fix and "'single'" in problem.fix
    assert [line for line in found.understood if line in assumed] == assumed


def test_a_table_with_both_columns_is_not_asked() -> None:
    found = check_tables(*_tables(), feature_cols=FEATURES, observation_unit="cell")
    assert not found.warnings
    assert not [line for line in found.understood if "all rows are read as one" in line]


def test_the_column_named_in_the_settings_is_not_asked(tmp_path) -> None:
    """``[entry.columns] condition = "Treatment"``: the column is the conditions, nothing is
    asked; without the line the same table is asked about."""
    objects, fovs = (t.drop(columns="repeat_group") for t in _tables(conditions=("ctrl", "drug")))
    renamed = {"condition": "Treatment", "biological_repeat": "Day"}
    objects.rename(columns=renamed).to_csv(tmp_path / "cells.csv", index=False)
    fovs.rename(columns=renamed).to_csv(tmp_path / "fovs.csv", index=False)
    common = {"features": FEATURES, "readout": "area", "observation_unit": "cell"}
    plain = {"entry": {**common, "fovs": "fovs.csv"}}
    asked = check_table(tmp_path / "cells.csv", plain)
    titles = [p.title for p in asked.warnings]
    assert [t for t in titles if t in (CONDITION_ASKED, REPEAT_ASKED)] == [
        CONDITION_ASKED,
        REPEAT_ASKED,
    ]
    mapped = {"entry": {**plain["entry"], "columns": renamed}}
    named = check_table(tmp_path / "cells.csv", mapped)
    assert not [p for p in named.warnings if p.title in (CONDITION_ASKED, REPEAT_ASKED)]
    loaded = load_table(tmp_path / "cells.csv", mapped)
    assert sorted(loaded.fovs["condition"].unique()) == ["ctrl", "drug"]


# --- 2. Otherwise one level, single: said in the report's settings and on the page ------------


@pytest.mark.parametrize("case", list(LEAN))
def test_the_report_reads_the_level_as_single_and_says_so(reported, case) -> None:
    result, page = reported[case]
    said = SAID[case][1]
    assert result.settings["single_levels"] == " ".join(said)
    settings = _flat(result.summary()).rsplit("Settings:", 1)[1]
    for line in said:
        assert line in settings
        assert line.replace("'", "&#x27;") in page  # the data card's note
    overview = _flat(result.summary())
    if "condition" in LEAN[case]:
        assert "1 condition (single)" in overview
    if "biological_repeat" in LEAN[case]:
        assert "1 biological repeat (single)" in overview


def test_one_condition_compares_nothing_and_the_rest_runs(reported) -> None:
    """Decision 81: populations, sufficiency, the Foundation and the maps run; nothing is
    compared, and the separation says why."""
    result, page = reported["no condition"]
    assert {"populations", "sufficiency", "variability", "overview"} <= set(result.results)
    assert "contrast" not in result.results
    assert "➖ Do the features differ between conditions?" in result.summary()
    assert "Do the conditions look different overall?" in page


def test_the_page_draws_a_table_without_a_condition_column(reported) -> None:
    """#481: the page's interactive figures of a table without a condition column (before,
    ``KeyError: None``), every observation in them."""
    for case in ("no condition", "neither"):
        page = reported[case][1]
        assert '"name": "all fields"' in page or '"name":"all fields"' in page


def test_one_repeat_skips_the_t_test_with_its_reason(tmp_path) -> None:
    """Two conditions and no repeat column: one repeat, single; the conditions are compared on
    the cells, the paired t test across repeats is skipped (n = 1), and nothing pairs on the
    value beyond that one repeat."""
    objects, fovs = _without(_tables(conditions=("ctrl", "drug")), "biological_repeat")
    setup = Setup(
        readout="area",
        features=tuple(FEATURES),
        observation_unit="cell",
        control={"condition": "ctrl"},
    )
    result = report(objects, fovs, setup)
    assert result.settings["single_levels"] == NO_REPEAT
    assert "contrast" in result.results
    short = _flat(result.summary())
    assert "1 biological repeat (single)" in short
    assert "Not known: 1 repeat holds both drug and its control, at least 3 are needed" in short
    html_report(result, objects, fovs, tmp_path)


def test_a_real_single_label_is_a_label_and_reads_as_the_missing_level(reported) -> None:
    """A condition column that holds ``single`` is a label like any other: nothing asked, no
    note; the report reads it exactly as a table without the column."""
    objects, fovs = _tables()
    real = (objects.assign(condition="single"), fovs.assign(condition="single"))
    found = check_tables(*real, feature_cols=FEATURES, observation_unit="cell")
    assert not found.warnings
    setup = Setup(readout="area", features=tuple(FEATURES), observation_unit="cell")
    labelled = report(*real, setup)
    assert "single_levels" not in labelled.settings
    lean = reported["no condition"][0]

    def read(result):  # the overview as the report says it, its data check aside
        lines = result.results["overview"].summary().splitlines()
        return [line for line in lines if "Data checks" not in line]

    assert read(labelled) == read(lean)
    assert labelled.results["variability"].summary() == lean.results["variability"].summary()


# --- The entry's check and run, and the guided session ----------------------------------------


def _embedding_only(objects, fovs, folder):
    """``report`` and ``html_report`` of an embedding-only Setup (no readout): the features
    given as another feature table, as a DINO embedding is."""
    identity = [c for c in objects.columns if c not in FEATURES]
    table = objects[[c for c in identity if c != "repeat_group"] + FEATURES]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(
            objects[identity], fovs, Setup(observation_unit="cell"), feature_tables={"DINO": table}
        )
        page = html_report(result, objects[identity], fovs, folder, feature_tables={"DINO": table})
    return result, page.read_text(encoding="utf-8")


@pytest.mark.parametrize("case", list(LEAN))
def test_an_embedding_only_report_says_the_level_it_read_as_single(tmp_path, case) -> None:
    """Review ci, F1: the embedding-only report read the missing level as ``single`` and
    dropped what it assumed; it records it as the report with features does, in its settings
    and on its page. A table that holds both levels records nothing."""
    tables = _tables(conditions=("ctrl", "drug"))
    result, page = _embedding_only(*_without(tables, *LEAN[case]), tmp_path / "lean")
    said = " ".join(SAID[case][1])
    assert result.settings["single_levels"] == said
    assert html.escape(said) in page
    labelled = _embedding_only(*tables, tmp_path / "labelled")[0]
    assert "single_levels" not in labelled.settings


@pytest.mark.parametrize("case", list(LEAN))
def test_the_entry_checks_and_runs_a_lean_table(tmp_path, capsys, case) -> None:
    objects, fovs = _without(_tables(), *LEAN[case])
    objects.to_csv(tmp_path / "cells.csv", index=False)
    fovs.to_csv(tmp_path / "fovs.csv", index=False)
    common = {"aim": "population", "features": FEATURES, "readout": "area"}
    settings = {"entry": {**common, "observation_unit": "cell", "fovs": "fovs.csv"}}
    path = brick.save_settings(settings, tmp_path / "settings.toml")
    assert main(["check", str(tmp_path / "cells.csv"), "--settings", str(path)]) == 0
    checked = json.loads(capsys.readouterr().out)["check"]
    assert checked["ok"] is True
    titles = [p["title"] for p in checked["problems"]]
    assert [t for t in titles if t in (CONDITION_ASKED, REPEAT_ASKED)] == SAID[case][0]
    assert main(["run", str(tmp_path / "cells.csv"), "--settings", str(path)]) == 0
    output = tmp_path / "cells__morphocoverage"
    short = _flat((output / "report_short.txt").read_text(encoding="utf-8"))
    for line in SAID[case][1]:
        assert line in short
    assert (output / "report.html").exists()


def test_the_guided_session_asks_then_reports_one_condition(tmp_path) -> None:
    objects, fovs = _without(_tables(), "condition")
    script = Script(["y", "", "population", "1,2,3", "area", ""])
    result = guide(objects, fovs, folder=tmp_path, ask=script.ask, say=script.say)
    assert CONDITION_ASKED in script.text
    assert NO_CONDITION in _flat(result.report.summary())
    assert (tmp_path / "report.html").exists()


# --- What is not a missing level (review of #695) ---------------------------------------------


@pytest.mark.parametrize("named", ["single", "ctrl"])
def test_a_control_naming_a_missing_column_is_refused_as_before(named) -> None:
    """A control (or positive control) whose column the tables lack is refused with the words
    it had before, never matched against the ``single`` written for the missing level."""
    objects, fovs = _without(_tables(conditions=("ctrl", "drug")), "condition", "biological_repeat")
    setup = Setup(
        readout="area",
        features=tuple(FEATURES),
        observation_unit="cell",
        control={"condition": named},
    )
    with pytest.raises(ValueError, match=r"control names columns absent from the FOV table"):
        report(objects, fovs, setup)


def test_a_control_naming_the_missing_repeat_group_is_refused() -> None:
    """A control naming ``repeat_group``, which the tables lack with their repeat, is refused
    as one naming the repeat (review ci, B1): the ``single`` written is never matched."""
    objects, fovs = _without(_tables(conditions=("ctrl", "drug")), "biological_repeat")
    setup = Setup(
        readout="area",
        features=tuple(FEATURES),
        observation_unit="cell",
        control={"condition": "ctrl", "repeat_group": "single"},
    )
    with pytest.raises(ValueError, match=r"control names columns absent from the FOV table"):
        report(objects, fovs, setup)


# The words main (d2d40be) gives a declaration naming a column the tables lack.
REFUSED = {
    "positive selector": (
        ("biological_repeat",),
        {"positive": {"condition": "drug", "biological_repeat": "single"}},
        "control column 'biological_repeat' is not in the FOV table",
    ),
    "positive pair_cols": (
        ("biological_repeat",),
        {"positive": {"condition": "drug"}, "pair_cols": ("biological_repeat",)},
        "pair_cols missing from the FOV table: ['biological_repeat']",
    ),
    "group_cols": (
        ("condition", "biological_repeat"),
        {"group_cols": ("condition", "biological_repeat")},
        "objects is missing required columns: ['condition', 'biological_repeat']",
    ),
    # The repeat's group is written with the missing repeat: a declaration naming it is refused
    # as one naming the repeat (review ci, B1), never matched against the ``single`` written.
    "positive selector, repeat group": (
        ("biological_repeat",),
        {"positive": {"condition": "drug", "repeat_group": "single"}},
        "control column 'repeat_group' is not in the FOV table",
    ),
    "positive pair_cols, repeat group": (
        ("biological_repeat",),
        {"positive": {"condition": "drug"}, "pair_cols": ("repeat_group",)},
        "pair_cols missing from the FOV table: ['repeat_group']",
    ),
    "group_cols, repeat group": (
        ("biological_repeat",),
        {"group_cols": ("condition", "repeat_group")},
        "objects is missing required columns: ['repeat_group']",
    ),
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_a_declaration_naming_a_missing_level_is_refused_as_on_main(case) -> None:
    """A positive control (its selector or ``pair_cols``) or ``group_cols`` naming a missing
    level is refused with main's words, never matched against the ``single`` written."""
    columns, declared, words = REFUSED[case]
    objects, fovs = _without(_tables(conditions=("ctrl", "drug")), *columns)
    setup: dict = {"readout": "area", "features": tuple(FEATURES), "observation_unit": "cell"}
    if "positive" in declared:
        positive = PositiveControl(
            declared["positive"], fovs_seen=5, pair_cols=declared.get("pair_cols")
        )
        setup |= {
            "control": {"condition": "ctrl"},
            "novelty": default_novelty(FEATURES),
            "positive": positive,
        }
    else:
        setup["group_cols"] = declared["group_cols"]
    with pytest.raises(ValueError, match=re.escape(words)):
        report(objects, fovs, Setup(**setup))


def test_a_real_repeat_group_column_holding_single_is_a_label() -> None:
    """A ``repeat_group`` column the tables hold, with its biological repeat, is a label like
    any other, ``single`` included: a positive control naming it runs (review ci, B1)."""
    objects, fovs = _tables(conditions=("ctrl", "drug"), repeats=("single",))
    positive = PositiveControl(
        {"condition": "drug", "repeat_group": "single"}, fovs_seen=5, pair_cols=("repeat_group",)
    )
    setup = Setup(
        readout="area",
        features=tuple(FEATURES),
        observation_unit="cell",
        control={"condition": "ctrl"},
        novelty=default_novelty(FEATURES),
        positive=positive,
    )
    result = report(objects, fovs, setup)
    assert "controls" in result.results
    assert "single_levels" not in result.settings


@pytest.mark.parametrize(
    ("case", "groups"),
    [
        ("no condition", "condition ('single'), biological_repeat"),
        ("no repeat", "condition, biological_repeat ('single')"),
        ("neither", "condition ('single'), biological_repeat ('single')"),
    ],
)
def test_the_check_names_the_analysis_groups_the_report_reads(reported, case, groups) -> None:
    """The data check names the groups the report reads, each missing level as ``single``,
    never "none (all fields pooled)" beside a report grouped by condition and repeat."""
    objects, fovs = _without(_tables(), *LEAN[case])
    found = check_tables(objects, fovs, feature_cols=FEATURES, observation_unit="cell")
    assert f"Analysis groups: {groups}." in found.understood
    result, _ = reported[case]
    assert "Analysis groups: condition · biological repeat." in result.summary(detail="full")


WHOLE_TABLE = {
    "no repeat_group": "repeat_group",
    "no biological_repeat": "biological_repeat",
}


@pytest.mark.parametrize("case", list(WHOLE_TABLE))
def test_a_whole_table_keeps_main_caution(case) -> None:
    """Repeats that cannot be paired (``biological_repeat`` without ``repeat_group``, or the
    reverse) are read over the whole table, with main's (d2d40be) caution: the whole table
    cannot show how much repeats vary; never the sentence for several paired repeats nor
    the one for one repeat."""
    tables = _tables(conditions=("ctrl", "drug"))
    objects, fovs = (t.drop(columns=WHOLE_TABLE[case]) for t in tables)
    setup = Setup(
        readout="area",
        features=tuple(FEATURES),
        observation_unit="cell",
        control={"condition": "ctrl"},
    )
    text = _flat(report(objects, fovs, setup).summary(detail="full"))
    reading = text.split("drug — no repeats paired:")[1].split(". ")[0]
    assert re.search(
        r"cell-level screen \(exploratory\) p [^(]+ \(normalised; the whole table cannot show "
        r"how much repeats vary: at typical variation, with no real effect this test gives "
        r"p ≤ 0\.05 in \d+% to \d+% of experiments\)\.?$",
        reading,
    ), reading
    assert "experiments like this one" not in reading and "what its p is for" not in reading


def test_a_repeat_group_without_biological_repeat_is_not_one_repeat() -> None:
    """``repeat_group`` without ``biological_repeat``: not a missing level (the folder labels
    are), so nothing is asked, nothing written and the pairing's refusal is kept."""
    objects, fovs = _tables(conditions=("ctrl", "drug"))
    lean = (objects.drop(columns="biological_repeat"), fovs.drop(columns="biological_repeat"))
    found = check_tables(*lean, feature_cols=FEATURES, observation_unit="cell")
    assert REPEAT_ASKED not in [p.title for p in found.problems]
    assert not [line for line in found.understood if "all rows are read as one" in line]
    setup = Setup(
        readout="area",
        features=tuple(FEATURES),
        observation_unit="cell",
        control={"condition": "ctrl"},
    )
    result = report(*lean, setup)
    text = _flat(result.summary(detail="full"))
    assert "single_levels" not in result.settings
    assert "biological repeat (single)" not in text and "repeat_folder" not in text
    assert "repeat_group_without_biological_repeat" in text


def test_a_condition_id_without_condition_is_not_asked_as_one_condition() -> None:
    objects, fovs = _tables(conditions=("ctrl", "drug"))
    with_ids = [
        t.assign(condition_id=t["condition"]).drop(columns="condition") for t in (objects, fovs)
    ]
    found = check_tables(*with_ids, feature_cols=FEATURES, observation_unit="cell")
    assert CONDITION_ASKED not in [p.title for p in found.problems]
    assert not [p for p in found.problems if "Or accept one" in p.fix]
    assert any("condition_id_without_condition" in p.title for p in found.errors)


# --- One biological repeat (owner decision 91) and one condition in the scan (decision 93) ---


def test_one_repeat_describes_the_cells_and_reads_no_cell_level_p_as_a_finding() -> None:
    """With one repeat the comparison describes the cells imaged; reproducibility needs
    biological repeats; the screen's p and q are said to check the data's distribution."""
    objects, fovs = _tables(conditions=("ctrl", "drug"), repeats=("rep1",))
    setup = Setup(
        readout="area",
        features=tuple(FEATURES),
        observation_unit="cell",
        control={"condition": "ctrl"},
    )
    text = _flat(report(objects, fovs, setup).summary())
    assert "a description of these cells" in text
    assert "reproducible across independent experiments needs biological repeats" in text
    assert "a check of the data's distribution, not of reproducibility" in text
    for old in (
        "hypotheses for another repeat",
        "every cell an independent draw",
        "every cell counted as independent",
        "it finds candidates, not effects that repeat",
        "gives p ≤ 0.05 with no effect",
        "with no real effect this test gives",
    ):
        assert old not in text
    for framing in ("pseudo-replicat", "sampled cells", "cell sampling"):
        question = text.split("Do the features differ between conditions?")[-1].split(
            "Assumptions"
        )[0]
        assert framing not in question


@pytest.mark.parametrize("case", ["no condition", "one condition"])
def test_the_scan_of_one_condition_says_no_separate_acquisitions(case) -> None:
    from morphocoverage.workflows.scan import scan_design

    tables = _tables()
    if case == "no condition":
        tables = _without(tables, "condition")
    said = scan_design(*tables, feature_cols=FEATURES, observation_unit="cell").summary()
    flat = _flat(said)
    assert "separate acquisitions" not in flat
    assert "holding different conditions" not in flat
    assert "3 biological repeats (rep1, rep2 and rep3); one condition, in every repeat." in flat


def test_a_fov_level_table_reads_its_own_unit(tmp_path) -> None:
    """FOV-level measurements (one row per field, ``observation_unit="fov_summary"``): the
    missing level reads the same, and the one-repeat sentences name the declared unit, never
    cells."""
    objects, fovs = _tables(conditions=("ctrl", "drug"), repeats=("rep1",), fields=8, cells=1)
    objects = objects.drop(columns="label_id")
    lean = _without((objects, fovs), "biological_repeat")
    setup = Setup(
        readout="area",
        features=tuple(FEATURES),
        observation_unit="fov_summary",
        control={"condition": "ctrl"},
    )
    result = report(*lean, setup)
    assert result.settings["single_levels"] == NO_REPEAT
    text = _flat(result.summary())
    assert "a check of the data's distribution, not of reproducibility" in text
    question = text.split("Do the features differ between conditions")[1].split("Assumptions")[0]
    assert "cell" not in question
    html_report(result, *lean, tmp_path)


# --- ci F5: the lean table reads as its explicit twin; nothing else is written ----------------


def _read(result) -> str:
    """The overview as the report says it, its data check aside (the lean table's warning)."""
    text = _flat(result.results["overview"].summary())
    return re.sub(r"\S* ?Data checks: (no warning|\d+ warnings? \(.*?\))\.", "", text)


@pytest.mark.parametrize("case", list(LEAN))
def test_a_lean_table_reads_as_the_table_that_labels_the_level_single(case) -> None:
    """Review ci, F5: every result of the lean table equals that of the same table with the
    level written as a column holding ``single`` (same seeds), and only the lean report says
    what it assumed: the settings differ by ``single_levels`` alone."""
    lean = _without(_tables(conditions=("ctrl", "drug")), *LEAN[case])
    explicit = with_single_levels(*lean)
    assert all(not missing_levels(t, None) for t in explicit)  # the twin holds every level
    setup = Setup(readout="area", features=tuple(FEATURES), observation_unit="cell")
    found, twin = report(*lean, setup), report(*explicit, setup)
    assert sorted(found.results) == sorted(twin.results)
    for key, value in found.results.items():
        if key == "overview":
            assert _read(found) == _read(twin)
        elif hasattr(value, "summary"):
            assert value.summary() == twin.results[key].summary(), key
        else:
            assert (value is None) == (twin.results[key] is None), key
    assert found.not_assessed == twin.not_assessed
    assert "single_levels" not in twin.settings
    assert {k: v for k, v in found.settings.items() if k != "single_levels"} == twin.settings


def test_a_level_held_by_one_table_or_incompletely_is_not_written_single() -> None:
    """Review ci, F5: a level one table holds is not missing (nothing written, nothing asked),
    and a level column with empty values is refused as before, its gaps never read as
    ``single``."""
    objects, fovs = _tables(conditions=("ctrl", "drug"))
    one = (objects.drop(columns="condition"), fovs)
    assert missing_levels(*one) == ()
    assert with_single_levels(*one)[0] is one[0]
    gaps = [t.astype({"condition": object}) for t in (objects, fovs)]
    for t in gaps:
        t.loc[0, "condition"] = np.nan
    assert missing_levels(*gaps) == ()
    found = check_tables(*gaps, feature_cols=FEATURES, observation_unit="cell")
    assert not found.ok and CONDITION_ASKED not in [p.title for p in found.problems]
    setup = Setup(readout="area", features=tuple(FEATURES), observation_unit="cell")
    with pytest.raises(ValueError, match="contains missing group values"):
        report(*gaps, setup)
