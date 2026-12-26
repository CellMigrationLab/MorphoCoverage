"""What two readers of the reports found on 25 December 2026: a label, a table or a page that said
something else than the sentence beside it, or left out what it holds for. Only words: no number,
answer or limit is tested here."""

from __future__ import annotations

import html
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _helpers_html import _tables
from _helpers_workflows import _scenario_report

from morphocoverage.retrospective.report_sampling import _unusual_share
from morphocoverage.retrospective.report_status_conditions import _discovery_headline
from morphocoverage.sampling_unit.populations import _COLUMNS, Populations
from morphocoverage.sampling_unit.reagents_text import reagents_parts
from morphocoverage.workflows import Setup, _html_enough, _html_plan, entry, html_report, report
from morphocoverage.workflows._html_cards import chip_words
from morphocoverage.workflows._html_render import chip
from morphocoverage.workflows._population_rule_words import rule_words
from morphocoverage.workflows._populations import PopulationsResult, _verdict
from morphocoverage.workflows._populations import _headline as groups_headline

# --- a group of cells more or less common ------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "label"),
    [
        ({"G1": {"c1": 1}}, "More common (exploratory)"),
        ({"G1": {"c1": -1}}, "Less common (exploratory)"),
        ({"G1": {"c1": 1, "c2": -1}}, "Share differs (exploratory)"),
        # Beyond the three conditions, and the three groups, that the headline names.
        ({"G1": {"c1": 1, "c2": 1, "c3": 1, "c4": -1}}, "Share differs (exploratory)"),
        (
            {"G1": {"c1": 1}, "G2": {"c1": 1}, "G3": {"c1": 1}, "G4": {"c1": -1}},
            "Share differs (exploratory)",
        ),
    ],
)
def test_the_label_of_the_groups_follows_the_direction_of_their_tests(said, label) -> None:
    result = _enriched(said)
    status, headline = groups_headline(result, SETUP, [], *_verdict(result))
    page = SimpleNamespace(
        results={"populations": result},
        document=SimpleNamespace(headlines={"populations": headline}),
    )
    words = chip_words(page)
    assert label in chip(status, "populations", headline, words.get("populations"))


def _enriched(said: dict[str, dict[str, int]]) -> PopulationsResult:
    """Groups, each more (1) or less (-1) common in conditions across 3 repeats; the last the
    largest."""
    names = list(said)
    labels = pd.Series([n for i, n in enumerate(names) for _ in range(10 * (i + 1))])
    table = pd.DataFrame(
        [
            {
                **dict.fromkeys(_COLUMNS),
                "population": name,
                "kind": "group",
                "observations": 10 * (i + 1),
                "share": 0.01 * (i + 1),
                "defining": [("area", 2.0)],
                "defined_by": "high area",
                "rule": "",
                "rule_terms": (),
                "repeats": 3,
            }
            for i, name in enumerate(names)
        ],
        columns=_COLUMNS,
    )
    tests = pd.DataFrame(
        [
            {
                "feature": name,
                "condition": condition,
                "control_condition": "ctrl",
                "d": float(side),
                "repeats": 3,
                "higher": 3 * (side > 0),
                "lower": 3 * (side < 0),
                "p_paired": 0.001,
                "q_paired": 0.01,
                "share": 0.2,
                "control_share": 0.1,
            }
            for name, sides in said.items()
            for condition, side in sides.items()
        ]
    )
    settings = {"features": ["area", "speed"], "observations": len(labels), "assigned": 1.0}
    return PopulationsResult(Populations(labels, table, settings), tests, None, "ctrl")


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
    assert said.endswith("against 4% of the controls' own)")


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


# --- through the page ----------------------------------------------------------------------------

SETUP = Setup(
    readout="area",
    features=("area", "speed", "aspect"),
    control={"condition": "ctrl"},
    observation_unit="cell",
)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A report on made-up cells, and the words of its page."""
    objects, fovs = _tables()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, SETUP)
        page = html_report(result, objects, fovs, tmp_path_factory.mktemp("page"))
    return result, page.read_text(encoding="utf-8")


def test_a_feature_no_test_makes_a_candidate_gets_no_projection_in_its_tab_either(made) -> None:
    result, page = made
    features = result.results["enough_features"]
    assert not features.table.set_index("feature").loc["aspect", "flagged"]
    needing = _html_enough._panel(features.contrasts["aspect"], "aspect", None, "group", 3, False)
    said = html.unescape(re.sub(r"<[^>]+>", " ", needing))
    assert "the interval still includes 0: not projected (no candidate difference)." in said
    assert not re.search(r"no: about \d", said)
    assert html.escape("not settled: not projected (no candidate difference)") in page
    full = " ".join(result.document.sections["enough"].split())
    assert "not settled: not projected (no candidate difference)" in full


def test_every_condition_reproducible_names_the_features_it_is_true_for(monkeypatch) -> None:
    tests = pd.DataFrame(
        {
            "feature": ["area", "speed", "aspect"],
            "condition": "drug",
            "p_paired": [0.001, 0.4, np.nan],  # aspect: not tested across repeats
            "confirmed": [True, False, False],
        }
    )
    result = SimpleNamespace(discovery=SimpleNamespace(tests=tests))
    monkeypatch.setattr(_html_plan, "pilot_conditions", lambda discovery: set())
    monkeypatch.setattr(_html_plan, "_repeats_line", lambda discovery: "")
    monkeypatch.setattr(_html_plan, "_done", lambda result: set())
    monkeypatch.setattr(_html_plan, "_plans", lambda result: [("area", None)])
    monkeypatch.setattr(_html_plan, "_plan_rows", lambda *given: ([], ["area"]))
    _, panel = _html_plan._difference_goal(result)
    assert (
        "Every condition is reproducible across repeats for area. Not shown yet in every "
        "condition: speed."
    ) in panel


def _single_values():
    """One value per sample, no field: a blot of 3 repeats, 2 lanes each."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "condition": condition,
            "biological_repeat": f"r{repeat}",
            "repeat_group": f"r{repeat}",
            "lane": f"{condition}{repeat}{lane}",
            "band": rng.normal(mean, 0.1),
        }
        for repeat in range(3)
        for condition, mean in (("ctrl", 1.0), ("drug", 2.0))
        for lane in range(2)
    ]
    return pd.DataFrame(rows)


def test_a_table_without_fields_lists_no_rule_and_no_wells(tmp_path) -> None:
    source = tmp_path / "blot.csv"
    _single_values().to_csv(source, index=False)
    settings = {
        "entry": {
            "features": ["band"],
            "readout": "band",
            "observation_unit": "lane",
            "control": {"condition": "ctrl"},
            "aim": "population",
        }
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = entry.run_folder(source, settings=settings)
    page = (result.output / "report.html").read_text(encoding="utf-8")
    page = page[: page.index('id="files-data"')]
    assert "Stopping rules checked" not in page and "Precision asked" not in page
    assert "whether these wells differ" not in page
    # No image was measured, so there is nothing of preprocessing to know.
    assert "reprocessing found" not in page
