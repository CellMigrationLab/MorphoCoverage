"""The report guides what to do next (owner, 2026-10-02): "Do the conditions differ?" opens
with the significant features per condition (the candidates, said as such, with fewer than 3
biological repeats), the best-ranked features are plotted without forcing the readout, and
each answer ends with the analysis that follows from it, as code that runs."""

from __future__ import annotations

import html
import re
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _helpers_rare_fingerprint import PLAIN, _screen, _screen_report, _setup

from morphocoverage import workflows
from morphocoverage.workflows import report
from morphocoverage.workflows._html_cards import significant_summary
from morphocoverage.workflows._html_next import (
    _group_fields,
    _repeats_line,
    fields_next,
    fields_value,
    fov_counts,
    populations_next,
)
from morphocoverage.workflows._shared import check_workflow_inputs
from morphocoverage.workflows.figures import plots


@pytest.fixture(scope="module")
def screen():
    objects, fovs, _, result = _screen_report(**PLAIN)
    return objects, fovs, result


class _Result:
    """A report's discovery alone, as significant_summary reads it."""

    def __init__(self, tests):
        self.discovery = type("Discovery", (), {"tests": tests})()
        self.results = {}


def _tests(repeats, lower, higher, confirmed=False):
    return pd.DataFrame(
        {
            "feature": ["area", "dna"],
            "condition": ["drug", "drug"],
            "control_condition": ["ctrl", "ctrl"],
            "repeats": [repeats, repeats],
            "lower": [lower, 0],
            "higher": [higher, repeats],
            "d": [-1.2, 0.8],
            "passes": [True, True],
            "q_cells": [0.001, 0.01],
            "q_paired": [0.01 if confirmed else float("nan")] * 2,
            "confirmed": [confirmed, False],
            "status": ["ok", "ok"],
            "change": [0.41, 1.3],
            "paired_values": ["normalised"] * 2,
            "d_repeat_mean": [-1.1, 0.7],
        }
    )


def _words(markup):
    markup = "".join(markup) if isinstance(markup, tuple) else markup  # the summary, its Details
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", markup))


def test_the_summary_names_the_significant_features_per_condition():
    words = _words(significant_summary(_Result(_tests(3, 3, 0, confirmed=True)), str))
    assert "Features with a reproducible difference from ctrl" in words
    assert "drug : 1 of 2" in words
    assert "area: lower in 3 of 3 repeats (×0.41, adjusted p 0.010; cell-level d -1.20)" in words


def test_without_a_significant_feature_the_trends_are_named_once():
    # The trend line only from 6 repeats (owner, 2026-10-06, audit 8).
    words = _words(significant_summary(_Result(_tests(6, 6, 0)), str))
    assert "drug : 0 of 2; the same direction in every repeat, not significant" in words
    assert words.count("area lower") == 1 and words.count("dna higher") == 1
    fewer = _words(significant_summary(_Result(_tests(3, 3, 0)), str))
    assert "drug : 0 of 2." in fewer
    assert "same direction" not in fewer


def test_what_is_not_shown_names_its_largest_change_and_is_no_evidence_of_no_effect():
    """Owner, 25 December 2026. The largest change is the largest |Cohen's d| over all
    observations among the features tested across repeats, whatever its adjusted p."""
    tests = _tests(3, 3, 0).assign(q_paired=[0.058, 0.051])
    words = _words(significant_summary(_Result(tests), str))
    assert (
        "The largest change is area, ×0.41: lower in 3 of 3 repeats, but not statistically "
        "reproducible (adjusted p 0.058; the limit is 0.05). Nothing is proven: neither a "
        "difference nor its absence."
    ) in words
    assert "trend" not in words.lower()
    # Without a d, the smallest adjusted p.
    words = _words(significant_summary(_Result(tests.assign(d=float("nan"))), str))
    assert (
        "dna, ×1.30: higher in 3 of 3 repeats, but not statistically reproducible "
        "(adjusted p 0.0510" in words
    )


def test_with_two_repeats_the_summary_gives_the_candidates_that_agree():
    words = _words(significant_summary(_Result(_tests(2, 1, 1)), str))
    assert "needs at least 3 repeats (you have 2)" in words
    # area goes down in one repeat and up in the other: left out.
    assert "1 candidate that goes the same way in both repeats" in words
    assert "dna: higher" in words and "area" not in words.split("candidate features")[-1]


def test_with_one_repeat_every_candidate_is_given_as_exploratory():
    words = _words(significant_summary(_Result(_tests(1, 1, 0)), str))
    assert "needs at least 3 repeats (you have 1)" in words
    assert "2 candidates: " in words and "area" in words and "dna" in words


def test_with_two_repeats_the_plan_says_reproducibility_cannot_be_assessed_never_significance():
    # Owner decision 134 (cd review B3d): no "called significant" for a 1-2 repeat pilot.
    discovery = SimpleNamespace(tests=_tests(2, 1, 1), settings={})
    line = _repeats_line(discovery)
    assert line.startswith(
        "With 2 biological repeats, no difference can be assessed for reproducibility across "
        "biological repeats: the test across repeats needs at least 3. Plan at least 3"
    )
    assert "significant" not in line


def test_the_plots_are_the_best_ranked_the_readout_only_when_it_ranks(screen):
    objects, fovs, result = screen
    ranked = result.discovery.top()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drawn = plots(objects, fovs, result.setup, ranking=result.discovery, pairwise=False)
    assert list(drawn) == list(ranked)[:5]

    # No feature ranks: the readout alone.
    nothing = replace(result.discovery, ranking=result.discovery.ranking.iloc[:0])
    assert not nothing.top()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = plots(objects, fovs, result.setup, ranking=nothing, pairwise=False)
    assert list(alone) == [result.setup.readout]


def _run(markup, namespace):
    """Run the code of a "What to do next" box, as a user would paste it."""
    code = re.search(r"<pre><code>(.*?)</code></pre>", markup, re.DOTALL).group(1)
    exec(html.unescape(code), namespace)  # noqa: S102 - the page's own code, as a user runs it


def test_the_populations_next_step_declares_the_population_as_the_rare_phenotype(
    screen, monkeypatch
):
    objects, fovs, result = screen
    seen = {}

    def fake_report(objects, fovs, setup):
        # The setup is valid for these tables, the population's label among them.
        check_workflow_inputs(objects, fovs, setup)
        seen.update(objects=objects, setup=setup)
        return result

    monkeypatch.setattr(workflows, "report", fake_report)
    markup = populations_next(result, fovs, objects)
    table = result.results["populations"].populations.table
    small = table.sort_values("share").iloc[0]
    words = _words(markup)
    # Validate on the images first, its fields named; then label it with its rule.
    assert f"First validate {small['population']}" in words and "open the images" in words
    assert "label its cells with its rule, picked by" in words
    _run(markup, {"result": result, "objects": objects.copy(), "fovs": fovs})
    setup = seen["setup"]
    assert setup.rare_label == small["population"]
    labelled = seen["objects"][small["population"]]
    # The rule labels about the group's share of the cells (it is checked on held-out cells),
    # and the code declares the share it labels.
    assert labelled.dtype == bool and labelled.mean() == pytest.approx(small["share"], abs=0.03)
    assert setup.rare.object_prevalence == pytest.approx(labelled.mean(), abs=1e-4)
    # Planning its fields is the plan section's (_html_plan), not this step's.
    assert "optimise" not in markup


def test_the_fields_next_step_runs_the_report_without_the_fields(screen, monkeypatch):
    objects, fovs, result = screen
    key = ["condition", "biological_repeat", "technical_repeat", "image_file"]
    flagged = [tuple(row) for row in fovs[key].head(2).itertuples(index=False)]
    seen = {}
    monkeypatch.setattr(
        workflows,
        "report",
        lambda objects, fovs, setup, **kw: seen.update(objects=objects, fovs=fovs, **kw),
    )
    markup = fields_next(flagged, key)
    # The sentence says what to do once the images confirm it; the code is folded.
    assert "If you confirm that some should be excluded" in _words(markup)
    assert "<details><summary>Show the code</summary><pre><code>" in markup
    # Removing a field is opt-in (audit 10): as given, the code removes none.
    _run(markup, {"result": result, "objects": objects, "fovs": fovs})
    assert len(seen["fovs"]) == len(fovs)
    # Each line uncommented, the fields are left out.
    _run(markup.replace("    # (", "    ("), {"result": result, "objects": objects, "fovs": fovs})
    assert len(seen["fovs"]) == len(fovs) - 2
    gone = set(fovs["image_file"].head(2))
    assert not gone & set(seen["objects"]["image_file"])
    assert len(seen["objects"]) == len(objects) - objects["image_file"].isin(gone).sum()


def test_too_few_fields_per_well_give_no_counts_to_replay():
    fovs = pd.DataFrame({"condition": ["a", "a", "b"], "image_file": ["1", "2", "3"]})
    assert fov_counts(fovs) == []
    many = pd.DataFrame({"condition": ["a"] * 40, "image_file": [str(i) for i in range(40)]})
    counts = fov_counts(many)
    assert len(counts) == 4 and max(counts) <= 26


def test_field_counts_are_planned_in_the_setup_analysis_groups():
    # Regression (#341): the wells were always the MorphoBricks columns, so a custom group
    # column was pooled and group_cols that pool the technical repeat were split.
    fovs = pd.DataFrame(
        {
            "condition": ["a"] * 24,
            "technical_repeat": ["w1", "w2", "w3"] * 8,
            "plate": ["p1", "p2"] * 12,
            "image_file": [str(i) for i in range(24)],
        }
    )
    assert fov_counts(fovs) == [2, 3, 4]  # wells of 8 fields
    assert fov_counts(fovs, ("condition",)) == [2, 4, 6, 12]  # the 24 fields pooled
    assert fov_counts(fovs, ("condition", "plate")) == [2, 3, 4, 6]  # plates of 12


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_with_one_feature_the_summary_gives_the_conditions_by_verdict():
    from morphocoverage.workflows._html_cards import readout_summary

    objects, fovs = _screen()
    setup = _setup(features=("area",), fingerprint=(), rare=None, rare_label=None, novelty=None)
    result = report(objects, fovs, setup)
    assert significant_summary(result, str) == ("", "")
    words = _words(readout_summary(result, str))
    assert words.strip().startswith("area, compared with siCTRL, condition by condition:")
    assert re.search(r"(Reproducible across repeats|Same direction|Not shown)", words)
    assert "arrest" in words and "narrow" in words


def test_the_integrity_fields_are_listed_in_the_code_with_the_others():
    key = ["condition", "biological_repeat", "technical_repeat", "position_id"]
    code = html.unescape(fields_next([("a", "1", "w", "f1"), ("a", "1", "w", "f1")], key))
    assert code.count("('a', '1', 'w', 'f1')") == 1 and "# ..." not in code


def test_conditions_with_nothing_to_say_share_one_line():
    """With many conditions, those with no feature significant and no trend share a line
    (stress test, 2026-10-05: 150 bullets saying the same)."""
    rows = []
    for k in range(6):
        for feature in ("area", "dna"):
            rows.append(
                {
                    "feature": feature,
                    "condition": f"siGENE{k:03d}",
                    "control_condition": "ctrl",
                    "repeats": 3,
                    "lower": 1,
                    "higher": 2,
                    "d": 0.1,
                    "passes": False,
                    "q_cells": 0.6,
                    "q_paired": 0.7,
                    "confirmed": k == 0 and feature == "area",
                    "status": "ok",
                    "change": 1.02,
                    "paired_values": "normalised",
                    "d_repeat_mean": 0.1,
                }
            )
    words = _words(significant_summary(_Result(pd.DataFrame(rows)), str))
    assert "0 of 2" in words and "Nothing is proven: neither a difference nor its absence." in words
    assert "4 conditions" not in words and "siGENE001" in words
    assert words.count("siGENE000") == 2 and "1 of 2" in words


def test_quality_control_fields_and_new_states_are_two_cards():
    """Audit 10 (A14, B3; owner, 2026-10-06): "Fields to check (quality control)" lists the
    acquisition anomalies and the other reasons, its code removes none until a line is
    uncommented, and the new states are a card of their own, exploratory, never removed."""
    from types import SimpleNamespace

    from morphocoverage.retrospective import inspect_fovs
    from morphocoverage.sampling_unit.acquisition import acquisition_anomalies
    from morphocoverage.workflows import default_novelty
    from morphocoverage.workflows._html_fields import (
        NEW_STATES,
        fields_card,
        new_states_card,
    )

    rng = np.random.default_rng(1)
    rows = []
    for field in range(12):
        values = rng.normal(10, 1, (30, 3))
        if field == 3:
            values[:, 0] *= 20  # far from the other fields: an acquisition anomaly
        if field == 7:
            values[:8] = rng.normal([30, 2, 25], 0.1, (8, 3))  # a state no other field shows
        frame = pd.DataFrame(values, columns=["x", "y", "w"])
        rows.append(frame.assign(condition="ctrl", biological_repeat="R1", position_id=field))
    objects = pd.concat(rows, ignore_index=True)
    fovs = objects[["condition", "biological_repeat", "position_id"]].drop_duplicates()
    features = ["x", "y", "w"]
    unit = {"observation_unit": "cell"}
    novelty = default_novelty(features)
    inspection = inspect_fovs(
        objects, fovs, feature_cols=features, novelty=novelty, count_ratio=None, **unit
    )
    anomalies = acquisition_anomalies(objects, fovs, feature_cols=features, **unit)
    setup = SimpleNamespace(unit_word="cell", unit_words="cells")
    results = {"inspection": inspection, "acquisition": anomalies}
    result = SimpleNamespace(results=results, setup=setup)

    def card(key, body):
        return f"<section id={key}>{body}</section>"

    qc = fields_card(
        result, "", "", card, lambda text: text, "Which fields have unusual measurements?"
    )
    new = new_states_card(result, card, lambda text: text)
    assert new.startswith(f"<section id={NEW_STATES}>") and "In 2 fields." in new
    assert "SDs above the other fields" in qc and "ctrl · repeat R1 · 3" in qc
    assert "ctrl · repeat R1 · 7" not in qc
    code = html.unescape(re.search(r"<pre><code>(.*?)</code></pre>", qc, re.DOTALL).group(1))
    assert "    # ('ctrl', 'R1', 3)," in code
    assert "ctrl · repeat R1 · 7" in new
    assert "Novelty is exploratory" in new


def _code(block: str) -> str:
    return html.unescape(re.search(r"<code>(.*?)</code>", block, re.DOTALL).group(1))


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    fovs = pd.DataFrame(
        {
            "condition": ["a", "a", "a", "a"],
            "position_id": pd.Series([1, "1", 2, "x,y=z"], dtype=object),
        }
    )
    objects = fovs.loc[fovs.index.repeat(2)].reset_index(drop=True).assign(v=1.0)
    return objects, fovs


def _run_fields_code(fields) -> tuple[list[bool], list[bool]]:
    objects, fovs = _tables()
    code = _code(fields_next(fields, ["condition", "position_id"]))
    uncommented = re.sub(r"^    # (\(.*\)),$", r"    \1,", code, flags=re.MULTILINE)
    before_report = uncommented.split("result = report(")[0]
    namespace = {"objects": objects, "fovs": fovs, "result": SimpleNamespace(setup=None)}
    exec(before_report, namespace)  # noqa: S102
    return list(namespace["keep"]), list(namespace["inside"])


def test_an_integer_and_a_text_identity_that_print_alike_are_two_fields():
    keep, inside = _run_fields_code([("a", 1)])  # field 1 (an integer), not "1"
    assert keep == [False, True, True, True]
    assert inside == [True, True, False, False, False, False, False, False]
    keep, _ = _run_fields_code([("a", "1")])
    assert keep == [True, False, True, True]


def test_values_with_separators_are_matched_exactly():
    keep, _ = _run_fields_code([("a", "x,y=z")])
    assert keep == [True, True, True, False]


def test_the_code_lists_typed_literals_and_refuses_types_it_cannot_write():
    block = fields_next([("a", 1), ("a", "1")], ["condition", "position_id"])
    code = _code(block)
    assert "# ('a', 1)," in code and "# ('a', '1')," in code
    assert fields_value(1.5) == 1.5 and fields_value(True) is True
    with pytest.raises(TypeError, match="cannot be written as code"):
        fields_value(object())


def test_a_field_named_by_a_date_is_written_as_the_date_it_is():
    """A repeat column read as dates (``parse_dates``) stopped the whole page with a
    ``TypeError`` once a field was flagged (#338); the date is written as code that matches it."""
    fovs = pd.DataFrame(
        {
            "biological_repeat": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-02-01"]),
            "image_file": ["f1", "f2", "f1"],
        }
    )
    key = list(fovs.columns)
    for repeat in (fovs["biological_repeat"][0], fovs["biological_repeat"].to_numpy()[0]):
        code = _code(fields_next([(repeat, "f1")], key))
        assert "# (pd.Timestamp('2026-01-01 00:00:00'), 'f1')," in code
        namespace = {"objects": fovs, "fovs": fovs, "result": SimpleNamespace(setup=None)}
        exec(code.replace("    # (", "    (").split("result = report(")[0], namespace)  # noqa: S102
        assert list(namespace["keep"]) == [False, True, True]
    assert "# ('f1',)," in _code(fields_next([("f1",)], ["image_file"]))


def test_the_fields_to_remove_are_written_with_the_folder_labels_of_the_given_tables():
    # The report names conditions and repeats by their IDs; the code runs on the user's tables,
    # which hold the folder labels (experiment-v1 section 3.4).
    from morphocoverage.workflows._html_fields import given_identities

    key = ["condition", "biological_repeat", "position_id"]
    labels = [("ctrl", "Day1", "control", "rep1"), ("DrugA", "Day1", "DrugA", "experiment_23")]
    result = SimpleNamespace(settings={"folder_labels": labels})
    flagged = [("ctrl", "Day1", "img0"), ("DrugA", "Day1", "img3"), ("other", "Day9", "img1")]
    assert given_identities(result, flagged, key) == [
        ("control", "rep1", "img0"),
        ("DrugA", "experiment_23", "img3"),
        ("other", "Day9", "img1"),
    ]
    unrenamed = SimpleNamespace(settings={})
    assert given_identities(unrenamed, flagged, key) is flagged


def test_two_fields_that_print_alike_are_not_counted_as_one():
    """Fields 1 and "1" are two fields: a group's fields to open merged them into one with both
    their cells (#338)."""
    fovs = pd.DataFrame(
        {
            "condition": "c",
            "biological_repeat": "r",
            "position_id": pd.Series([1, "1", 2], dtype=object),
        }
    )
    objects = fovs.loc[fovs.index.repeat([2, 2, 3])].reset_index(drop=True).assign(area=1.0)
    found = SimpleNamespace(
        settings={"features": ["area"]}, membership=lambda name: pd.Series(1.0, objects.index)
    )
    result = SimpleNamespace(setup=SimpleNamespace(common={}))
    fields = _group_fields(result, SimpleNamespace(populations=found), objects, fovs, "G1")
    assert [held for _, held in fields] == [3, 2, 2]
