"""The report guides what to do next (owner, 2026-10-02): the best-ranked features are plotted
without forcing the readout, and the answers that call for a look at the images end with the
analysis that follows from it, as code that runs. "Do the features differ between conditions?" says
what few repeats leave: the candidates."""

from __future__ import annotations

import html
import re
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _helpers_rare_fingerprint import PLAIN, _screen_report

from morphocoverage import workflows
from morphocoverage.workflows._html_groups import _fields
from morphocoverage.workflows._html_next import (
    _repeats_line,
    declare_group,
    fields_next,
    fields_value,
    fov_counts,
)
from morphocoverage.workflows._shared import check_workflow_inputs
from morphocoverage.workflows.answers import conditions, groups
from morphocoverage.workflows.answers.words import Words
from morphocoverage.workflows.figures import plots


@pytest.fixture(scope="module")
def screen():
    objects, fovs, _, result = _screen_report(**PLAIN)
    return objects, fovs, result


def _tests(repeats, lower, higher):
    return pd.DataFrame(
        {
            "feature": ["area", "dna"],
            "condition": ["drug", "drug"],
            "repeats": [repeats, repeats],
            "lower": [lower, 0],
            "higher": [higher, repeats],
            "passes": [True, True],
            "status": ["ok", "ok"],
        }
    )


def _words(markup):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", markup))


@pytest.mark.parametrize(
    ("compared", "repeats", "results", "said"),
    [
        ("yes", 3, ["reproducible", "not seen"], "1 of 2 features is reproducible: area."),
        ("yes", 3, ["not seen", "not seen"], "0 of 2 features are reproducible."),
        (
            "fewer than 3 repeats",
            2,
            ["seen", "seen"],
            (
                "Not known: 2 repeats hold both drug and its control, at least 3 are needed. "
                "Candidates: 1 of 2 features."
            ),
        ),
    ],
)
def test_the_answer_of_a_condition_names_what_is_reproducible(compared, repeats, results, said):
    rows = pd.DataFrame({"feature": ["area", "dna"], "condition": "drug", "result": results})
    rows = rows.assign(
        compared=compared, repeats=repeats, donors=0, control_donors=0, d=1.0, change=""
    )
    rows["candidate"] = [True, False]
    group = conditions.Group("drug", "drug", rows, False)
    assert conditions.answer(Words(), group) == said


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
    markup = declare_group(result, fovs, objects)
    table = result.results["populations"].populations.table
    small = table.sort_values("share").iloc[0]
    # Validate on the images first; then declare the group, labelled with its rule.
    assert f"Is {small['population']} one real state on its images?" in _words(markup)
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
    # The sentence leaves the choice to the reader; the code is folded.
    assert "Compare the two reports before you decide." in _words(markup)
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


def test_the_integrity_fields_are_listed_in_the_code_with_the_others():
    key = ["condition", "biological_repeat", "technical_repeat", "position_id"]
    code = html.unescape(fields_next([("a", "1", "w", "f1"), ("a", "1", "w", "f1")], key))
    assert code.count("('a', '1', 'w', 'f1')") == 1 and "# ..." not in code


def test_quality_control_fields_and_new_states_are_listed_apart():
    """Audit 10 (A14, B3; owner, 2026-10-06): "Any issues with your measurements?" lists the
    acquisition anomalies and the other reasons, its code removes none until a line is
    uncommented, and the new states are listed apart, never removed."""
    from morphocoverage.retrospective import inspect_fovs
    from morphocoverage.sampling_unit.acquisition import acquisition_anomalies
    from morphocoverage.workflows import default_novelty
    from morphocoverage.workflows._flagged_fields import flagged_fields, new_kinds
    from morphocoverage.workflows._html_fields import fields_body
    from morphocoverage.workflows._said import _in_new_kinds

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
    results = {"inspection": inspection, "acquisition": anomalies}
    result = SimpleNamespace(results=results, setup=None)

    details = fields_body(result, flagged_fields(results), [], lambda text: text)
    assert "times the usual spread between fields" in details and "ctrl · repeat R1 · 3" in details
    assert "ctrl · repeat R1 · 7" not in details
    code = html.unescape(re.search(r"<pre><code>(.*?)</code></pre>", details, re.DOTALL).group(1))
    assert "    # ('ctrl', 'R1', 3)," in code and "'R1', 7)" not in code
    listed = new_kinds(results)
    assert "ctrl · repeat R1 · 7" in [name for name, _ in listed] and len(listed) == 2
    held = int(inspection.fovs.loc[inspection.fovs["reason"] == "new state", "value"].sum())
    # The numbers and the images to open, never "more than chance" from a stated rate.
    answer = _in_new_kinds(Words(), results, len(listed)).text
    assert answer == f"2 fields listed, with {held} cells in all." and held >= 8
    assert "look at the images" in groups.TEXT.new_general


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
    objects = fovs.loc[fovs.index.repeat([2, 2, 3])]
    said = _fields(objects, list(fovs.columns))
    assert said == "c · r · 2 (3); c · r · 1 (2); c · r · 1 (2)"
