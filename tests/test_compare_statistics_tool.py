"""``tools/compare_statistics_0_2_0.py`` refuses what it cannot prove (ChatGPT review bl, D2):
a missing column, a duplicate row key, an exception (also the same one on both sides), a row
on one side only, an unlisted or misdescribed change, a stale reason, another environment;
and the committed records, reasons and summary agree with each other."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "reference"
_spec = importlib.util.spec_from_file_location(
    "compare_statistics_0_2_0", ROOT / "tools" / "compare_statistics_0_2_0.py"
)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def _record(value: list) -> dict:
    environment = {
        "python": "3.11",
        "executable": "python",
        "platform": "linux",
        "dependencies": {"numpy": "2"},
        "threads": {"variables": {}, "threadpools": []},
    }
    return {
        "provenance": environment,
        "tool_sha256": "t",
        "lab_objects_sha256": "l",
        "n_permutations": 499,
        "datasets": {"set": {"route": {"row": {"p": value, "d": ["float", 1.0]}}}},
    }


def _reasons(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "reasons.json"
    path.write_text(json.dumps({"reasons": {"why": "a reviewed reason"}, "rows": rows}))
    return path


def _row(before: list, after: list) -> dict:
    return {"dataset": "set", "route": "route", "row": "row", "column": "p"} | {
        "before": before,
        "after": after,
        "reason": "why",
    }


def test_a_listed_change_passes_and_anything_else_is_a_problem(tmp_path):
    old, new = _record(["float", 0.5]), _record(["float", 0.25])
    listed = _reasons(tmp_path, [_row(["float", 0.5], ["float", 0.25])])
    changes, problems = tool.compare_records(old, new, listed)
    assert problems == [] and changes[0]["reason"] == "why"
    # unlisted
    assert tool.compare_records(old, new, _reasons(tmp_path, []))[1]
    # listed with other values
    other = _reasons(tmp_path, [_row(["float", 0.5], ["float", 0.3])])
    assert "but the reasons list" in tool.compare_records(old, new, other)[1][0]
    # listed but unchanged (stale)
    assert "unchanged or absent" in tool.compare_records(old, old, listed)[1][0]


def test_types_and_missingness_are_compared(tmp_path):
    empty = _reasons(tmp_path, [])
    changes, problems = tool.compare_records(
        _record(["float", 1.0]), _record(["float64", 1.0]), empty
    )
    assert changes[0]["type_changed"] and problems
    changes, _ = tool.compare_records(_record(["float", 0.5]), _record(["float", "nan"]), empty)
    assert changes[0]["missingness_changed"]


def test_exceptions_rows_on_one_side_and_environments_are_refused(tmp_path):
    empty = _reasons(tmp_path, [])
    raised = _record(["float", 1.0])
    raised["datasets"]["set"]["route"] = {"error": {"error": ["error", "ValueError: x"]}}
    # the same exception on both sides is still refused
    problems = tool.compare_records(raised, copy.deepcopy(raised), empty)[1]
    assert any("raised ValueError" in p for p in problems)
    fewer = _record(["float", 1.0])
    del fewer["datasets"]["set"]["route"]["row"]["d"]
    problems = tool.compare_records(_record(["float", 1.0]), fewer, empty)[1]
    assert any("on one side only" in p for p in problems)
    other = _record(["float", 1.0])
    other["provenance"]["dependencies"] = {"numpy": "1"}
    problems = tool.compare_records(_record(["float", 1.0]), other, empty)[1]
    assert any("dependencies" in p for p in problems)


def test_rows_refuse_a_missing_column_and_a_duplicate_key():
    table = pd.DataFrame({"feature": ["a", "a"], "p": [0.1, 0.2]})
    with pytest.raises(KeyError, match="required columns missing"):
        tool._rows(table, ["feature"], ["q"])
    with pytest.raises(ValueError, match="duplicate row key"):
        tool._rows(table, ["feature"], ["p"])


def test_values_are_typed_and_unknown_types_refused():
    assert tool._typed(np.float64(np.nan)) == ["float64", "nan"]
    assert tool._typed(True) == ["bool", True]
    assert tool._typed(np.bool_(False))[1] is False
    assert tool._typed(np.int64(3)) == ["int64", 3]
    with pytest.raises(TypeError):
        tool._typed(object())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_committed_comparison_is_the_diff_of_the_committed_records():
    base = REFERENCE / "statistics_0_2_0_base.json"
    head = REFERENCE / "statistics_0_2_0_head.json"
    reasons = REFERENCE / "statistics_0_2_0_reasons.json"
    summary = json.loads((REFERENCE / "statistics_0_2_0_comparison.json").read_text())
    assert summary["base"]["sha256"] == _sha256(base)
    assert summary["head"]["sha256"] == _sha256(head)
    assert summary["reasons"]["sha256"] == _sha256(reasons)
    assert summary["base"]["commit"] == tool.BASE_COMMIT
    old, new = json.loads(base.read_text()), json.loads(head.read_text())
    changes, problems = tool.compare_records(old, new, reasons)
    assert problems == [] and summary["problems"] == []
    assert changes == summary["changes"]
    # both records were made by this tool's current text
    assert old["tool_sha256"] == new["tool_sha256"] == _sha256(Path(tool.__file__))


def test_the_exact_reference_enumerates_with_exact_ties():
    from fractions import Fraction

    # three distinct field means a side: only the observed assignment and its mirror
    row = tool._exact_row(
        [Fraction(0), Fraction(1, 10), Fraction(2, 10)], [Fraction(10), Fraction(11), Fraction(12)]
    )
    assert row["total"] == 20 and row["extreme_exact"] == 2 and row["p_exact"] == 0.1
    # every field mean equal: no test (the flat feature)
    assert tool._exact_row([Fraction(1)] * 3, [Fraction(1)] * 3) is None


# The field-level rows whose p changed from 0.2.0 (the tie allowance; ChatGPT review bo,
# blocker 3) and the near-constant row of issue #678: fields of 8 (or 4, 8 and 20) cells at
# offsets of 1, 1e3 and 1e6 with a spread of 3e-12 of the level.
CHANGED_FIELD_ROWS = [
    ("d4_ties", "near_1e_12_offset_1e6_effect", "r2"),
    ("d4_ties", "near_1e_12_offset_1e6_effect", "r3"),
    ("d4_ties", "near_1e_12_offset_1e3", "r2"),
    ("near_constant", "near_1e_12", "r2"),
    ("near_constant", "near_1e_12", "r3"),
    ("omitted_outliers", "near", "r1"),
    ("omitted_outliers", "near", "r2"),
]


@pytest.mark.parametrize(("name", "feature", "repeat"), CHANGED_FIELD_ROWS)
def test_multi_observation_fields_at_their_offsets_give_the_exact_p(name, feature, repeat):
    from morphocoverage.sampling_unit import feature_ranking

    data = tool.DATASETS[name]()
    exact = tool._exact_row(
        tool._exact_field_means(data, feature, "drug", repeat),
        tool._exact_field_means(data, feature, data.control, repeat),
    )
    tests = feature_ranking(
        data.objects,
        data.fovs,
        features=[feature],
        n_permutations=tool.N_PERMUTATIONS,
        fields_independent=True,
        control={"condition": data.control},
        observation_unit="cell",
        random_state=0,
    ).tests.set_index("biological_repeat")
    assert bool(tests.loc[repeat, "p_exact"])
    assert tests.loc[repeat, "p_value"] == exact["p_allowance"] == exact["p_exact"]


def test_the_committed_exact_reference_is_the_tools_and_the_head_agrees():
    exact_path = REFERENCE / "statistics_0_2_0_exact.json"
    exact = json.loads(exact_path.read_text())
    summary = json.loads((REFERENCE / "statistics_0_2_0_comparison.json").read_text())
    head = json.loads((REFERENCE / "statistics_0_2_0_head.json").read_text())
    assert exact["tool_sha256"] == _sha256(Path(tool.__file__))
    assert summary["exact"]["sha256"] == _sha256(exact_path)
    checks, problems = tool.exact_checks(exact, head)
    assert problems == [] and checks == summary["exact"]["head"]
    assert checks["agree"] + len(checks["withheld"]) == 2 * checks["rows"]
