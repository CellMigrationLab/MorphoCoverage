"""A condition of a paired design that shares no repeat with its control: compared with it on the
observations, as an exploratory screen of its own (owner, 2026-12-23). It had no result at all."""

import numpy as np
import pandas as pd
import pytest

from morphocoverage.workflows import Setup, html_report, report
from morphocoverage.workflows._unshared_repeats import CSV, HEAD


def _tables(held: dict[str, str], shifts: dict[str, float], extra: dict | None = None):
    """``{condition: repeats}``: 4 fields of 8 cells per condition and repeat."""
    rng = np.random.default_rng(0)
    rows = [
        {"condition": c, "biological_repeat": f"r{r}", "repeat_group": f"r{r}"}
        | {"position_id": f"p{field}", "label_id": cell, **(extra or {})}
        | {"area": 20 + shifts.get(c, 0) + rng.normal(), "speed": 5 + rng.normal()}
        for c, repeats in held.items()
        for r in repeats
        for field in range(4)
        for cell in range(8)
    ]
    objects = pd.DataFrame(rows)
    return objects, objects.drop(columns=["label_id", "area", "speed"]).drop_duplicates()


def _setup(control, features=("area", "speed")) -> Setup:
    return Setup(readout="area", features=features, observation_unit="cell", control=control)


ONE = {"condition": "ctrl"}
LONE = _tables({"ctrl": "123", "A": "123", "B": "456"}, {"A": 2, "B": 3})


@pytest.fixture(scope="module")
def lone():
    return report(*LONE, _setup(ONE))


def test_the_condition_alone_is_compared_and_said_exploratory(lone):
    tests = lone.results["unshared"].tests
    assert set(tests["condition"]) == {"B"} and set(tests["control_condition"]) == {"ctrl"}
    area = tests.set_index("feature").loc["area"]
    assert area["d"] > 2 and area["q_cells"] <= 0.05 and area["evidence_level"] == "exploratory"
    assert (area["repeats"], area["control_repeats"], area["repeats_shared"]) == (3, 3, 0)
    assert tests.set_index("feature").loc["speed", "evidence_level"] == "not a candidate"
    for detail in ("short", "full"):
        said = " ".join(lone.summary(detail=detail).split())
        assert f"{HEAD}: B was imaged in no biological repeat of the control" in said
        assert "cannot be told from the effect of the condition" in said
        assert "Not tested across repeats: B" in said
        assert "repeats shared" in said and "3, 3 none" in said  # beside each p


def test_nothing_the_paired_conditions_get_moves(lone):
    """The screen has a correction family of its own: A's tests are those of a report without B,
    and the answer at a glance never rests on B."""
    objects, fovs = LONE
    kept = (objects[objects["condition"] != "B"], fovs[fovs["condition"] != "B"])
    without = report(*kept, _setup(ONE))
    pd.testing.assert_frame_equal(
        lone.results["discovery"].tests, without.results["discovery"].tests
    )
    pd.testing.assert_frame_equal(
        lone.results["contrast"].repeats, without.results["contrast"].repeats
    )
    assert without.results["unshared"] is None and HEAD not in without.summary()
    assert lone.document.statuses["conditions"] == without.document.statuses["conditions"]
    headline = lone.document.headlines["conditions"]
    assert headline.endswith("B: Not known: no repeat holds both B and its control")


def test_each_condition_is_compared_with_its_own_control():
    held = {"cA": "123", "A": "123", "cB": "123", "B": "456"}
    objects, fovs = _tables(held, {"cB": 5, "B": 5})
    found = report(objects, fovs, _setup({"condition": {"cA": ["A"], "cB": ["B"]}}))
    tests = found.results["unshared"].tests
    assert set(zip(tests["condition"], tests["control_condition"], strict=True)) == {("B", "cB")}
    assert abs(tests.set_index("feature").loc["area", "d"]) < 1  # against cA it is about 5


def test_a_control_declared_on_two_columns_and_a_single_feature():
    objects, fovs = _tables({"ctrl": "123", "A": "123", "B": "456"}, {"B": 3}, {"batch": "b1"})
    found = report(objects, fovs, _setup({"condition": "ctrl", "batch": "b1"}, ("area",)))
    tests = found.results["unshared"].tests
    assert list(tests["condition"]) == ["B"] and list(tests["control_condition"]) == ["ctrl"]
    assert tests["d"].iloc[0] > 2 and tests["q_cells"].iloc[0] == tests["p_cells"].iloc[0]


def test_an_unpaired_design_keeps_its_own_screen():
    objects, fovs = _tables({"ctrl": "123", "B": "456"}, {"B": 3})
    found = report(objects, fovs, _setup(ONE))
    assert "unshared" not in found.results and HEAD not in found.summary()


def test_the_page_shows_it_and_saves_every_row(lone, tmp_path):
    html_report(lone, *LONE, tmp_path)
    assert HEAD in (tmp_path / "report.html").read_text(encoding="utf-8")
    saved = pd.read_csv(tmp_path / "figures" / CSV)
    assert list(saved["feature"]) == ["area", "speed"]


def test_a_comparison_that_was_not_run_says_why(tmp_path):
    """A row without a test is a dash with its reason, never "not a candidate", and is not
    counted among the tests corrected together."""
    objects, fovs = LONE
    flat = objects.assign(speed=5.0)
    found = report(flat, fovs, _setup(ONE))
    tests = found.results["unshared"].tests.set_index("feature")
    assert np.isnan(tests.loc["speed", "p_cells"])
    assert tests.loc["speed", "evidence_level"] == "described only"
    said = " ".join(found.summary().split())
    reason = tests.loc["speed", "status"]
    assert f"Not tested: {reason} (B, speed)." in said
    html_report(found, flat, fovs, tmp_path)
    assert f"Not tested: {reason} (B, speed)." in (tmp_path / "report.html").read_text("utf-8")


def test_too_few_values_are_described_only_with_the_reason():
    """One value per repeat (a western blot): no d, p or q, and the reason said once."""
    objects, fovs = _tables({"ctrl": "1234", "A": "1234", "B": "5678"}, {"B": 3})
    one = ["condition", "biological_repeat"]
    found = report(objects.drop_duplicates(one), fovs.drop_duplicates(one), _setup(ONE))
    tests = found.results["unshared"].tests
    assert tests[["d", "p_cells", "q_cells"]].isna().all().all()
    assert set(tests["evidence_level"]) == {"described only"}
    said = " ".join(found.summary().split())
    assert f"{HEAD}: B was imaged" in said and "could not be compared with it" in said
    assert "Not tested: too few values for the exploratory test" in said
