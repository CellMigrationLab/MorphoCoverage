"""Blots on several gels: a condition that never shares a gel with its control is shown, warned of
and never called reproducible; in some repeats only, it is warned of (owner, 29 December 2026)."""

import re

import numpy as np
import pandas as pd
import pytest

from morphocoverage import check_table
from morphocoverage._gels import APART_COLUMN, APART_MARK, apart, apart_in, lanes_assumed
from morphocoverage._single_values import averaged_readings
from morphocoverage.plots_pairwise import paired_square, pairwise_contrasts
from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.sampling_unit.repeats_verdict import CONFIRMED, GELS_APART, across_frame
from morphocoverage.workflows import Setup, html_report, report
from morphocoverage.workflows.answers.conditions import LANES_ASSUME

CONTROL = {"condition": "control"}
# The gel of drugB was only exposed about 2.2 times longer: the drug does nothing.
VALUES = {
    "control": (17884, 19286, 12551),
    "drugA": (35368, 39960, 25104),
    "drugB": (37378, 44126, 28164),
}


def _blot(gels: dict | None = None, **renamed) -> pd.DataFrame:
    """Three repeats of three conditions; ``gels``: the gel of each condition in each repeat."""
    rows = [
        {
            "condition": condition,
            "biological_repeat": f"rep{i + 1}",
            "repeat_group": f"rep{i + 1}",
            **({} if gels is None else {"gel": gels.get(condition, "111")[i]}),
            "band": float(value),
        }
        for condition, values in VALUES.items()
        for i, value in enumerate(values)
    ]
    return pd.DataFrame(rows).rename(columns=renamed)


def _setup(**given) -> Setup:
    asked = {"readout": "band", "control": CONTROL, "observation_unit": "blot", "n_jobs": 1}
    return Setup(**{**asked, **given})


def _answers(found) -> pd.DataFrame:
    return found.results["answers"].table.set_index("condition")


@pytest.fixture(scope="module")
def reports():
    """The report without the column, with one gel for all, with drugB on its own gel in every
    repeat and in one of them. The gels have the same numbers in every repeat."""
    tables = {
        "none": _blot(),
        "shared": _blot({}),
        "never": _blot({"drugB": "222"}),
        "some": _blot({"drugB": "121"}),
    }
    return {name: report(table, None, _setup()) for name, table in tables.items()}


def test_without_a_shared_gel_nothing_is_reproducible_and_every_number_stays(reports):
    before, after = _answers(reports["none"]), _answers(reports["never"])
    assert before.loc["drugB", "result"] == rules.REPRODUCIBLE  # the fault
    row = after.loc["drugB"]
    assert (row["compared"], row["result"], row["advice"]) == (
        rules.NO_GEL,
        rules.NOT_KNOWN,
        rules.SAME_GEL,
    )
    assert row[["p", "change", "same_way"]].equals(before.loc["drugB", ["p", "change", "same_way"]])
    pd.testing.assert_series_equal(after.loc["drugA"], before.loc["drugA"])
    verdicts = across_frame(reports["never"].discovery).set_index("condition")["verdict"]
    assert verdicts.to_dict() == {"drugA": CONFIRMED, "drugB": GELS_APART}
    tests = reports["never"].discovery.tests.set_index("condition")
    assert tests["confirmed"].to_dict() == {"drugA": True, "drugB": False}
    assert "no shared gel" in tests.loc["drugB", "evidence_note"]


def test_the_warning_names_the_condition_and_the_repeats(reports):
    said = {
        name: [p.title for p in found.results["overview"].warnings]
        for name, found in reports.items()
    }
    title = "No gel holds both the condition and its control: drugB in"
    assert said == {
        "none": [],
        "shared": [],
        "never": [f"{title} every repeat."],
        "some": [f"{title} rep2."],
    }


@pytest.mark.parametrize("name", ["shared", "some"])
def test_a_shared_gel_in_some_repeat_gives_the_answers_without_the_column(reports, name):
    found, without = reports[name], reports["none"]
    pd.testing.assert_frame_equal(_answers(found), _answers(without))
    pd.testing.assert_frame_equal(found.discovery.tests, without.discovery.tests)
    pd.testing.assert_frame_equal(across_frame(found.discovery), across_frame(without.discovery))
    assert apart_in(found.results["contrast"].settings) == {}


def test_the_repeats_without_a_shared_gel_are_named_beside_the_answer(reports, tmp_path):
    said = "In repeat rep2, no gel holds both drugB and its control, so the difference there can"
    for name, found in reports.items():
        assert (said in " ".join(found.summary().split())) == (name == "some")
    table = _blot({"drugB": "121"})
    page = html_report(reports["some"], table, None, tmp_path).read_text(encoding="utf-8")
    assert page.count(said) == 1 and APART_MARK not in page
    assert re.search(r'<td class="[^"]+">[^/]*<strong>Reproducible', page)


@pytest.mark.parametrize("detail", ["short", "full"])
def test_no_line_calls_the_condition_reproducible(reports, detail):
    text = " ".join(reports["never"].summary(detail=detail).split())
    assert "no gel holds both drugB and its control" in text
    assert "drugB — not known: no gel shared with the control" in text
    assert not re.search(r"drugB[ :—]+(1 of 1|reproducible)|for drugB|drugB ×", text)


def test_the_lanes_are_assumed_without_the_column_only(reports):
    settings = {name: found.results["contrast"].settings for name, found in reports.items()}
    assert [name for name in settings if lanes_assumed(settings[name])] == ["none"]


def test_the_page_has_no_green_mark_and_says_what_is_assumed(tmp_path):
    for name, gels in (("never", {"drugA": "222", "drugB": "222"}), ("none", None)):
        table = _blot(gels)
        page = html_report(report(table, None, _setup()), table, None, tmp_path / name)
        text = page.read_text(encoding="utf-8")
        assert (LANES_ASSUME in text) == (gels is None)
        green = re.search(r'<td class="[^"]+">[^/]*<strong>Reproducible', text)
        assert (green is None) == (gels is not None)
        assert (APART_MARK in text) == (gels is not None)


def test_a_pair_without_a_shared_gel_keeps_its_p_without_a_colour():
    table = _blot({"drugB": "222"}).assign(position_id=[f"row {i + 1}" for i in range(9)])
    fovs = table[["condition", "biological_repeat", "repeat_group", "position_id"]]
    pairs = pairwise_contrasts(table, fovs, feature="band", observation_unit="blot")
    squares = {(p.first, p.second): paired_square(p) for p in pairs.itertuples()}
    value, text, why = squares["control", "drugB"]
    assert np.isnan(value) and text == f"0.0012{APART_MARK}" and "no gel holds both" in why
    assert squares["control", "drugA"][0] <= 0.05
    # The two drugs are on different gels too.
    assert pairs.set_index(["first", "second"])[APART_COLUMN]["drugA", "drugB"]
    cells = pairwise_contrasts(table, fovs, feature="band", observation_unit="cell")
    assert APART_COLUMN not in cells


def test_the_rule_reads_the_gels_within_a_repeat():
    # Gel 1 of rep1 is not gel 1 of rep2: the control is on gel 1 and 2, the drug on 2 and 1.
    table = _blot({"control": "121", "drugA": "121", "drugB": "212"})
    found = apart(table, "blot", CONTROL)
    assert {name: (one.repeats, one.held) for name, one in found.items()} == {
        "drugB": (["rep1", "rep2", "rep3"], 3)
    }
    assert apart(table, "cell", CONTROL) == {}  # of cells, "gel" can mean something else
    assert set(apart(table, "blot", CONTROL, repeat_col=None)) == set()  # donors: whole table
    table.loc[table["condition"].eq("drugA") & table["biological_repeat"].eq("rep3"), "gel"] = ""
    assert apart(table, "blot", CONTROL)["drugA"].repeats == ["rep3"]  # not known: not shared


def test_several_controls_are_each_looked_for_on_the_gel_of_their_condition():
    table = _blot({"control": "111", "drugA": "222", "drugB": "222"})
    control = {"condition": {"control": ["drugB"], "drugA": []}}
    found = report(table, None, _setup(control={"condition": {"control": ["drugB"]}}))
    row = found.results["answers"].table.iloc[0]
    assert (row["compared"], row["result"]) == (rules.NO_GEL, rules.NOT_KNOWN)
    control = {"condition": {"drugA": ["drugB"], "control": ["drugC"]}}
    more = table[table["condition"].eq("control")].assign(condition="drugC", band=[9e4, 8e4, 7e4])
    table = pd.concat([table, more], ignore_index=True)
    found = report(table, None, _setup(control=control))
    assert found.results["answers"].table["compared"].eq(rules.COMPARED).all()


def test_different_donors_without_a_shared_gel_are_not_called_different():
    table = _blot({"drugA": "111", "drugB": "222"})
    donors = table["condition"] + table["biological_repeat"]
    table = table.assign(biological_repeat=donors, repeat_group=donors)
    found = report(table, None, _setup(design="unpaired"))
    answers = _answers(found)
    assert answers["compared"].to_dict() == {"drugA": rules.DONORS, "drugB": rules.NO_GEL}
    assert answers["result"].to_dict() == {
        "drugA": rules.REPRODUCIBLE,
        "drugB": rules.NOT_KNOWN,
    }


def test_the_mean_of_readings_keeps_the_gel_of_each():
    twice = pd.concat(
        [_blot({"drugB": "222"}), _blot({"control": "222", "drugA": "222", "drugB": "222"})],
        ignore_index=True,
    )
    twice["gel"] = twice["gel"].astype(int)
    twice["technical_repeat"] = np.repeat([1, 2], 9)
    mean = averaged_readings(twice, "blot")
    assert mean.groupby("condition")["gel"].unique().map(list).to_dict() == {
        "control": ["1 + 2"],
        "drugA": ["1 + 2"],
        "drugB": ["2"],
    }
    assert apart(mean, "blot", CONTROL) == {}  # drugB meets the control on gel 2


def test_the_check_reads_the_column_of_blots_only(tmp_path):
    settings = {
        "entry": {
            "aim": "population",
            "features": ["band"],
            "readout": "band",
            "control": CONTROL,
            "observation_unit": "blot",
        }
    }
    path = tmp_path / "t.csv"
    _blot({"drugB": "222"}).to_csv(path, index=False)
    check = check_table(path, settings)
    assert [p.code for p in check.warnings] == ["no_shared_gel"]
    assert any(said.startswith("'gel' names the gel of each blot") for said in check.understood)
    assert not any("not used" in said for said in check.understood)
    settings["entry"]["observation_unit"] = "cell"
    check = check_table(path, settings)
    assert "no_shared_gel" not in [p.code for p in check.warnings]
    assert "Columns that are not used: gel." in check.understood


def test_two_proteins_in_one_column_are_warned_of_and_still_averaged():
    both = [
        _blot().assign(protein=p, band=v * _blot()["band"]) for p, v in (("pERK", 1), ("GAPDH", 3))
    ]
    table = pd.concat(both, ignore_index=True)
    numbered = table.assign(technical_repeat=np.repeat([1, 2], 9))
    for given in (table, numbered):
        found = report(given, None, _setup())
        warned = {p.code: p.title for p in found.results["overview"].warnings}
        title = "Several proteins in one column of values: GAPDH and pERK."
        assert warned == {"several_proteins": title}
        change = found.results["contrast"].repeats.set_index("condition")["mean_difference"]
        assert change["drugB"] == pytest.approx(2 * 59947 / 3)  # the mean of both proteins
    one = numbered.assign(protein="pERK")
    assert report(one, None, _setup()).results["overview"].warnings == ()


def test_saturated_bands_are_named_and_keep_their_values(reports):
    table = _blot().assign(saturated="no")
    table.loc[[3, 8], "saturated"] = "yes"
    found = report(table, None, _setup())
    warned = {p.code: p.title for p in found.results["overview"].warnings}
    assert warned == {"bands_saturated": "Marked as saturated: drugA in rep1 and drugB in rep3."}
    pd.testing.assert_frame_equal(_answers(found), _answers(reports["none"]))
    for marks in ("no", "3 of 5"):  # none marked; not a true/false column
        table["saturated"] = marks
        assert report(table, None, _setup()).results["overview"].warnings == ()
