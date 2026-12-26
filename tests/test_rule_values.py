"""A group's rule applied to the values it was fitted on: the share shown, and the code that labels
the cells, are the group's own when the values were divided by their control's mean."""

from __future__ import annotations

import html
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from morphocoverage import workflows
from morphocoverage.workflows import LiveFolder, Setup, report, write_fov
from morphocoverage.workflows._html_next import populations_next
from morphocoverage.workflows._html_plan import _group_goals
from morphocoverage.workflows._shared import check_workflow_inputs

ONE = {"control": {"condition": "ctrlA"}}
OWN = {"control": {"condition": {"ctrlA": {"dA": "drugA"}, "ctrlB": {"dB": "drugB"}}}}
# What a report is asked, whether its rules read divided values, and a control left out.
CASES = {
    "raw": (ONE, False, None),
    "declared": ({**ONE, "normalize": "control_mean"}, True, None),
    "own controls": (OWN, True, None),
    "a repeat without its control": (OWN, True, ("ctrlB", "r3")),
}


def _cells(left_out: tuple[str, str] | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Made-up cells, 3 of 30 of a known group (long and wide) in 6 of 10 fields of every
    condition and repeat: 6% of the cells, 60% of the fields; the group, apart."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "condition": condition,
            "biological_repeat": repeat,
            "repeat_group": repeat,
            "image_file": f"{condition}_{repeat}_{field}.tif",
            "length": rng.normal(40 if cell < 3 and field < 6 else 10, 1),
            "width": rng.normal(20 if cell < 3 and field < 6 else 5, 0.5),
            "round": rng.normal(6, 0.4),
            "spread": rng.normal(8, 0.6),
        }
        for repeat in ("r1", "r2", "r3")
        for condition in ("ctrlA", "drugA", "ctrlB", "drugB")
        for field in range(10)
        for cell in range(30)
    ]
    objects = pd.DataFrame(rows)
    if left_out is not None:
        gone = (objects["condition"] == left_out[0]) & (objects["biological_repeat"] == left_out[1])
        objects = objects[~gone].reset_index(drop=True)
    keys = ["condition", "biological_repeat", "repeat_group", "image_file"]
    return objects, objects[keys].drop_duplicates(ignore_index=True), objects["length"] > 25


@pytest.fixture(scope="module", params=list(CASES))
def made(request):
    given, divided, left_out = CASES[request.param]
    objects, fovs, group = _cells(left_out)
    setup = Setup(
        readout="length",
        features=("length", "width", "round", "spread"),
        observation_unit="cell",
        **given,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup)
    known = pd.Series(True, index=objects.index)
    if left_out is not None:  # drugB has no control in that repeat
        known = ~((objects["condition"] == "drugB") & (objects["biological_repeat"] == left_out[1]))
    return result, objects, fovs, group, known, divided


def _live_code(page: str) -> tuple[str, str]:
    """The page's live code: what makes the session, and what labels one field (uncommented)."""
    code = html.unescape(re.search(r"<pre><code>(.*?)</code></pre>", page, re.DOTALL).group(1))
    session, rest = code.split("# On the acquisition computer")
    shown = [line for line in rest.splitlines()[1:] if line.startswith("#")]
    return session, "\n".join(
        line.removeprefix("#   ") for line in shown if "write_fov" not in line
    )


def _run(markup: str, given: tuple, name: str, monkeypatch) -> tuple[pd.DataFrame, Setup]:
    """The table and the setup that the page's code hands to ``name``, run as a user would."""
    result, objects, fovs = given
    seen = {}

    def fake(objects, fovs, setup, **_):
        check_workflow_inputs(objects, fovs, setup)
        seen.update(objects=objects, setup=setup)
        return result

    monkeypatch.setattr(workflows, name, fake)
    code = html.unescape(re.search(r"<pre><code>(.*?)</code></pre>", markup, re.DOTALL).group(1))
    code = code.replace("print(plan.summary())", "")
    exec(code, {"result": result, "objects": objects.copy(), "fovs": fovs})  # noqa: S102
    return seen["objects"], seen["setup"]


@pytest.mark.parametrize("name", ["report", "optimise"])
def test_the_share_and_the_code_shown_are_the_groups_own(made, name, monkeypatch) -> None:
    result, objects, fovs, group, known, _ = made
    markup = (
        populations_next(result, fovs, objects)
        if name == "report"
        else _group_goals(result, objects, fovs, [2, 4])[0][0][1]
    )
    labelled, setup = _run(markup, (result, objects, fovs), name, monkeypatch)
    label = labelled[setup.rare_label]
    assert label.notna().equals(known)  # no control: unknown, never "not in the group"
    assert (label[known].astype(bool) == group[known]).all()
    assert setup.rare.object_prevalence == pytest.approx(0.06, abs=1e-4)
    if name == "optimise":
        assert setup.rare.fov_incidence == pytest.approx(0.6, abs=1e-4)


def test_the_code_reads_the_values_as_given_unless_they_were_divided(made) -> None:
    result, objects, fovs, *_, divided = made
    pages = [populations_next(result, fovs, objects)]
    pages += [panel for part in _group_goals(result, objects, fovs, [2, 4]) for _, panel in part]
    assert len(pages) == 3
    for page in map(html.unescape, pages):
        assert ("divided by the mean of its control" in page or "control_objects" in page) == (
            divided
        )
    assert ("so image the control first" in html.unescape(pages[2])) == divided


def test_the_live_code_labels_a_field_as_the_rule_was_fitted(made) -> None:
    result, objects, fovs, group, *_ = made
    _, code = _live_code(_group_goals(result, objects, fovs, [2, 4])[1][0][1])
    field = objects[objects["image_file"] == "drugA_r1_0.tif"].copy()
    control = objects[(objects["condition"] == "ctrlA") & (objects["biological_repeat"] == "r1")]
    exec(code, {"field_objects": field, "control_objects": control})  # noqa: S102
    assert (field.iloc[:, -1].astype(bool) == group[field.index]).all()


@pytest.mark.parametrize("made", ["own controls", "a repeat without its control"], indirect=True)
def test_live_gives_no_answer_where_the_control_is_not_there_yet(made, tmp_path) -> None:
    """Drug B's fields, imaged before their control or in a repeat without one: their cells are
    unknown, so its well is never said to hold none; the wells with a control are answered."""
    result, objects, fovs, group, *_ = made
    session_code, label_code = _live_code(_group_goals(result, objects, fovs, [2, 4])[1][0][1])
    names: dict = {"result": result}
    exec(session_code, names)  # noqa: S102
    keys = ["condition", "biological_repeat", "image_file"]
    order = [("drugB", None), ("ctrlB", "ctrlB"), ("ctrlA", "ctrlA"), ("drugA", "ctrlA")]
    of_repeat = objects[objects["biological_repeat"] == "r3"]
    for condition, control in order:
        controls = of_repeat[of_repeat["condition"] == control]  # none yet: an empty table
        cells = of_repeat[of_repeat["condition"] == condition]
        for image, field in cells.groupby("image_file", sort=False):
            given = {"field_objects": field.copy(), "control_objects": controls}
            exec(label_code, given)  # noqa: S102
            label = given["field_objects"].iloc[:, -1]
            if control is None:
                assert label.isna().all()
            else:
                assert (label.astype(bool) == group[field.index]).all()
            metadata = dict(zip(keys, (condition, "r3", image), strict=True))
            write_fov(
                tmp_path, given["field_objects"].drop(columns=[*keys, "repeat_group"]), metadata
            )
    updates = LiveFolder(tmp_path, names["session"]).poll()
    assert len(updates) == of_repeat["image_file"].nunique()
    said = {}
    for update in updates:
        (one,) = update.results
        said.setdefault(update.fov_metadata["condition"], []).append(one.rule_decision)
    assert set(said.pop("drugB")) == {None}
    assert said and all(answers[-1] == "stop" for answers in said.values())


def _reported(objects: pd.DataFrame) -> tuple:
    objects = objects.reset_index(drop=True)
    fovs = objects[["condition", "biological_repeat", "repeat_group", "image_file"]]
    fovs = fovs.drop_duplicates(ignore_index=True)
    features = ("length", "width", "round", "spread")
    setup = Setup(readout="length", features=features, observation_unit="cell", **ONE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(objects, fovs, setup), objects, fovs


def _field(objects: pd.DataFrame) -> pd.Series:
    """The fields' numbers: those below 6 hold the group."""
    return objects["image_file"].str.extract(r"_(\d+)\.tif")[0].astype(int)


@pytest.mark.parametrize("absent", [False, True])
def test_a_group_in_every_field_gets_a_reason_and_no_code(absent) -> None:
    """A ``RareTarget`` needs a share of fields below 1: no code that stops with an error."""
    objects, _, _ = _cells(None)
    holds = _field(objects) < 6
    unseen = absent & (objects["condition"] == "drugB")  # drug B never shows it
    result, objects, fovs = _reported(objects[holds != unseen])
    plans = [html.unescape(p) for part in _group_goals(result, objects, fovs, [2]) for _, p in part]
    assert len(plans) == 2
    for page in plans:
        assert "Nothing to plan for" in page and "<code>" not in page
        assert ("that shows it holds it (not seen in drugB" in page) == absent


def test_the_optimise_code_of_a_group_in_nearly_every_field_runs() -> None:
    """The printed code as it is, with the real ``optimise``: 6 of 7 fields hold the group."""
    objects, _, _ = _cells(None)
    result, objects, fovs = _reported(objects[_field(objects) < 7])
    page = _group_goals(result, objects, fovs, [2, 4])[0][0][1]
    code = html.unescape(re.search(r"<pre><code>(.*?)</code></pre>", page, re.DOTALL).group(1))
    names = {"result": result, "objects": objects, "fovs": fovs, "__name__": "__main__"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(code, names)  # noqa: S102
    assert names["target"].fov_incidence == pytest.approx(6 / 7, abs=1e-4)
    assert names["plan"].setup.rare == names["target"]
