"""One pairing for the data check, the report and the page; no guessed repeat or condition.

The counterexamples of two reviews of the pairing (ChatGPT bx, on the check that pairs repeats as
the run does, and by, on conditions named by their ID on unpaired tables), each built as the
review describes it:

- a lean observation table (the condition in the FOV table alone) is paired through its field,
  by the check and by the report alike (bx B1);
- repeat groups or condition IDs carried by the observations alone must name every folder of
  the FOV table, a field acquired without observations included: its ID is never read from its
  folder label (bx B2, by B4);
- the control is looked for in every repeat *group*, and the entry on a feature output refuses
  repeats it cannot pair as the entry on a table does (bx B3);
- a ``repeat_group`` or ``condition_id`` that is not one label is refused by the pairing itself,
  so the report says why instead of raising (bx B4);
- the page's maps, their legend, their data and the separation under them read the paired
  tables (bx B5, by B1);
- condition IDs that cannot be read are an error of the check without a control too (by B2);
- an embedding-only report records the pairing it could not make (by B3);
- a control that is no condition is refused, never dropped with the pairing (by B5).
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers_embedding import KEY, _cells
from _helpers_entry import SET, certain_identity, feature_output, write_manifest
from _helpers_entry import SETTINGS as OUTPUT_SETTINGS
from _helpers_table import TABLE_READ, TABLE_RUN, fiber_table

from morphocoverage import _condition_ids as ci
from morphocoverage import _repeat_groups as rg
from morphocoverage import check_tables, described
from morphocoverage.workflows import Setup, entry, optimise, report, scan_design
from morphocoverage.workflows._html_maps import embeddings
from morphocoverage.workflows.table_input import check_table

FEATURES = ("a", "b", "e")
CONTROL = {"condition": "ctrl"}
# The folder ``rep1`` is repeat group G1 of the control and G2 of the drug, and ``rep2`` the
# other way round: every group holds the control, every folder one group, every field one key.
SWAPPED = {
    ("CTRL", "rep1"): "G1",
    ("CTRL", "rep2"): "G2",
    ("DrugA", "rep1"): "G2",
    ("DrugA", "rep2"): "G1",
}
IDS = {"CTRL": "ctrl", "DrugA": "drug_a"}
BATCH = {"G1": 0.0, "G2": 5.0}  # a batch a pairing by folder label cannot miss


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    """The installed code's identity, certain (the suite runs from the source tree)."""
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _design(groups=None, ids=None, seed: int = 0):
    """The observations and the FOV table of ``groups`` (``(folder, repeat folder) -> repeat
    group``), four fields of eight cells each; ``ids`` names each condition folder."""
    rng = np.random.default_rng(seed)
    groups = SWAPPED if groups is None else groups
    ids = IDS if ids is None else ids
    fovs, rows = [], []
    for (condition, repeat), group in groups.items():
        for field in range(4):
            key = {
                "position_id": f"{condition}-{repeat}-{field}",
                "condition": condition,
                "biological_repeat": repeat,
            }
            fovs.append({**key, "condition_id": ids[condition], "repeat_group": group})
            shift = BATCH.get(group, 0.0) + (condition == "DrugA")
            for _ in range(8):
                values = {"a": rng.normal(1 + shift), "b": rng.normal(3 + shift)}
                rows.append({**key, **values, "e": rng.normal(2)})
    return pd.DataFrame(rows), pd.DataFrame(fovs)


def _setup(**fields) -> Setup:
    return Setup(readout="a", features=FEATURES, observation_unit="cell", **fields)


def _report(objects, fovs, setup):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(objects, fovs, setup)


def _checked(objects, fovs, **arguments):
    return check_tables(
        objects, fovs, feature_cols=list(FEATURES), observation_unit="cell", **arguments
    )


def _codes(check) -> list[str]:
    return [p.title for p in check.errors]


# --- bx B1: check and run pair one representation of a lean observation table ----------------


@pytest.mark.parametrize("left_out", ["condition", "biological_repeat"])
def test_a_lean_observation_table_is_paired_as_the_check_paired_it(left_out):
    """The observations leave ``left_out`` to the FOV table; each field's position names it.
    The check passed and the report then said "not compared (repeat_group_split)": it paired
    the table before its condition was attached."""
    objects, fovs = _design()
    lean = objects.drop(columns=left_out)
    assert _checked(lean, fovs, control=CONTROL).ok
    result, full = (
        _report(lean, fovs, _setup(control=CONTROL)),
        _report(objects, fovs, _setup(control=CONTROL)),
    )
    assert not result.not_assessed.get("conditions", "").startswith("not compared")
    table = result.results["contrast"].table
    assert sorted(table["biological_repeat"]) == ["G1", "G2"]
    assert set(table["folder"]) == {"DrugA/rep1", "DrugA/rep2"}
    # The numbers of the table that names every column itself: no batch was mixed in.
    pd.testing.assert_frame_equal(table, full.results["contrast"].table)
    assert (table["mean"] - table["control_mean"]).to_numpy() == pytest.approx(1, abs=0.6)


def test_the_planning_workflow_pairs_a_lean_table_as_the_check_paired_it():
    """``optimise`` refuses what it cannot pair: it refused the lean table the check accepted
    (``repeat_group_split``), so the acquisition advice was lost on an accepted table."""
    objects, fovs = _design()
    lean = objects.drop(columns="condition")
    setup = _setup(control=CONTROL, normalize="control_mean")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = optimise(lean, fovs, setup, fov_counts=[2], reservoir_fraction=0.5)
        full = optimise(objects, fovs, setup, fov_counts=[2], reservoir_fraction=0.5)
    assert plan.summary(detail="full") == full.summary(detail="full")


def test_a_lean_table_is_paired_through_its_field_never_by_its_repeat_label():
    objects, fovs = _design()
    lean = objects.drop(columns="condition")
    paired, working, *_ = rg.paired_tables(lean, fovs, field=("position_id", None))
    expected = [SWAPPED[key] for key in zip(objects["condition"], objects["biological_repeat"])]
    assert paired["biological_repeat"].tolist() == expected
    assert paired["condition"].tolist() == [IDS[c] for c in objects["condition"]]
    assert paired.index.equals(lean.index) and "condition" not in lean.columns  # a working copy
    assert set(working["biological_repeat"]) == {"G1", "G2"}


def test_a_field_name_reused_across_conditions_is_refused_by_check_and_by_run():
    """Truly ambiguous: the position does not name one condition, and nothing is guessed."""
    objects, fovs = _design()
    for table in (objects, fovs):
        table["position_id"] = table["position_id"].str.split("-").str[-1]
    lean = objects.drop(columns="condition")
    assert not _checked(lean, fovs, control=CONTROL).ok
    with pytest.raises(ValueError, match="condition"):
        _report(lean, fovs, _setup(control=CONTROL))


# --- bx B2 and by B4: an ID carried by the observations alone names every acquired folder -----


def _with_empty_field(folder: dict[str, str]):
    """The design with one more acquired field, without observations, in ``folder``; the
    observations alone carry ``repeat_group`` and ``condition_id``."""
    objects, fovs = _design({("CTRL", "rep1"): "G1", ("DrugA", "experiment_23"): "G1"})
    carried = fovs[["position_id", "condition_id", "repeat_group"]]
    objects = objects.merge(carried, on="position_id")
    empty = {"position_id": "empty-0", **folder}
    fovs = pd.concat([fovs.drop(columns=["condition_id", "repeat_group"]), pd.DataFrame([empty])])
    return objects, fovs.reset_index(drop=True)


def test_an_empty_field_of_a_folder_the_observations_name_takes_its_folders_group():
    objects, fovs = _with_empty_field({"condition": "DrugA", "biological_repeat": "experiment_23"})
    working = rg.paired_tables(objects, fovs)[1]
    empty = working.loc[working["position_id"] == "empty-0"].iloc[0]
    assert (empty["condition"], empty["biological_repeat"]) == ("drug_a", "G1")
    assert _checked(objects, fovs, control=CONTROL).ok


def test_an_empty_field_of_an_unnamed_folder_never_takes_its_label_as_its_repeat_group():
    """The folder ``DrugA/G1`` holds no observation: its repeat group is unknown, and its
    label ``G1`` put it in the control's repeat group by coincidence."""
    objects, fovs = _with_empty_field({"condition": "DrugA", "biological_repeat": "G1"})
    with pytest.raises(rg.PairingRefused) as refused:
        rg.paired_tables(objects, fovs)
    assert refused.value.code == rg.INCOMPLETE and "'G1'" in str(refused.value)
    # Unpaired, the check warns and the report screens (owner decision 68): the label is
    # still never read as the group (``test_unpaired_screen``).
    check = _checked(objects, fovs, control=CONTROL)
    title = "The biological repeats cannot be paired to their control (repeat_group_incomplete)"
    assert check.ok and [p.title for p in check.warnings if "paired" in p.title] == [
        f"{title}: only the exploratory screen can run."
    ]
    result = _report(objects, fovs, _setup(control=CONTROL))
    assert result.not_assessed["unit"].startswith("not compared (repeat_group_incomplete)")


def test_an_empty_field_of_an_unnamed_condition_never_takes_its_label_as_its_id():
    """The acquired-empty folder ``drug_a`` is not the condition ``DrugA`` (ID ``drug_a``):
    left under its label, the two were one condition."""
    objects, fovs = _with_empty_field({"condition": "drug_a", "biological_repeat": "rep1"})
    with pytest.raises(rg.PairingRefused) as refused:
        rg.paired_tables(objects, fovs, repeats=False)
    assert refused.value.code == rg.ID_INCOMPLETE and "'drug_a'" in str(refused.value)
    check = _checked(objects, fovs)  # without a control too
    assert _codes(check) == ["The condition IDs cannot be read (condition_id_incomplete)."]
    with pytest.raises(rg.PairingRefused, match="condition_id"):
        _report(objects, fovs, _setup())


# --- bx B3: the control is looked for in each repeat group, on both input forms ----------------


def test_the_control_is_looked_for_in_each_repeat_group_never_in_each_folder():
    """``DrugA/experiment_23`` is the repeat group of ``CTRL/rep1``: it has its control."""
    objects, fovs = _design({("CTRL", "rep1"): "G1", ("DrugA", "experiment_23"): "G1"})
    check = _checked(objects, fovs, control=CONTROL)
    assert check.ok and not [p for p in check.warnings if "control" in p.title]


def test_a_repeat_group_without_its_control_is_named_whatever_its_folder():
    """Both folders are called ``rep1``, in two repeat groups: G2 has no control."""
    objects, fovs = _design({("CTRL", "rep1"): "G1", ("DrugA", "rep1"): "G2"})
    (warning,) = [
        p for p in _checked(objects, fovs, control=CONTROL).warnings if "control" in p.title
    ]
    # No repeat group holds both: the design pairs nothing (an unpaired design).
    assert warning.title == (
        "The design pairs nothing (W_REFERENCE_UNPAIRED): no repeat holds both a condition "
        "and its control, and 1 repeat has no control field; only the exploratory screen can run."
    )
    assert "leave them out" not in warning.fix
    assert "'G2'" in warning.where and "G2: DrugA/rep1" in warning.where


def _undescribed_output(root: Path) -> Path:
    """A feature output without an experiment description and without ``repeat_group``."""
    source = feature_output(root)
    export = source / "coverage" / SET
    record = json.loads((export / "coverage.json").read_text(encoding="utf-8"))
    del record["experiment"]
    (export / "coverage.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    fovs = pd.read_csv(export / "fovs.csv", dtype=str)
    fovs.drop(columns="repeat_group").to_csv(export / "fovs.csv", index=False)
    write_manifest(source)
    return source


def test_a_feature_output_whose_repeats_cannot_be_paired_is_read_with_its_control(tmp_path):
    """With the control of the settings, ``check`` said ok and ``run`` wrote a report that
    compared nothing: the scan was not told the control (bx B3). Both read it now, and the
    run screens the conditions against it (owner decision 68, which amends 59;
    ``test_unpaired_screen``)."""
    source = _undescribed_output(tmp_path)
    common = {**OUTPUT_SETTINGS["entry"], "control": {"condition": "CTRL"}}
    entry.run_folder(source, settings={"entry": common}, check=True)  # accepted, as by run
    assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]  # nothing written
    output = entry.run_folder(source, settings={"entry": common}).output
    text = (output / "report_full.txt").read_text(encoding="utf-8")
    assert "Exploratory screen only (repeat_group_absent)" in text and "against CTRL" in text


def test_the_entry_refuses_what_the_effective_setup_cannot_read():
    """The preflight reads the Setup the run will read, whatever gave its control: repeats
    that cannot be paired are screened, not refused (decision 68); a declaration to correct
    is raised as the report raises it."""
    objects, fovs = _design()
    scan = scan_design(objects, fovs.drop(columns="repeat_group"), feature_cols=FEATURES)
    entry.refuse_unreadable(scan, _setup(control=CONTROL), "tables")  # screened, not refused
    entry.refuse_unreadable(scan, _setup(), "tables")  # no control: nothing to pair (T10)
    with pytest.raises(rg.PairingRefused) as refused:
        entry.refuse_unreadable(scan, _setup(control={"condition": "absent"}), "tables")
    assert refused.value.code == rg.NOT_FOUND


# --- bx B4: a canonical ID that is not one label is refused by the pairing ---------------------


@pytest.mark.parametrize("value", [["G1"], ("G1", ["x"])], ids=["list", "tuple holding a list"])
def test_a_repeat_group_that_is_not_a_label_is_refused_by_the_pairing_itself(value):
    objects, fovs = _design()
    fovs["repeat_group"] = [value] * len(fovs)
    with pytest.raises(rg.PairingRefused) as refused:
        rg.paired_tables(objects, fovs)
    assert refused.value.code == rg.INVALID
    for control in (CONTROL, None):  # the check never raises, with a control or without
        check = _checked(objects, fovs, control=control)
        assert _codes(check) == ["The repeat groups cannot be read (repeat_group_invalid)."]
    for setup in (_setup(control=CONTROL), _setup()):  # coded, never a pandas TypeError
        with pytest.raises(rg.PairingRefused) as refused:
            _report(objects, fovs, setup)
        assert refused.value.code == rg.INVALID


def test_a_condition_id_that_is_not_a_label_is_refused_by_name():
    objects, fovs = _design()
    fovs["condition_id"] = [[value] for value in fovs["condition_id"]]
    with pytest.raises(rg.PairingRefused) as refused:
        rg.named_by_id(objects, fovs)
    assert refused.value.code == ci.ID_INVALID
    assert _codes(_checked(objects, fovs)) == [
        "The condition IDs cannot be read (condition_id_invalid)."
    ]


# --- bx B5 and by B1: the page's maps read the paired tables ----------------------------------


def _map_data(result, objects, fovs, folder):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        markup = "".join(embeddings(result, objects, fovs, folder)()[:3])
    data = json.loads(re.search(r'id="embedding-data">(.*?)</script>', markup).group(1))
    return markup, data, pd.read_csv(folder / "embedding_raw.csv")


def test_the_maps_name_and_pair_what_the_report_does(tmp_path):
    """The legend and the points named ``CTRL`` and ``DrugA`` and the repeats ``rep1`` and
    ``rep2`` under a report of ``ctrl`` and ``drug_a`` in ``G1`` and ``G2``."""
    objects, fovs = _design()
    result = _report(objects, fovs, _setup(control=CONTROL))
    _, data, points = _map_data(result, objects, fovs, tmp_path)
    assert data["conditions"] == ["ctrl", "drug_a"]
    named = points[["condition", "biological_repeat", "folder"]].drop_duplicates()
    assert sorted(map(tuple, named.to_numpy())) == [
        ("ctrl", "G1", "CTRL/rep1"),
        ("ctrl", "G2", "CTRL/rep2"),
        ("drug_a", "G1", "DrugA/rep2"),
        ("drug_a", "G2", "DrugA/rep1"),
    ]
    # The separation under the maps is the report's own: per repeat group.
    written = pd.read_csv(tmp_path / "separation.csv")
    pd.testing.assert_frame_equal(written, result.results["separation"].table, check_dtype=False)
    assert set(written.loc[written["score"] == "condition", "group"]) == {"G1", "G2"}
    # Within a repeat group the batch is gone; by folder label it separated the conditions.
    assert written.loc[written["score"] == "condition", "share"].max() < 0.7


def test_the_maps_name_the_conditions_by_their_ids_without_repeat_groups(tmp_path):
    """Decision 60's tables (``condition_id`` without ``repeat_group``, no control)."""
    objects, fovs = _design()
    fovs = fovs.drop(columns="repeat_group")
    result = _report(objects, fovs, _setup())
    assert set(result.results["variability"].groups["condition"]) == {"ctrl", "drug_a"}
    markup, data, points = _map_data(result, objects, fovs, tmp_path)
    assert data["conditions"] == ["ctrl", "drug_a"]
    assert set(points["condition"]) == {"ctrl", "drug_a"}
    assert set(points["folder"]) == {"CTRL", "DrugA"}
    # No control is read: no normalised values are said to take a batch out.
    assert "normalised values (" not in markup and "no control was named" in markup


def test_the_maps_of_an_unpaired_report_read_no_control(tmp_path):
    objects, fovs = _design()
    fovs = fovs.drop(columns="repeat_group")
    result = _report(objects, fovs, _setup(control=CONTROL))
    markup, data, points = _map_data(result, objects, fovs, tmp_path)
    assert data["values"] == ["raw"] and data["conditions"] == ["ctrl", "drug_a"]
    assert set(points["condition"]) == {"ctrl", "drug_a"} and "no control was named" in markup


# --- by B2: condition IDs that cannot be read are refused by check as by run -------------------


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (
            lambda fovs: fovs.assign(
                condition_id=fovs["condition_id"].where(fovs["condition"] != "drugA")
            ),
            "condition_id_empty",
        ),
        (
            lambda fovs: fovs.assign(condition_id=[f"id{i % 2}" for i in range(len(fovs))]),
            "condition_id_split",
        ),
        (lambda fovs: fovs.assign(condition_id="one"), "condition_id_merged"),
    ],
    ids=["empty", "split", "merged"],
)
def test_a_table_without_a_control_and_with_unreadable_condition_ids_is_refused_up_front(
    tmp_path, change, code
):
    """No control, ``biological_repeat`` without ``repeat_group``: check said ok, and run
    failed on the condition IDs once it was computing."""
    table = fiber_table(tmp_path / "t")
    for name in ("fovs.csv", "features.csv"):
        frame = pd.read_csv(tmp_path / "t" / name, dtype={"condition_id": str})
        frame = frame.drop(columns="repeat_group")
        if name == "fovs.csv":
            frame = change(frame)
        else:
            frame = frame.drop(columns="condition_id")  # the FOV table's are read
        frame.to_csv(tmp_path / "t" / name, index=False)
    common = {k: v for k, v in TABLE_RUN.items() if k != "control"}
    settings = {"entry": {**common, **TABLE_READ}}
    found = check_table(table, settings)
    assert _codes(found) == [f"The condition IDs cannot be read ({code})."]
    assert entry.run_folder(table, settings=settings, check=True).check == found
    with pytest.raises(described.DescriptionRefused) as refused:
        entry.run_folder(table, settings=settings)
    assert refused.value.code == described.TABLES_REFUSED and code in str(refused.value)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]  # no output, no staging folder


# --- by B3: an embedding-only report records the pairing it could not make --------------------


def test_an_embedding_only_report_says_why_its_control_was_not_compared():
    """It said "no control declared" of a control the caller declared, recorded the Setup
    without it and kept no folder beside the IDs."""
    objects, fovs, table = _cells()
    objects = objects.drop(columns="repeat_group")  # in neither table
    ids = {"ctrl": "control", "a": "drug_a", "b": "drug_b"}
    fovs = fovs.assign(condition_id=fovs["condition"].map(ids))
    setup = Setup(control={"condition": "control"}, observation_unit="cell")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(
            objects, fovs, setup, feature_tables={"DINO": table[KEY + ["e0", "e1", "e2"]]}
        )
    assert result.setup.control == {"condition": "control"}  # the declaration given
    for section in ("conditions", "profile"):
        assert result.not_assessed[section].startswith("not compared (repeat_group_absent)")
    assert result.not_assessed["unit"] == "not applicable: no explainable features"
    assert "control (folder ctrl)" in result.settings["repeat_pairing"]
    assert ("control", None, "ctrl", None) in result.settings["folder_labels"]
    assert "Not compared (repeat_group_absent)" in result.summary(detail="full")


# --- by B5: a control that is no condition is refused, never dropped with the pairing ---------


def test_a_control_that_is_no_condition_is_refused_on_unpaired_tables_too():
    """Without ``repeat_group`` the report dropped the control with the pairing and said
    ``repeat_group_absent`` of a control that does not exist."""
    objects, fovs = _design()
    setup = _setup(control={"condition": "not_present"})
    with pytest.raises(rg.PairingRefused) as refused:
        _report(objects, fovs.drop(columns="repeat_group"), setup)
    assert refused.value.code == rg.NOT_FOUND and "'not_present'" in str(refused.value)
    # A known ID is read as the ID, and the conditions screened (owner decision 68).
    result = _report(objects, fovs.drop(columns="repeat_group"), _setup(control=CONTROL))
    assert result.not_assessed["unit"].startswith("not compared (repeat_group_absent)")
    assert result.results["contrast"].settings["control"] == CONTROL
