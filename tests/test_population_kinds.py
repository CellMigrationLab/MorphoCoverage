"""Groups are candidates on a UMAP, judged on all the features (owner, 2026-10-02, after
HDBSCAN on the principal components split a Gaussian and a straight line into populations
and missed a separate blob): a group has its cells' neighbours inside it, a continuum has
none; whether a group is a separate state is for the images (no gap test was reliable), and
each comes with the simplest rule on the features that picks out its cells."""

import numpy as np
import pandas as pd
import pytest

from morphocoverage._style import Status
from morphocoverage.sampling_unit import find_populations
from morphocoverage.sampling_unit._population_rule import (
    Rule,
    _folds,
    population_rule,
    terms_code,
)
from morphocoverage.sampling_unit.populations import CLEAR, _purity
from morphocoverage.workflows._populations import PopulationsResult, rule_words
from morphocoverage.workflows._rule_values import rule_labels
from morphocoverage.workflows._said import Said, in_groups
from morphocoverage.workflows.answers.words import Words


def _tables(values: np.ndarray, seed: int = 0):
    """``values`` as cells of 2 conditions x 3 repeats, 20 cells a field."""
    n = len(values)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    frame = pd.DataFrame(values[order], columns=[f"f{i}" for i in range(values.shape[1])])
    frame["condition"] = np.where(np.arange(n) % 2, "a", "b")
    frame["biological_repeat"] = [f"r{i % 3}" for i in range(n)]
    frame["image_file"] = [
        f"{c}_{r}_{i // 120}.tif"
        for i, (c, r) in enumerate(zip(frame["condition"], frame["biological_repeat"], strict=True))
    ]
    fovs = frame[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    return frame, fovs, [c for c in frame.columns if c.startswith("f")]


def _found(values: np.ndarray) -> pd.DataFrame:
    objects, fovs, features = _tables(values)
    return find_populations(objects, fovs, features=features, observation_unit="cell").table


def test_a_gaussian_has_no_group_that_stands_clearly_apart():
    """Its clusters are shown, exploratory (owner, 28 December 2026), never as clear ones."""
    rng = np.random.default_rng(1)
    table = _found(rng.normal(size=(2400, 4)))
    assert (table.loc[table["kind"] == "group", "purity"] < CLEAR).all()


def _said(found, p: float | None = 0.4, **left) -> Said:
    """The answer when every group's share was tested with this ``p`` (None: no control)."""
    tests = pd.DataFrame({"feature": found.of_kind("group"), "p_paired": p})
    tests.attrs.update({"unpaired": [], "undeclared": [], **left})
    result = PopulationsResult(found, None if p is None else tests, None, "control")
    return in_groups(Words(), {"populations": result})


def test_no_group_stands_clearly_apart_only_when_no_share_differs_either():
    """HDBSCAN cuts an even cloud into pieces: they stay listed. The answer says that none stands
    clearly apart only when every share was tested and none differs (owner, 29 December 2026)."""
    objects, fovs, features = _tables(np.random.default_rng(1).normal(size=(2400, 3)))
    found = find_populations(objects, fovs, features=features, observation_unit="cell")
    count = f"{len(found.of_kind('group'))} groups"
    assert len(found.of_kind("group")) > 5 and found.settings["one_cloud"] is True
    none = f"No group stands clearly apart ({count} listed, exploratory)."
    assert _said(found)[:2] == (none, Status.CAUTION)  # the groups are there to look at
    counted = (f"{count} (exploratory).", Status.CAUTION)
    assert _said(found, 0.002)[:2] == counted  # a share differs
    assert _said(found, np.nan)[:2] == counted  # fewer than 3 repeats: not tested
    assert _said(found, None)[:2] == counted  # no control
    assert _said(found, unpaired=["b"])[:2] == counted
    assert _said(found, undeclared=["b"])[:2] == counted


def test_a_clear_group_is_never_said_to_be_one_cloud():
    rng = np.random.default_rng(1)
    values = np.vstack([rng.normal(size=(2300, 6)), rng.normal(size=(100, 6)) + [6, 6, 0, 0, 0, 0]])
    objects, fovs, features = _tables(values)
    found = find_populations(objects, fovs, features=features, observation_unit="cell")
    assert found.settings["one_cloud"] is False
    assert _said(found).text == "1 group (exploratory)."


def test_a_line_is_at_most_a_group_to_validate():
    rng = np.random.default_rng(1)
    t = rng.normal(size=(2400, 1))
    table = _found(np.hstack([t, 2 * t, -t]) + 0.3 * rng.normal(size=(2400, 3)))
    # Its end may read as a group: validated on the images, as the text says.
    assert set(table["kind"]) <= {"main", "group"}


def test_a_slice_of_features_that_repeat_one_another_does_not_stand_clearly_apart():
    """Ten features that measure two things, without any group: the flat cloud is cut into slices,
    which can hold 91% to 95% of their neighbours."""
    rng = np.random.default_rng(1)
    values = rng.normal(size=(2400, 2)) @ rng.normal(size=(2, 10))
    table = _found(values + rng.normal(0, 0.1, (2400, 10)))
    purity = table.loc[table["kind"] == "group", "purity"]
    assert len(purity) > 5 and purity.max() < CLEAR


def test_a_separate_blob_is_a_group_with_a_rule_that_finds_it():
    rng = np.random.default_rng(1)
    values = np.vstack([rng.normal(size=(2160, 4)), rng.normal(size=(240, 4)) + [5, 0, 0, 0]])
    table = _found(values).set_index("population")
    assert list(table["kind"]) == ["main", "group"]
    assert table.loc["G1", "observations"] == pytest.approx(240, abs=12)
    assert table.loc["G1", "purity"] >= CLEAR
    # One threshold on the feature that sets it apart, right on held-out cells.
    assert table.loc["G1", "rule"].startswith("f0 >")
    assert table.loc["G1", "rule_recall"] > 0.95 and table.loc["G1", "rule_precision"] > 0.95


def test_the_purity_tells_a_group_from_a_tail_and_the_rule_reads_in_its_units():
    rng = np.random.default_rng(2)
    blob = np.vstack([rng.normal(size=(900, 2)), rng.normal(size=(100, 2)) + [6, 0]])
    member = np.arange(1000) >= 900
    assert _purity(blob, member) > 0.95
    rule = population_rule(blob * 10 + 100, member, ["area", "speed"])
    [(feature, op, threshold)] = rule.terms[:1]
    assert feature == "area" and op == ">" and 120 < threshold < 160
    assert rule.code().startswith('(objects["area"].astype(float) > ')
    assert rule.recall > 0.95


def test_the_purity_of_tied_values_does_not_depend_on_the_order_of_the_rows():
    """Counts tie many observations at the last neighbour's distance: the ones taken were the
    first the tree met, so a sorted table read as a pure group and a shuffled one did not."""
    rng = np.random.default_rng(3)
    member = np.arange(300) < 30
    # Every observation alike: the group's are as likely neighbours as any other's.
    assert _purity(np.zeros((300, 2)), member) == pytest.approx(29 / 299)
    counts = np.where(member[:, None], 2, 0) + rng.poisson(1.0, size=(300, 2))
    values = np.column_stack([counts, counts[:, 0]]) / 1.4826
    first = _purity(values, member)
    distance = np.linalg.norm(values[:, None] - values[None], axis=2)
    expected = []
    for row in np.flatnonzero(member):
        others = np.delete(distance[row], row)
        inside = np.delete(member, row)
        last = np.sort(others)[9]
        nearer, tied = others < last - 1e-9, np.abs(others - last) <= 1e-9
        shared = (10 - nearer.sum()) * inside[tied].mean()
        expected.append((inside[nearer].sum() + shared) / 10)
    assert first == pytest.approx(np.mean(expected))
    for seed in range(5):
        order = np.random.default_rng(seed).permutation(300)
        assert _purity(values[order], member[order]) == pytest.approx(first, abs=1e-12)


def _shifted_fields():
    """10 fields of ordinary cells; the group in fields 0 and 1, sitting lower in field 1 (a
    shift of that field): a threshold fitted with field 1's cells finds them, one fitted
    without them does not."""
    rng = np.random.default_rng(0)
    values, fields, member = [], [], []
    for field in range(10):
        values.append(rng.normal(0, 1, (200, 2)))
        fields += [field] * 200
        member += [False] * 200
    for field, centre in ((0, 6.0), (1, 2.8)):
        values.append(np.c_[rng.normal(centre, 0.2, 40), rng.normal(0, 1, 40)])
        fields += [field] * 40
        member += [True] * 40
    return np.vstack(values), np.array(fields), np.array(member)


def test_the_rule_is_checked_on_whole_held_out_fields():
    """#88 (owner, 2026-10-05): cells of one field in both the fitting and the judging made
    the rule look transferable; held-out fields show it is not."""
    values, fields, member = _shifted_fields()
    cells = population_rule(values, member, ["f0", "f1"])
    grouped = population_rule(values, member, ["f0", "f1"], groups=fields)
    # The rule shown is the same, fitted on every cell; only its check differs.
    assert grouped.terms == cells.terms
    assert cells.held_out == "cells" and grouped.held_out == "fields"
    assert cells.recall > 0.9 and grouped.recall < 0.6
    # No field is in more than one held-out fold: never in the fitting and the judging both.
    folds, held_out = _folds(member, fields, 0)
    assert held_out == "fields" and len(folds) == 2
    assert sorted(np.concatenate(folds)) == list(range(len(member)))
    seen = [set(fields[test]) for test in folds]
    assert not seen[0] & seen[1]
    # Each fold holds out one of the group's two fields: the group stays evaluable.
    assert all(member[test].any() for test in folds)


def test_a_group_in_one_field_is_checked_on_held_out_cells_and_says_so():
    values, fields, member = _shifted_fields()
    keep = fields != 1
    rule = population_rule(values[keep], member[keep], ["f0", "f1"], groups=fields[keep])
    assert rule.held_out == "cells" and rule.recall > 0.95
    row = pd.Series(
        {
            "rule": rule.words(),
            "rule_recall": rule.recall,
            "rule_precision": rule.precision,
            "rule_held_out": rule.held_out,
        }
    )
    # The numbers are the procedure's, the rule shown fitted on every cell.
    words = rule_words(row, "cells")
    assert "fitted on all the cells" in words
    assert "Fitted again without some cells (the group is in one field)" in words
    assert "whole fields" in rule_words(row.replace("cells", "fields"), "cells")


def test_a_group_in_one_field_is_seen_in_its_largest_field_share():
    """#79 (owner, 2026-10-05): the share of a group's cells in its largest field tells a
    group spread over the fields from one living in one image."""
    rng = np.random.default_rng(1)
    values = np.vstack([rng.normal(size=(2160, 4)), rng.normal(size=(240, 4)) + [5, 0, 0, 0]])
    objects, fovs, features = _tables(values)
    spread = find_populations(objects, fovs, features=features, observation_unit="cell")
    group = spread.table.set_index("population").loc["G1"]
    assert group["largest_field"] < 0.2 and group["fields"] > 5
    # Without a technical_repeat column there are none to count.
    assert group["technical_repeats"] is None
    # The same cells moved into one field of a technical repeat each.
    blob = objects["f0"] > 3
    one = objects.assign(technical_repeat="w1")
    one.loc[blob, ["condition", "biological_repeat", "image_file"]] = ["a", "r0", "a_r0_0.tif"]
    found = find_populations(
        one,
        one[[*fovs.columns, "technical_repeat"]].drop_duplicates(),
        features=features,
        observation_unit="cell",
    )
    group = found.table.set_index("population").loc["G1"]
    assert group["largest_field"] > 0.9
    inside = found.labels.reindex(one.index) == "G1"
    wells = one.loc[inside, ["condition", "biological_repeat", "technical_repeat"]]
    assert group["technical_repeats"] == len(wells.drop_duplicates())


def test_the_code_of_a_rule_picks_the_cells_of_the_rule():
    """The thresholds were written with 6 digits: on features of large or close values the code
    picked every cell, or other cells than the rule counted (#342)."""
    for low, high in ((1.234565, 1.234569), (1234567.0, 1234569.0)):
        values = np.r_[np.full(20, low), np.full(20, high)]
        rule = population_rule(values.reshape(-1, 1), values == high, ["area"])
        objects = pd.DataFrame({"area": values})
        picked = eval(rule.code(), {"objects": objects})
        assert picked.tolist() == rule.apply(values.reshape(-1, 1), ["area"]).tolist()
        assert int(picked.sum()) == 20
    quoted = Rule((('area "x"', ">", 1.0),), 1.0, 1.0).code()
    assert eval(quoted, {"objects": pd.DataFrame({'area "x"': [0.0, 2.0]})}).tolist() == [
        False,
        True,
    ]


def test_repeated_row_labels_do_not_multiply_a_group():
    """Rows concatenated without ``ignore_index``: a cell counted in a group with every other
    row of its label (#480)."""
    rng = np.random.default_rng(1)
    values = np.vstack([rng.normal(size=(1080, 4)), rng.normal(size=(120, 4)) + [8, 0, 0, 0]])
    objects, fovs, features = _tables(values)
    once = find_populations(objects, fovs, features=features, observation_unit="cell")
    repeated = objects.set_axis([*range(400)] * 3)
    again = find_populations(repeated, fovs, features=features, observation_unit="cell")
    assert once.names
    assert again.labels.tolist() == once.labels.tolist()
    for name in once.names:
        assert again.membership(name).eq(1).sum() == once.membership(name).eq(1).sum()


@pytest.mark.parametrize("stored", ["float32", "float64", "Float64"])
def test_every_printed_rule_picks_the_cells_counted(stored):
    """The plan's code wrote six digits and broke on a quote in a name, and pandas rounds the
    threshold to a float32 column's precision (#342; ChatGPT review ke)."""
    start = np.float32(1234567.0)
    above = np.nextafter(start, np.float32(np.inf))
    between = float(start) * 0.25 + float(above) * 0.75
    objects = pd.DataFrame({'sum "x"': pd.array([start, above, 1234569.0], dtype=stored)})
    for op, expected in ((">", [False, True, True]), ("<=", [True, False, False])):
        terms = (('sum "x"', op, between),)
        assert eval(terms_code(terms, "objects")).tolist() == expected
        assert eval(Rule(terms, 1.0, 1.0).code()).tolist() == expected
        assert rule_labels(objects, terms).tolist() == expected
