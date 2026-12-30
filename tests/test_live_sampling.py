"""The study of analysing while imaging (data/simulations/live_sampling): its samples have the
properties the protocol states, the choices see only the overview, and the one command runs,
resumes and writes its tables. No result of the study is computed here."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "simulations"))

from live_sampling import one_by_one, overview_first, run, samples


def _rng():
    return np.random.default_rng(7)


def test_a_true_difference_and_the_rare_cells_are_those_declared():
    data = samples.Experiment({**samples.EFFECT, "repeat_sd": 0.0, "well_sd": 0.0}, _rng())
    means = np.array([w.truth["mean"] for w in data.wells])
    assert (means[1::2] - means[::2]).mean() == pytest.approx(0.4, abs=0.08)
    assert np.mean([w.truth["prevalence"] for w in data.wells]) == pytest.approx(0.01, abs=0.002)
    well = data.wells[0]
    counts = np.bincount(well.at, minlength=576)
    assert counts.std() / counts.mean() > 0.3  # uneven; 0.16 by chance alone


def test_opposite_edges_of_a_well_are_not_the_same_place():
    rng, well = _rng(), samples.Experiment({}, _rng()).wells[0]
    maps = [samples.field_map(well, rng).reshape(24, 24) for _ in range(100)]
    edges = [np.mean([m[0] * m[-1] for m in maps]), np.mean([m[:, 0] * m[:, -1] for m in maps])]
    assert np.abs(edges).max() < 0.15  # 0.9 when the edges join
    assert np.mean([m[0] * m[1] for m in maps]) > 0.7


@pytest.mark.parametrize("seen", [0.9, 0.0])
def test_the_overview_follows_the_cells_as_much_as_declared(seen):
    data = overview_first.Scanned({"seen": seen}, _rng())
    scan = data.scans[0]["cells"].features
    assert np.corrcoef(scan[:, 0], data.wells[0].feature)[0, 1] == pytest.approx(seen, abs=0.05)
    gap = scan[data.wells[0].labels, 1].mean() - scan[~data.wells[0].labels, 1].mean()
    assert (gap > 2) if seen else abs(gap) < 0.3


def test_every_choice_gives_k_different_images():
    data = overview_first.Scanned({"seen": 0.9}, _rng())
    for method in overview_first.MODULE.methods:
        unit, name, k = method.name.split(":")
        if k in ("5", "40"):
            chosen = overview_first.CHOICES[name](
                data.wells[0], data.scans[0][unit], int(k), _rng()
            )
            assert len(set(chosen)) == int(k), method.name


def test_equal_shares_takes_one_of_every_part():
    line = np.column_stack([np.arange(100.0), np.zeros(100)])
    chosen = np.sort(samples.equal_shares(line, 10, _rng()))
    assert (chosen // 10 == np.arange(10)).all()


def test_all_the_cells_of_a_well_have_no_error():
    data = samples.Experiment({}, _rng())
    everything = [np.arange(len(w.at)) for w in data.wells]
    found = samples.judged(data, everything, [576] * 6, [True] * 6)
    assert found["off"] == found["off_0.2"] == 0
    assert found["mean_error"] == found["shape_error"] == found["wrong_stop"] == 0
    assert found["rare_share"] == pytest.approx(1)


def test_every_order_images_the_same_wells_and_is_as_named():
    data = one_by_one.Acquired({}, _rng())
    xy = samples.places(data.wells[0])
    halves = {}
    for order, wells in data.ordered.items():
        chosen = wells[0].chosen
        assert len(set(chosen)) == samples.FIELDS
        assert wells[0].feature is data.wells[0].feature
        halves[order] = [np.bincount(_part(xy[chosen[:k]], n),
                                     minlength=n * n) for k, n in ((4, 2), (16, 4))]  # fmt: skip
    assert all((counts == 1).all() for counts in halves["blocks"])  # one in each quarter, ...
    assert (halves["spread"][0] == 1).all()  # the start is random, then the corners
    assert (halves["side_by_side"][0] == 0).any()


def _part(xy, n):
    return (xy // (24 // n)) @ [n, 1]


def test_a_rule_is_compared_with_fixed_numbers_in_its_own_order():
    names = {m.name for m in one_by_one.MODULE.methods}
    for order in ("random", "spread", "blocks"):
        assert {f"{order}:fixed_40", f"{order}:live_half"} <= names
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(
        [
            {**dict.fromkeys(run.COLUMNS, 0.0), "point": point, "seed": 0, "replicate": i,
             "method": f"{order}:{name}", "images": images, "off": off,
             "mean_error": error + rng.normal(0, 1e-3)}
            for point in run.NO_DIFFERENCE for i in range(20)
            for order, error in zip(one_by_one.ORDERS, (0.05, 0.1, 0.04, 0.04), strict=True)
            for name, images, off in (("fixed_40", 40, 0.03), ("fixed_60", 60, 0.01),
                                      ("live_half", 59, 0.03 if order == "spread" else 0.01))
        ]
    )  # fmt: skip
    table = rows.groupby(["point", "method"], as_index=False)[run.COLUMNS].mean()
    table = table.assign(**{f"{c}_se": 0.0 for c in run.COLUMNS})
    found = run.verdict_a(rows, table).set_index("method")
    assert found.loc["spread:live_half", "off_saved"] == pytest.approx(-19)
    assert found.loc["random:live_half", "off_saved"] == pytest.approx(1)
    assert found.loc["spread:fixed_40", "difference"] == pytest.approx(-0.01, abs=1e-3)


def test_a_rule_that_never_stops_is_judged_on_every_well():
    data = samples.Experiment({}, _rng())
    one_field = [samples.cells_in(w, w.chosen[:1]) for w in data.wells]
    found = samples.judged(data, one_field, [60] * 6, [False] * 6)
    assert found["wrong_stop"] == 0 < found["off"]
    assert found["off_0.2"] <= found["off"]
    assert run.GOALS["off"] == ("off", 0.06)


def test_the_stops_are_those_of_the_packages_rules():
    data = one_by_one.Acquired({}, _rng())
    stops = data.stops["random"]
    assert stops["rare_plan"] == [29] * 6  # 0.9 ** 29 < 0.05
    for well, seen in zip(data.wells, stops["rare_incidence"], strict=True):
        rare = [well.labels[well.at == f].any() for f in well.chosen]
        assert seen == max(5, rare.index(True) + 1)
    for plain, both in zip(stops["live_default"], stops["live_and_rare_plan"], strict=True):
        assert plain >= 5 and both >= max(plain, 29)


def test_one_command_runs_resumes_and_writes_the_tables(tmp_path, capsys):
    command = ["--smoke", "--workers", "1", "--out", str(tmp_path)]
    run.main(command)
    first = (tmp_path / "summary.csv").read_text()
    capsys.readouterr()
    run.main(command)
    assert capsys.readouterr().out.count("1 of 1 chunks on disk") == 2
    assert (tmp_path / "summary.csv").read_text() == first
    a = pd.read_csv(tmp_path / "verdict_one_by_one.csv")
    assert set(a["method"]) == {m.name for m in one_by_one.MODULE.methods}
    assert "An overview first" in (tmp_path / "summary.md").read_text()
