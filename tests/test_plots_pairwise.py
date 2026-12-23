"""Every pair of conditions for one feature (plots_pairwise), and the panel under a figure."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers_tables import _four_cell_tables
from _helpers_workflows import _scenario_report

from morphocoverage.plots_pairwise import (
    PAIR_COLUMNS,
    PANEL_KEYS,
    add_pairwise,
    format_p,
    pairwise_contrasts,
    verdict_note,
)
from morphocoverage.statistics import benjamini_hochberg
from morphocoverage.workflows import Setup, plots

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "scenarios"))
import make_scenarios


def _tables(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    # ctrl and drug share repeats r1-r3; other was imaged in r4-r6 only, beside ctrl.
    design = {"ctrl": ["r1", "r2", "r3", "r4", "r5", "r6"], "drug": ["r1", "r2", "r3"]}
    design["other"] = ["r4", "r5", "r6"]
    shift = {"ctrl": 0.0, "drug": 3.0, "other": -1.0}
    for condition, repeats in design.items():
        for repeat in repeats:
            batch = 0.5 * int(repeat[1:])
            for field in range(4):
                for label in range(5):
                    rows.append(
                        {
                            "condition": condition,
                            "biological_repeat": repeat,
                            "repeat_group": repeat,
                            "image_file": f"{condition}_{repeat}_{field}.tif",
                            "label_id": label + 1,
                            "area": rng.normal(20 + shift[condition] + batch, 1),
                        }
                    )
    objects = pd.DataFrame(rows)
    fovs = objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    return objects, fovs


def test_every_pair_gets_a_signed_d_and_its_randomization_test():
    objects, fovs = _tables()
    table = pairwise_contrasts(objects, fovs, feature="area", control="ctrl", n_permutations=499)
    assert list(zip(table["first"], table["second"], strict=True)) == [
        ("ctrl", "drug"),
        ("ctrl", "other"),
        ("drug", "other"),
    ]
    rows = table.set_index(["first", "second"])
    # Signed: the first condition minus the second.
    assert rows.loc[("ctrl", "drug"), "d"] < 0 < rows.loc[("ctrl", "other"), "d"]
    # Every pair is tested on the observations, a shift of 3 SD found at once.
    assert rows.loc[("ctrl", "drug"), "p"] == pytest.approx(1 / 500)
    # Benjamini-Hochberg over the three pairs.
    assert table["q"].tolist() == pytest.approx(
        benjamini_hochberg(table["p"].to_numpy()), nan_ok=True
    )
    # The paired test on the repeats' means is kept beside it, where 3 repeats imaged both.
    assert rows.loc[("ctrl", "drug"), "shared_repeats"] == 3
    assert rows.loc[("ctrl", "drug"), "paired_values"] == "log ratios"
    assert np.isfinite(rows.loc[("ctrl", "drug"), "p_paired"])
    # Imaged in different repeats (two sub-experiments): d describes, nothing is tested,
    # since the batch between their repeats would be in it (audit, 2026-10-02).
    apart = rows.loc[("drug", "other")]
    assert apart["shared_repeats"] == 0 and np.isnan(apart["p_paired"])
    assert np.isnan(apart["p"]) and np.isnan(apart["q"]) and np.isfinite(apart["d"])
    assert apart["status"] == "imaged in different repeats"
    # Seeded: the same table again.
    again = pairwise_contrasts(objects, fovs, feature="area", control="ctrl", n_permutations=499)
    assert again["p"].equals(table["p"])


def test_the_panel_is_drawn_under_each_figure_with_its_table():
    objects, fovs = _tables()
    setup = Setup(readout="area", control={"condition": "ctrl"}, observation_unit="cell")
    figure = plots(objects, fovs, setup)["area"][0]
    # A plot and, under it, panels B (d, randomization) and C (the paired t-test).
    assert len(figure.axes) == 3
    plot, panel, paired = figure.axes
    # The plot moved up, the panel sits under it.
    assert panel.get_position().y1 < plot.get_position().y0
    texts = [t.get_text() for t in panel.texts]
    # Panel C: the paired test's p and q, and – where fewer than 3 repeats imaged both.
    assert "–" in [t.get_text() for t in paired.texts]
    # The legend at the bottom, a paragraph a panel, lettered.
    legend = figure.legend_artist.get_text()
    assert legend.startswith("Legend:\n(A) ") and "\n\n(B) " in legend and "\n\n(C) " in legend
    assert any(t.endswith("†") for t in texts)  # drug and other: different repeats
    assert sum(t.endswith("†") for t in texts) == 1  # its d; it is not tested
    assert len(figure.pairwise) == 3
    # Each cell reads its row's condition against its column's: the axes say so, and the
    # panels' titles stay within their width.
    assert panel.get_xlabel() == "against" and panel.get_ylabel() == "condition"
    assert paired.get_xlabel() == "against"
    assert "◣ lower left: Cohen's d" in panel.get_title(loc="left")
    # Audit 10 (A3): panel C's q is the figure's, not the verdict's (owner, 2026-10-06).
    title_c = " ".join(paired.get_title(loc="left").split())
    assert "◥ upper right: adjusted over this figure only" in title_c
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    renderer = FigureCanvasAgg(figure).get_renderer()
    title = panel.title.get_window_extent(renderer)
    assert title.x1 <= paired.get_window_extent(renderer).x0
    summaries = figure.cluster_summaries
    assert set(summaries["condition"]) == {"ctrl", "drug", "other"}
    # Each condition only as wide as its own repeats.
    widths = summaries.groupby("condition")["x"].agg(lambda x: x.max() - x.min())
    assert widths.to_dict() == pytest.approx({"ctrl": 5, "drug": 2, "other": 2})
    bare = plots(objects, fovs, setup, pairwise=False)["area"][0]
    assert len(bare.axes) == 1


def test_one_condition_draws_no_panel_and_p_values_read_in_a_cell():
    objects, fovs = _tables()
    one = objects[objects["condition"] == "ctrl"]
    table = pairwise_contrasts(one, fovs[fovs["condition"] == "ctrl"], feature="area")
    assert table.empty
    from matplotlib.figure import Figure

    figure = Figure()
    figure.add_subplot(111)
    add_pairwise(figure, table, ["ctrl"])
    assert len(figure.axes) == 1
    assert [format_p(p) for p in (0.0004, 0.004, 0.04, 0.4)] == [
        "< 0.001",
        "0.004",
        "0.040",
        "0.40",
    ]


@pytest.mark.parametrize(
    ("setting", "value"),
    [("n_permutations", 0), ("n_permutations", True), ("random_state", -1)],
)
def test_no_shuffle_count_or_seed_gives_a_p_without_a_test(setting, value):
    """#207: zero shuffles returned p = 1 for every pair, as if the test had run."""
    objects, fovs = _tables()
    with pytest.raises(ValueError, match=setting):
        pairwise_contrasts(objects, fovs, feature="area", control="ctrl", **{setting: value})
    table = pairwise_contrasts(
        objects, fovs, feature="area", control="ctrl", n_permutations=np.int64(99)
    )
    assert table["p"].notna().any()


def test_pairs_normalised_to_different_controls_are_not_compared():
    """Several controls (owner, 2026-10-05): the normalised values divide each condition by
    its own control, so two conditions normalised to different controls are not compared."""
    from ecm_design import CONTROLS, MASTER, PARENTS, tables

    from morphocoverage.plots_pairwise import APART, APART_MARK, PAIR_NOTE_SEVERAL

    objects, fovs = tables()
    own = Setup(
        readout="area", control=CONTROLS, control_parents=PARENTS, master_control=MASTER
    ).own_references
    table = pairwise_contrasts(
        objects, fovs, feature="area", n_permutations=99, references=own
    ).set_index(["first", "second"])
    apart = table.loc[("THBS5_SiFBN2", "THBS5_SiNC")]
    assert apart["status"] == APART and np.isnan(apart["d"]) and np.isnan(apart["p"])
    assert np.isnan(apart["p_paired"])
    same = table.loc[("VEC_SiCol6a1", "VEC_SiFBN2")]  # both over VEC_SiNC
    assert same["status"] == "ok" and np.isfinite(same["p"])
    assert table.loc[("THBS5", "VEC"), "status"] == "ok"  # both over VEC
    # The q-values are adjusted over the pairs compared only.
    tested = table["p"].notna()
    assert table.loc[tested, "q"].tolist() == pytest.approx(
        benjamini_hochberg(table.loc[tested, "p"].to_numpy())
    )
    # In the report's figures: the normalised values only, and the legend says so.
    setup = Setup(
        readout="area",
        control=CONTROLS,
        control_parents=PARENTS,
        master_control=MASTER,
        normalize="control_mean",
        observation_unit="cell",
    )
    figure = plots(objects, fovs, setup)["area"][0]
    statuses = dict(
        zip(zip(figure.pairwise["first"], figure.pairwise["second"]), figure.pairwise["status"])
    )
    assert APART in statuses.values()
    assert "the pair of a condition and its own control answers the question" in (PAIR_NOTE_SEVERAL)
    assert f"{APART_MARK}: in the normalised values" in PAIR_NOTE_SEVERAL
    raw = plots(objects, fovs, Setup(readout="area", control=CONTROLS, observation_unit="cell"))
    assert APART not in set(raw["area"][0].pairwise["status"])


def test_panel_c_says_its_q_is_the_figures_and_gives_the_verdicts_q() -> None:
    # A3: panel C's q, adjusted over the figure's pairs, was green where the verdict's q,
    # adjusted over the feature family, was not significant (and the other way round).
    name = "a15_expl_one_cells_tech_rare"
    loaded, result = make_scenarios.load(name), _scenario_report(name)
    discovery = result.discovery
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drawn = plots(loaded.objects, loaded.fovs, result.setup, ranking=discovery)
    tests = discovery.tests
    checked = 0
    for feature, parts in drawn.items():
        for figure in parts:
            mine = tests[tests["feature"].eq(feature) & tests["q_paired"].notna()]
            expected = dict(zip(mine["condition"], mine["q_paired"], strict=True))
            assert figure.pairwise_verdicts == pytest.approx(expected)
            legend = " ".join(figure.legend_artist.get_text().split())
            assert "adjusted over the pairs of this figure only" in legend
            if expected:
                checked += 1
                assert verdict_note(expected) in legend
                assert "Verdict q (the feature's family): " in legend
    assert checked
    assert PANEL_KEYS["C"].endswith("adjusted over this figure only")


def test_pairwise_contrasts_without_conditions_and_with_a_condition_not_imaged():
    objects, fovs = _four_cell_tables()
    empty = pairwise_contrasts(
        objects.drop(columns="condition"), fovs.drop(columns="condition"), feature="area"
    )
    assert empty.empty and list(empty.columns) == PAIR_COLUMNS
    table = pairwise_contrasts(objects, fovs, feature="area", conditions=["A", "C", "B"])
    assert table["d"].isna().all()  # 2 observations a side: too few values
    assert table.drop(columns="d").iloc[:, :5].to_dict("list") == {
        "feature": ["area"],
        "first": ["A"],
        "second": ["B"],
        "observations": [2],
        "second_observations": [2],
    }


def test_the_legend_is_never_cut_at_the_bottom():
    objects, fovs = _tables()
    setup = Setup(readout="area", control={"condition": "ctrl"}, observation_unit="cell")
    (figure,) = plots(objects, fovs, setup)["area"]
    assert figure.legend_artist.get_window_extent().y0 >= 0
