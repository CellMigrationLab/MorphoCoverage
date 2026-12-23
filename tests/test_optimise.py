"""``optimise``: the plan of the next experiment, its rules replayed on the raw values, and what it
says when an analysis is not assessed."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from _helpers_feature_tables import _fingerprint_data, _fingerprint_setup
from _helpers_reports import shared_report
from _helpers_workflows import (
    KEY,
    QUICK,
    READOUT,
    _acquisition,
    _fingerprint,
    _flat,
    _rare,
    _setup,
    _well_acquisition,
    _wells,
)
from scenarios import FEATURE_COLS

import morphocoverage.workflows.retrospective as workflow_module
from morphocoverage._style import Status
from morphocoverage.retrospective import SamplingHierarchy
from morphocoverage.retrospective.replay import replay_acquisitions
from morphocoverage.retrospective.report import DECLARATION_TITLE, LIMITS_TITLE
from morphocoverage.retrospective.report_status import calibration_status
from morphocoverage.strategies import DescriptorSpreadStrategy, FixedFOVStrategy
from morphocoverage.workflows import (
    Family,
    LiveTables,
    Setup,
    benchmark,
    document,
    live_session,
    optimise,
    report,
)
from morphocoverage.workflows._shared import orders, replay_rules
from morphocoverage.workflows.retrospective import CALIBRATION_SHORT, CALIBRATION_TITLE


def test_the_documents_open_with_the_declaration_and_judge_every_declared_criterion():
    objects, fovs = _acquisition()
    # A labelled state in two fields of every group: the rare criterion has something to judge.
    objects["state"] = False
    for _, group in objects.groupby(["condition", "biological_repeat"]):
        first_two = group["image_file"].drop_duplicates().iloc[:2]
        objects.loc[group.index[group["image_file"].isin(first_two)], "state"] = True
    setup = _setup(fingerprint=(_fingerprint(),), rare=_rare(), rare_label="state")
    result = report(objects, fovs, setup)
    assert result.summary().startswith("Microscopist's report — ")
    text = result.summary(detail="full")
    opening = f"{result.document.statuses['overview'].marker} What is in the dataset"
    assert text.startswith(opening) and DECLARATION_TITLE in text
    fingerprint_line = text.index("Covariance fingerprint: the covariance")  # C22
    assert fingerprint_line < text.index("Foundation: why count")
    plan = optimise(
        objects,
        fovs,
        setup,
        fov_counts=[2, 4],
        reservoir_fraction=0.25,
        n_splits=2,
        draws=5,
        permuted_orders=2,
        dispersed_orders=1,
    )
    curve = plan.results["reliability"].curve
    assert set(curve["criterion"]) == {c.name for c in setup.criteria()}
    text = plan.summary(detail="full")
    assert text.startswith(DECLARATION_TITLE)
    assert "how many fields do you need for the covariance of the features within 50%?" in text
    assert "state seen in at least 1 field" in text
    merged = document(result, plan).summary(detail="full")
    assert merged.startswith(opening) and DECLARATION_TITLE in merged
    with pytest.raises(ValueError, match="rare_label"):
        report(objects.drop(columns="state"), fovs, setup)
    # Regression (#344): a label coded 0/2 was True where it was cast to bool and another
    # state where it was compared with True; text labels failed converting to float.
    for coded in (objects["state"].astype(int) * 2, np.where(objects["state"], "yes", "no")):
        with pytest.raises(ValueError, match="rare_label 'state' must hold booleans or 0/1"):
            report(objects.assign(state=coded), fovs, setup)


def test_optimise_and_document_merge_report_and_plan():
    objects, fovs = _acquisition()
    setup = _setup()
    plan = optimise(
        objects,
        fovs,
        setup,
        fov_counts=[2, 4],
        reservoir_fraction=0.25,
        n_splits=2,
        draws=5,
        permuted_orders=2,
        dispersed_orders=1,
    )
    text = plan.summary()
    assert "4. How many fields" in text and "Foundation: why count fields" not in text
    merged = document(shared_report(objects, fovs, setup), plan).summary()
    assert "Foundation: why count fields" in merged and "4. How many fields" in merged


def _with_technical_repeats(objects, fovs):
    """Two wells per condition and repeat, fields alternating between them."""
    fovs = fovs.copy()
    fovs["technical_repeat"] = [f"w{i % 2}" for i in range(len(fovs))]
    objects = objects.merge(
        fovs[["condition", "biological_repeat", "image_file", "technical_repeat"]],
        on=["condition", "biological_repeat", "image_file"],
    )
    return objects, fovs


def test_a_technical_repeat_column_derives_the_hierarchy_and_ranks_the_features():
    from morphocoverage.retrospective import SamplingHierarchy
    from morphocoverage.workflows import plots

    objects, fovs = _with_technical_repeats(*_acquisition())
    setup = _setup()
    hierarchy = setup.resolved_hierarchy(objects, fovs)
    assert hierarchy == SamplingHierarchy("image_file", "technical_repeat", "biological_repeat")
    assert setup.resolved_effort_strata(fovs) == ["condition"]
    declared = _setup(hierarchy=SamplingHierarchy("image_file", "technical_repeat"))
    assert declared.resolved_hierarchy(objects, fovs) == declared.hierarchy
    # A declared hierarchy keeps the conditions apart too (second audit, I-2), unless
    # pooling is asked for explicitly.
    assert declared.resolved_effort_strata(fovs) == ["condition"]
    pooled = _setup(hierarchy=declared.hierarchy, effort_strata=())
    assert pooled.resolved_effort_strata(fovs) == []
    assert _setup().resolved_hierarchy(*_acquisition()) is None
    result = report(objects, fovs, setup)
    assert result.ranking is not None and set(result.ranking.tests["feature"]) == set(FEATURE_COLS)
    assert (result.ranking.tests["permutation_unit"] == "technical_repeat").all()
    text = result.summary(detail="full")
    assert "technical repeats (technical_repeat, a well or a dish" in text
    assert "Which features separate the conditions?" in text
    assert "technical repeat" in result.summary().split("What is in the dataset")[1]
    figures = plots(objects, fovs, setup, ranking=result.ranking, n_boot=10)
    expected = [READOUT, *[f for f in result.ranking.top() if f != READOUT]]
    assert list(figures) == expected
    with pytest.raises(TypeError, match="ranking"):
        plots(objects, fovs, setup, ranking="x", n_boot=10)
    plan = optimise(
        objects,
        fovs,
        setup,
        fov_counts=[2, 4],
        reservoir_fraction=0.25,
        n_splits=2,
        draws=5,
        permuted_orders=1,
        dispersed_orders=1,
    )
    assert "effort" in plan.results and "protocol" in plan.results
    effort = plan.results["effort"]
    assert set(effort.components["stratum"]) == {"condition=control", "condition=drug"}
    assert "more fields or more technical repeats, for the mean" in plan.summary(detail="full")
    assert "more fields or technical repeats?" in plan.summary()
    assert "7. More fields or more samples?" in plan.summary()


def _tables():
    rng = np.random.default_rng(0)
    rows, fovs = [], []
    for condition in ("ctrl", "drug"):
        for repeat in ("R1", "R2", "R3"):
            for f in range(6):
                pid = f"{condition}{repeat}{f}"
                fovs.append(
                    {
                        "position_id": pid,
                        "condition": condition,
                        "biological_repeat": repeat,
                        "repeat_group": repeat,
                    }
                )
                for _ in range(6):
                    rows.append({**fovs[-1], "x": rng.normal()})
    return pd.DataFrame(rows), pd.DataFrame(fovs)


@pytest.mark.parametrize(
    ("argument", "bad"),
    [
        ("reservoir_fraction", "0.35"),
        ("reservoir_fraction", True),
        ("reservoir_fraction", float("nan")),
        ("protocol_threshold", "0.9"),
        ("protocol_threshold", True),
        ("protocol_threshold", float("inf")),
    ],
)
def test_optimise_refuses_string_bool_and_non_finite_shares(argument, bad):
    objects, fovs = _tables()
    setup = Setup(readout="x", control={"condition": "ctrl"}, observation_unit="cell")
    arguments = {"fov_counts": [2, 3], "reservoir_fraction": 0.35, argument: bad}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="between 0 and 1|share in"):
            optimise(objects, fovs, setup, **arguments)


# Absolute spread of the readout's mean over resamples: about 0.3 on the raw
# values (near 10) and 0.03 once divided by the control mean (near 1), so the
# rule stops at other fields on the two scales.
SPREAD = DescriptorSpreadStrategy(READOUT, 0.1, "fov", 100, 0)


RULES = (FixedFOVStrategy(3), SPREAD)


def _pooled(**changes) -> Setup:
    """A setup for pooled groups: the recorded order ties across the repeats it pools."""
    return _setup(acquisition_order_col=None, stage_cols=None, **changes)


def _live_verdicts(objects, fovs, setup):
    """Each rule's own verdict after the last field of every group, fed field by field."""
    ordered = fovs.sort_values(["condition", "biological_repeat", "acquisition_order"]).reset_index(
        drop=True
    )
    tables = LiveTables(live_session(setup))
    parts = [objects.merge(ordered.iloc[[i]][KEY], on=KEY) for i in range(len(ordered))]
    updates = []
    for i in range(len(ordered)):
        updates += tables.update(pd.concat(parts[: i + 1], ignore_index=True), ordered[: i + 1])
    last = {}
    for update in updates:
        for result in update.results:
            key = (
                *(result.group[c] for c in ("condition", "biological_repeat", "technical_repeat")),
            )
            last[(*key, result.config_id)] = result.rule_decision.value
    return last


def test_i1_every_rule_replay_reads_the_raw_values_as_live():
    # 8 fields per well: the per-field spread needs 5 fields with objects (audit 4, P4-6).
    objects, fovs = _well_acquisition(n_fovs=16)
    raw_setup = _setup(rules=RULES, stage_cols=None)
    setup = _setup(rules=RULES, stage_cols=None, normalize="control_mean")
    prepared = setup.prepared(objects, fovs)
    settings = {
        "reservoir_fraction": 0.25,
        "orders": orders(setup, 2, 0),
        "acquisition_order_col": "acquisition_order",
        "n_splits": 2,
        "random_state": 0,
        "incremental": True,
    }
    arguments = {
        "feature_cols": setup.columns,
        "strategies": list(RULES),
        "criteria": setup.criteria(),
        "objective": setup.objective(),
        **settings,
    }
    raw = replay_acquisitions(objects, fovs, **arguments)
    normalised = replay_acquisitions(prepared, fovs, **arguments)
    # The two scales give the rule different verdicts, so the test can tell them apart.
    assert not raw.decisions.equals(normalised.decisions)
    workflow = replay_rules(
        objects,
        prepared,
        fovs,
        setup,
        strategies=list(RULES),
        criteria=setup.criteria(),
        **settings,
    )
    pd.testing.assert_frame_equal(workflow.decisions, raw.decisions)
    pd.testing.assert_frame_equal(workflow.outcomes, normalised.outcomes)
    # The report judges each rule on the raw values: the verdicts of the raw setup and
    # of the live session, which never sees normalised values.
    final = report(objects, fovs, setup).results["sufficiency"].final
    expected = report(objects, fovs, raw_setup).results["sufficiency"].final
    columns = ["condition", "biological_repeat", "technical_repeat", "config_id", "verdict"]
    pd.testing.assert_frame_equal(final[columns], expected[columns])
    live = _live_verdicts(objects, fovs, setup)
    for row in final.itertuples(index=False):
        assert (
            row.verdict
            == live[(row.condition, row.biological_repeat, row.technical_repeat, row.config_id)]
        )
    # optimise and benchmark use the same replay: their decisions are the raw ones.
    plan = optimise(objects, fovs, setup, **QUICK)
    plan_raw = optimise(objects, fovs, raw_setup, **QUICK)
    pd.testing.assert_frame_equal(
        plan.results["calibration"].table, plan_raw.results["calibration"].table
    )
    family = [Family("spread", SPREAD, "max_descriptor_spread", (0.05, 0.1, 0.4))]
    bench = {
        name: benchmark(
            objects,
            fovs,
            chosen,
            reservoir_fraction=0.25,
            families=family,
            n_splits=1,
            permuted_orders=1,
            n_boot=10,
        )
        for name, chosen in (("normalised", setup), ("raw", raw_setup))
    }
    first = next(iter(bench["raw"].frontiers))
    pd.testing.assert_frame_equal(
        bench["normalised"].frontiers[first].scores, bench["raw"].frontiers[first].scores
    )
    assert "every stopping rule runs on the raw values" in " ".join(setup.declaration())


def test_i3_optimise_says_why_protocol_or_effort_is_not_assessed():
    objects, fovs = _well_acquisition()
    # A hierarchy level (the repeat) pooled by group_cols: no crash, a reason.
    plan = optimise(objects, fovs, _pooled(group_cols=("condition", "technical_repeat")), **QUICK)
    assert "protocol" not in plan.results and "effort" in plan.results
    text = plan.summary()
    assert (
        "Protocol reliability across samples is not assessed" in text
        and "'biological_repeat'" in text
    )
    # A condition stratum pooled: the reason offers explicit pooling.
    plan = optimise(
        objects, fovs, _pooled(group_cols=("biological_repeat", "technical_repeat")), **QUICK
    )
    assert "protocol" not in plan.results
    assert "effort_strata=()" in plan.document.sections["next_time"]
    # The technical repeat left out: the effort section names the column that exists.
    plan = optimise(objects, fovs, _pooled(group_cols=("condition", "biological_repeat")), **QUICK)
    effort = plan.document.sections["effort"]
    assert "leave 'technical_repeat' out" in effort
    # The generic need no longer tells the user to add a column that is there.
    assert "technical_repeat column (a well, a dish) or declare" not in plan.summary()
    # A declared hierarchy on those groups: the effort projection runs, the protocol says why.
    hierarchy = SamplingHierarchy("image_file", "technical_repeat", "biological_repeat")
    declared = _pooled(group_cols=("condition", "biological_repeat"), hierarchy=hierarchy)
    plan = optimise(objects, fovs, declared, **QUICK)
    assert "effort" in plan.results and "protocol" not in plan.results
    assert "pool 'technical_repeat'" in plan.document.sections["next_time"]


def test_i6_control_analyses_on_pooled_groups_are_not_assessed_with_the_reason():
    objects, fovs = _well_acquisition()
    pooled = report(objects, fovs, _pooled(group_cols=("condition",)))
    assert "contrast" not in pooled.results and "object_rules" in pooled.results
    assert "pool 'biological_repeat'" in pooled.document.sections["conditions"]
    everything = report(objects, fovs, _pooled(group_cols=()))
    assert "object_rules" not in everything.results and "unusual" not in everything.results
    assert "object-rule check against the control is not assessed" in everything.summary()
    assert "pool 'condition'" in everything.document.sections["profile"]


def test_i12_presets_are_printed_and_the_docstrings_say_what_is_chosen():
    objects, fovs = _well_acquisition()
    plan = optimise(objects, fovs, _setup(stage_cols=None), **QUICK)
    assert "90% of random acquisitions" in plan.summary() and "protocol_threshold" in plan.summary()
    family = [Family("spread", SPREAD, "max_descriptor_spread", (0.05, 0.4))]
    bench = benchmark(
        objects,
        fovs,
        _setup(stage_cols=None),
        reservoir_fraction=0.25,
        families=family,
        n_splits=1,
        permuted_orders=1,
        n_boot=10,
    )
    assert "risk levels 5% and 10% of stopping too early (alphas" in bench.summary()
    assert "one criterion per tolerance" not in inspect.getdoc(optimise)
    from morphocoverage import workflows

    for doc in (workflows.__doc__, workflow_module.__doc__):
        assert "no scientific choice" not in doc


def test_optimise_does_not_judge_a_group_too_small_for_the_common_k_and_names_it():
    objects, fovs = _fingerprint_data(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = optimise(
            objects, fovs, _fingerprint_setup(), fov_counts=(2,), reservoir_fraction=0.35
        )
    curve = plan.results["reliability"].curve
    pilot = curve[curve["condition"] == "pilot"]
    assert len(pilot) and (pilot["defined_draws"] == 0).all() and pilot["preserved"].isna().all()
    others = curve[curve["condition"] != "pilot"]
    assert (others["defined_draws"] > 0).all()
    assert (
        "The covariance fingerprint, DINO covariance within 15%, is not assessable in "
        "pilot · repeat R1: "
        "fewer than "
        "5 k, 150 cells." in plan.document.notes
    )


def test_df1_optimise_runs_when_group_cols_leave_the_technical_repeat_out():
    objects, fovs = _wells(*_acquisition(n_fovs=8, n_objects=6))
    setup = _setup(group_cols=("condition", "biological_repeat"), stage_cols=None)
    assert setup.resolved_hierarchy(objects, fovs) is None
    plan = optimise(
        objects,
        fovs,
        setup,
        fov_counts=[2, 4],
        reservoir_fraction=0.25,
        n_splits=2,
        draws=5,
        permuted_orders=1,
        dispersed_orders=0,
    )
    assert "protocol" not in plan.results and "effort" not in plan.results


def test_df3_question_7_reads_the_raw_values_with_their_variance_between_repeats():
    # Second audit, I-1: normalised values only for outcomes, contrast, ranking and
    # plots; the effort projection keeps the variance between repeats of the raw values.
    objects, fovs = _wells(*_acquisition(n_fovs=8, n_objects=6))
    settings = {
        "fov_counts": [2],
        "reservoir_fraction": 0.25,
        "n_splits": 1,
        "draws": 3,
        "permuted_orders": 1,
        "dispersed_orders": 0,
    }
    plan = optimise(objects, fovs, _setup(normalize="control_mean", stage_cols=None), **settings)
    raw = optimise(objects, fovs, _setup(stage_cols=None), **settings)
    assert "Values are normalised" not in plan.results["effort"].summary()
    pd.testing.assert_frame_equal(
        plan.results["effort"].components, raw.results["effort"].components
    )


def test_optimise_measures_the_redundancy_distance_with_stage_coordinates():
    rng = np.random.default_rng(0)
    rows, fovs = [], []
    for condition in ("siCTRL", "A"):
        for repeat in ("2026_01_01", "2026_01_02"):
            for field in range(8):
                image = f"{condition}_{repeat}_{field}.tif"
                key = {
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                    "image_file": image,
                }
                stage = {"stage_x": float(field % 4) * 100, "stage_y": float(field // 4) * 100}
                fovs.append({**key, **stage, "acquisition_order": field})
                for label in range(6):
                    area = float(rng.normal(100, 10))
                    rows.append({**key, "label_id": label + 1, "area": area})
    setup = Setup(
        readout="area", control={"condition": "siCTRL"}, stage_cols=("stage_x", "stage_y")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = optimise(
            pd.DataFrame(rows),
            pd.DataFrame(fovs),
            setup,
            fov_counts=[2, 4],
            reservoir_fraction=0.3,
            n_splits=2,
            draws=5,
            permuted_orders=2,
            dispersed_orders=1,
            redundancy_bins=[0, 150, 400],
        )
    redundancy = plan.results["redundancy"]
    assert redundancy.settings["acquisition"] == plan.results["efficiency"].settings["acquisition"]
    assert redundancy.table.to_csv(index=False) == (
        "condition,biological_repeat,redundancy_distance,pairs_closer,smallest_lag,largest_lag,"
        "fov_mean_variance,null_share,beyond_chance,permutations,share,unit,reason\n"
        "siCTRL,2026_01_01,115.53300858899107,10,115.53300858899107,243.90689358613267,"
        "26.906492434623566,1.0,False,199,0.9,µm,\n"
        "siCTRL,2026_01_02,115.53300858899107,10,115.53300858899107,243.90689358613267,"
        "6.191046651809311,1.0,False,199,0.9,µm,\n"
        "A,2026_01_01,115.53300858899107,10,115.53300858899107,243.90689358613267,"
        "27.05491116345264,1.0,False,199,0.9,µm,\n"
        "A,2026_01_02,243.90689358613267,24,115.53300858899107,243.90689358613267,"
        "19.445996867611395,0.425,False,199,0.9,µm,\n"
    )


@pytest.fixture(scope="module")
def plan():
    objects, fovs = _acquisition()
    return optimise(
        objects,
        fovs,
        _setup(),
        fov_counts=[2, 4],
        reservoir_fraction=0.25,
        n_splits=2,
        draws=5,
        permuted_orders=2,
        dispersed_orders=1,
    )


def test_plan_has_its_own_title_and_the_rule_check_at_a_glance(plan):
    short = plan.summary()
    assert short.startswith("Plan the next experiment — 768 cells in 64 fields")
    status, answer = calibration_status(plan.results["calibration"])
    glance = short.split("\n\n")[1]
    assert f"{status.marker} {CALIBRATION_SHORT}" in glance
    assert _flat(answer) in _flat(glance)
    # The rule check is a section before the limits, and the settings close the plan.
    section = short.index(f"{status.marker} {CALIBRATION_TITLE}")
    assert section < short.index(f"\n{LIMITS_TITLE}\n") < short.index("Settings: a sample")
    full = plan.summary(detail="full")
    assert full.index(CALIBRATION_TITLE) < full.index(f"\n{LIMITS_TITLE}\n")
    assert "90% of random acquisitions" in _flat(full) and "90% of random" in _flat(short)
    with pytest.raises(ValueError, match="short"):
        plan.summary(detail="everything")


def test_calibration_status_follows_its_rule(plan):
    calibration = plan.results["calibration"]
    shares = calibration.table["not_preserved_at_stop"].dropna()
    status = calibration_status(calibration)[0]
    assert status is (Status.CAUTION if shares.max() > 0.1 else Status.OK)
    safe = calibration.table.assign(not_preserved_at_stop=0.0)
    ok = type(calibration)(calibration.runs, safe, calibration.group_cols, calibration.settings)
    assert calibration_status(ok)[0] is Status.OK
    empty = type(calibration)(calibration.runs, safe.iloc[0:0], calibration.group_cols, {})
    assert calibration_status(empty)[0] is Status.NOT_ASSESSED
    assert calibration_status(None)[0] is Status.NOT_ASSESSED
