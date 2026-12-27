"""The workflows (report, optimise, benchmark, live): they run end to end and add nothing.

Constructed data only check that each mode runs, is deterministic and keeps
its contracts; the real-data run times are in ``docs/advanced/report/running_a_report.md``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from _helpers_embedding import SEVERAL, _cells, _embedding_only, _one_per_field, _several
from _helpers_reports import shared_report
from _helpers_workflows import (
    QUICK,
    READOUT,
    _acquisition,
    _fingerprint,
    _rare,
    _report,
    _scenario_report,
    _setup,
)
from scenarios import FEATURE_COLS

import morphocoverage.workflows._document as document_module
import morphocoverage.workflows.benchmarks as benchmarks_module
from morphocoverage import RareTarget, validate_input_tables
from morphocoverage.multivariate_outcomes import CovarianceError
from morphocoverage.sampling_unit import condition_contrast, fov_variability
from morphocoverage.strategies import FixedFOVStrategy
from morphocoverage.strategies.rare_planning import fovs_to_detect
from morphocoverage.workflows import (
    LiveTables,
    Plan,
    PositiveControl,
    Report,
    Setup,
    benchmark,
    default_families,
    default_novelty,
    document,
    live_session,
    optimise,
    report,
)


def test_setup_rejects_ambiguous_declarations():
    with pytest.raises(TypeError):
        Setup(readout=READOUT, features="feature_b")
    with pytest.raises(ValueError):
        Setup(readout=READOUT, tolerances=(5,))
    with pytest.raises(ValueError, match="declare both"):
        Setup(readout=READOUT, positive=PositiveControl({"condition": "drug"}, fovs_seen=4))
    assert Setup(readout=READOUT, features=FEATURE_COLS).columns == list(FEATURE_COLS)


def test_setup_declares_what_to_preserve_and_refuses_undeclared_targets():
    plain = Setup(readout=READOUT)
    declared = plain.declaration()
    assert declared[0].startswith(f"Population summary: the mean of {READOUT}")
    assert "5% and 2.5%" in declared[0]
    assert declared[1].startswith("Phenotypic fingerprint: not declared")
    assert declared[2].startswith("Rare phenotype: not declared")
    assert [c.name for c in plain.criteria()] == [
        f"relative_mean_error:{READOUT} <= 0.05",
        f"relative_mean_error:{READOUT} <= 0.025",
    ]
    assert plain.judged_columns == [READOUT]

    full = _setup(fingerprint=(_fingerprint(),), rare=_rare(), rare_label="state")
    declared = full.declaration()
    assert "the covariance of the features within 50%" in declared[1]
    needed = fovs_to_detect(0.2, 0.95, 1)
    assert f"asks for {needed} independent representative fields" in declared[2]
    assert "label column 'state'" in declared[2]
    names = [c.name for c in full.criteria()]
    assert names[2].startswith("covariance_error:")
    assert names[3] == "rare_state_detected:state:1 >= 1"
    assert full.judged_columns == [READOUT, *(f for f in FEATURE_COLS if f != READOUT)]

    # A prevalence-only target is stated but never converted to a field count.
    prevalence_only = RareTarget(
        object_prevalence=0.01, detection_probability=0.95, min_fov_occurrences=1, phenotype="x"
    )
    line = _setup(rare=prevalence_only).declaration()[2]
    assert "Without a field incidence or a label, no field count is planned" in line
    assert "not judged" in line
    # With a label, the fields to see it are counted from the data, not warned about.
    labelled = _setup(rare=prevalence_only, rare_label="state").declaration()[2]
    assert "counted from the share of fields holding it in the data" in labelled

    assert plain.objective().objective.value == "population"
    assert _setup(fingerprint=(_fingerprint(),)).objective().objective.value == "phenotype"
    assert _setup(rare=_rare()).objective().objective.value == "balanced"
    assert full.objective().objective.value == "all"
    assert declared[-1].startswith(
        "Live decision: a stop needs every declared target (population summary and"
    )
    with pytest.raises(ValueError, match="normalize must be"):
        Setup(readout=READOUT, control={"condition": "control"}, normalize="z-score")
    with pytest.raises(ValueError, match="name the condition column"):
        Setup(readout=READOUT, normalize="control_mean")
    normalised = _setup(normalize="control_mean")
    assert "divided by the mean of the control" in normalised.declaration()[-2]
    with pytest.raises(TypeError, match="fingerprint"):
        Setup(readout=READOUT, fingerprint=_fingerprint())  # one criterion, not a sequence
    with pytest.raises(TypeError, match="fingerprint"):
        Setup(readout=READOUT, fingerprint=(CovarianceError(FEATURE_COLS, True),))
    with pytest.raises(ValueError, match="not declared"):
        Setup(readout=READOUT, fingerprint=(_fingerprint(),))  # features not declared
    with pytest.raises(ValueError, match="distinct"):
        _setup(fingerprint=(_fingerprint(0.5), _fingerprint(0.5)))
    with pytest.raises(TypeError, match="RareTarget"):
        Setup(readout=READOUT, rare={"fov_incidence": 0.2})
    with pytest.raises(ValueError, match="declare rare"):
        Setup(readout=READOUT, rare_label="state")


def test_report_answers_the_report_questions_and_leaves_the_rest_out():
    objects, fovs = _acquisition()
    before = (objects.copy(), fovs.copy())
    setup = _setup(
        novelty=default_novelty(FEATURE_COLS),
        positive=PositiveControl(
            {"condition": "drug"}, fovs_seen=5, pair_cols=("biological_repeat",)
        ),
    )
    result = report(objects, fovs, setup)
    text = result.summary(detail="full")
    assert "Foundation: why count fields" in text and "What is limiting" in text
    assert "How many fields" not in text  # a planning answer never enters the report
    # A control condition and another condition: the contrast runs, per repeat.
    assert "Do the conditions differ" in text and "drug vs control" in text
    assert list(result.results["contrast"].table["biological_repeat"]) == ["R1", "R2"]
    opening = f"{result.document.statuses['overview'].marker} What is in the dataset"
    assert text.startswith(opening) and "What can this report not tell?" in text
    assert result.results["overview"].counts["fields"] == len(fovs)
    # Normalised to the control: the contrast reads the normalised values (the control
    # mean of the readout is 1 in every repeat); the other analyses the raw values.
    normalised_setup = _setup(normalize="control_mean")
    normalised = report(objects, fovs, normalised_setup)
    assert "Values: every feature divided by the mean of the control" in normalised.summary(
        detail="full"
    )
    assert "values: every feature divided by the mean of the control" in normalised.summary()
    prepared = normalised_setup.prepared(objects, fovs)
    control = prepared[prepared["condition"] == "control"]
    assert control.groupby("biological_repeat")[READOUT].mean().tolist() == pytest.approx(
        [1.0, 1.0]
    )
    # The contrast reads the raw values and normalises them itself, so its raw columns are
    # raw (owner, 2026-10-05).
    expected = condition_contrast(
        objects, fovs, feature=READOUT, control={"condition": "control"}, random_state=0
    )
    pd.testing.assert_frame_equal(normalised.results["contrast"].table, expected.table)
    pd.testing.assert_frame_equal(
        normalised.results["variability"].groups,
        fov_variability(objects, fovs, feature=READOUT).groups,
    )
    pd.testing.assert_frame_equal(objects, before[0])
    pd.testing.assert_frame_equal(fovs, before[1])
    assert report(objects, fovs, setup).summary(detail="full") == text  # deterministic


def test_report_without_optional_declarations_says_what_is_missing():
    objects, fovs = _acquisition()
    text = report(objects, fovs, Setup(readout=READOUT)).summary()
    assert "Not assessed" in text


def test_benchmark_runs_on_the_given_families():
    objects, fovs = _acquisition()
    families = default_families(READOUT, n_resamples=100)[:2]
    result = benchmark(
        objects,
        fovs,
        _setup(),
        reservoir_fraction=0.25,
        families=families,
        n_splits=2,
        permuted_orders=2,
        n_boot=50,
    )
    assert set(result.frontiers) and result.summary()
    assert result.families == ("JCB per object", "JCB per field")


def test_summary_questions_select_and_reject():
    objects, fovs = _acquisition()
    setup = _setup()
    validate_input_tables(objects, fovs=fovs, feature_cols=setup.columns)
    result = shared_report(objects, fovs, setup)
    only = result.document.summary(["unit"])
    assert "Foundation: why count fields" in only and "What is limiting" not in only
    with pytest.raises((KeyError, ValueError)):
        result.document.summary(["not_a_question"])


# --- Regressions from the adversarial review (docs/advanced/live/live_session.md) ---


def test_setup_refuses_declarations_the_workflows_would_skip():
    novelty = default_novelty(FEATURE_COLS)
    positive = PositiveControl({"condition": "drug"}, fovs_seen=4)
    control = {"condition": "control"}
    with pytest.raises(ValueError, match="novelty"):
        Setup(readout=READOUT, features=FEATURE_COLS, control=control, positive=positive)
    with pytest.raises(ValueError, match="features"):
        Setup(readout=READOUT, novelty=novelty)


def test_positive_control_keeps_the_declared_fov_identity():
    # Two wells per condition and repeat, each naming its positions s0..s3: the well is
    # part of the FOV identity, as the setup's group columns say.
    objects, fovs = _acquisition(n_fovs=8)
    index = fovs.groupby(["condition", "biological_repeat"]).cumcount()
    fovs = fovs.assign(well=np.where(index < 4, "w1", "w2"), pos=[f"s{i % 4}" for i in index])
    names = fovs.set_index(["condition", "biological_repeat", "image_file"])[["well", "pos"]]
    objects = objects.join(names, on=["condition", "biological_repeat", "image_file"])
    setup = _setup(
        novelty=default_novelty(FEATURE_COLS),
        positive=PositiveControl(
            {"condition": "drug"}, fovs_seen=5, pair_cols=("biological_repeat",)
        ),
        fov_col="pos",
        group_cols=("condition", "biological_repeat", "well"),
        acquisition_order_col=None,
        stage_cols=None,
    )
    assert "controls" in report(objects, fovs, setup).results


def test_an_empty_technical_repeat_column_derives_no_hierarchy_and_reports_none():
    objects, fovs = _acquisition()
    objects, fovs = objects.assign(technical_repeat=None), fovs.assign(technical_repeat=None)
    setup = _setup()
    assert setup.technical_col(fovs) is None
    assert setup.resolved_hierarchy(objects, fovs) is None
    result = report(objects, fovs, setup)
    assert "technical repeat" not in result.results["overview"].summary()
    assert (result.results["contrast"].table["permutation_unit"] == "field").all()
    session = live_session(setup)
    tables = LiveTables(session)
    first = fovs.iloc[[0]]
    update = tables.update(objects[objects["image_file"] == first["image_file"].iloc[0]], first)
    assert "technical_repeat" not in tables.key
    assert update is not None


def test_saved_figures_stay_in_the_folder_and_never_share_a_file(tmp_path):
    from morphocoverage.workflows import plots
    from morphocoverage.workflows.figures import _file_name

    objects, fovs = _acquisition(n_fovs=4, n_objects=5)
    objects = objects.rename(columns={"feature_a": "a/b", "feature_b": "../outside"})
    setup = Setup(readout="a/b", features=("a/b", "../outside"))
    folder = tmp_path / "figures"
    plots(objects, fovs, setup, features=["a/b", "../outside"], folder=folder)
    assert sorted(p.name for p in tmp_path.rglob("*.png")) == [".._outside.png", "a_b.png"]
    assert all(p.parent == folder for p in tmp_path.rglob("*.png"))
    taken: set[str] = set()
    names = [_file_name(name, taken) for name in ("x_1", "x_2", "x_1", "X_2", "")]
    assert names == ["x_1", "x_2", "x_1_2", "X_2_2", "feature"]
    # Characters Windows refuses in a file name (#478).
    assert [_file_name(name, taken) for name in ("a:b", "a?b", "p<q|")] == ["a_b", "a_b_2", "p_q_"]


def test_beyond_the_mean_says_not_significant_and_no_trend_from_two_repeats() -> None:
    # C16: "the same way in every repeat, not tested (fewer than 3 repeats)" read as a trend
    # from 2 repeats (a25); C2: "no difference" for "not significant" (a24).
    a25 = " ".join(_scenario_report("a25_mix_several_norm_cells_tech_fp_expl").summary().split())
    beyond = a25[a25.index("Beyond the mean") :]
    assert "differs beyond the mean" not in beyond
    assert "the same way in every repeat, not tested" not in beyond
    assert "in both repeats" in beyond
    a24 = _scenario_report("a24_expl_one_norm_image_none_fp_expl")
    text = " ".join(a24.summary().split())
    assert "no difference beyond the mean" not in text
    assert "no difference in the distributions" not in a24.document.headlines["conditions"]
    assert "beyond the mean (exploratory), not significant" in a24.document.headlines["conditions"]


def _limits(text: str) -> str:
    return " ".join(text[text.index("What can this report not tell?") :].split())


def test_the_closing_section_points_to_each_section_in_both_forms() -> None:
    """One line per limit pointing to its section, the reason only in the section (owner,
    2026-10-06; G3 had repeated the reasons in the short form)."""
    _, result = _report("a01_tagged_several_image_none_rare")
    reason = "each field holds one image, so a field holds a state or not"
    for detail in ("short", "full"):
        text = result.summary(detail=detail)
        limits = _limits(text)
        assert (
            "What is limiting my sampling? Answered in part: see “What limits my sampling?”."
            in limits
        )
        assert "Answered in part: see the Foundation." in limits
        assert reason not in limits
        assert reason in " ".join(text.split())  # said once, in its section
    assert "no conclusion possible here, see “Are there distinct groups of cells?”" in _limits(
        result.summary()
    )
    # The page leaves out what it cannot answer, so its closing card keeps the reasons.
    page = " ".join(result.document.limits(None, "short", pointers=False).split())
    assert reason in page


def test_the_design_sentence_follows_declared_experiments() -> None:
    """With ``Setup(experiment=...)`` an experiment may hold several controls (the ECM siRNA
    set): the design says the declared experiments, never "each with its own control"."""
    import numpy as np
    import pandas as pd

    layout = {
        "VEC": ["R1", "R2", "R3"],
        "THBS5": ["R1", "R2", "R3"],
        "V_SiNC": ["R4", "R5", "R6"],
        "V_SiA": ["R4", "R5", "R6"],
        "T_SiNC": ["R7", "R8", "R9"],
        "T_SiA": ["R7", "R8", "R9"],
    }
    rng = np.random.default_rng(5)
    rows = [
        {
            "condition": condition,
            "biological_repeat": repeat,
            "repeat_group": repeat,
            "image_file": f"{condition}_{repeat}_{field}.tif",
            "label_id": label,
            "area": 10 * np.exp(rng.normal(0, 0.3)),
        }
        for condition, repeats in layout.items()
        for repeat in repeats
        for field in range(3)
        for label in range(10)
    ]
    objects = pd.DataFrame(rows)
    fovs = objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    control = {"condition": {"VEC": ["THBS5"], "V_SiNC": ["V_SiA"], "T_SiNC": ["T_SiA"]}}
    sets = {c: "untransfected" if c in ("VEC", "THBS5") else "siRNA" for c in layout}
    texts = {}
    for name, extra in (("derived", {}), ("declared", {"experiment": sets})):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            setup = Setup(readout="area", control=control, observation_unit="cell", **extra)
            texts[name] = " ".join(report(objects, fovs, setup).summary("full").split())
    assert "Design: 3 sub-experiments, each with its own control in its own 3" in texts["derived"]
    assert "Design: 2 experiments as declared, in 3 biological repeats" in texts["declared"]
    assert "each with its own control" not in texts["declared"]
    # The q-values are said corrected within the declared experiment (owner, 2026-10-06).
    assert "Benjamini-Hochberg within the condition's experiment" in texts["declared"]
    assert "within the condition's sub-experiment" not in texts["declared"]
    assert "Benjamini-Hochberg within the condition's sub-experiment" in texts["derived"]


def _rare_target() -> RareTarget:
    return RareTarget(
        fov_incidence=0.2, detection_probability=0.95, min_fov_occurrences=1, phenotype="big"
    )


def test_i5_every_preset_is_printed_and_minimum_detection_reaches_the_report(monkeypatch):
    seen = {}
    assemble = document_module.microscopist_report

    def spy(**kwargs):
        seen.update(kwargs)
        return assemble(**kwargs)

    monkeypatch.setattr(document_module, "microscopist_report", spy)
    objects, fovs = _acquisition(n_fovs=6, n_objects=4)
    setup = _setup(stage_cols=None, minimum_detection=0.5)
    first = report(objects, fovs, setup)
    assert seen["minimum_detection"] == 0.5
    with pytest.raises(ValueError, match="minimum_detection"):
        _setup(minimum_detection=1.5)
    positive = _setup(
        novelty=default_novelty(FEATURE_COLS),
        positive=PositiveControl({"condition": "drug"}, fovs_seen=5),
        minimum_detection=0.8,
    )
    assert "fewer than 80% of its checks are recognized, a provisional threshold" in " ".join(
        positive.declaration()
    )
    rules = [line for line in setup.declaration() if line.startswith("Stopping rules:")]
    assert len(rules) == 1 and "(the default, rules=None" in rules[0]
    chosen = _setup(rules=(FixedFOVStrategy(4),)).declaration()
    assert any("fixed 4 fields [fixed_fov (target_fovs=4)] (rules)" in line for line in chosen)
    assert "5 random orders" in first.summary()
    # document() keeps the plan's settings sentence (the protocol_threshold preset) and the
    # report's.
    plan = optimise(objects, fovs, setup, **{**QUICK, "fov_counts": [2]}, protocol_threshold=0.8)
    merged = document(first, plan).summary()
    assert "(protocol_threshold, a provisional preset)" in merged
    assert "'Did I image enough?' replays each rule" in merged
    # benchmark: n_boot, min_fovs, the grids and the families' seed.
    captured = {}
    families = benchmarks_module.default_families

    def quick_families(readout, n_resamples=200, random_state=0):
        captured["random_state"] = random_state
        return families(readout, 100, random_state)[:1]

    monkeypatch.setattr(benchmarks_module, "default_families", quick_families)
    text = benchmark(
        objects,
        fovs,
        _setup(stage_cols=None, random_state=3),
        reservoir_fraction=0.25,
        n_splits=1,
        permuted_orders=1,
        n_boot=20,
        min_fovs=2,
    ).summary()
    text = " ".join(text.split())  # the settings are wrapped
    assert "from 20 bootstrap resamples (n_boot)" in text
    assert "rules evaluated from 2 fields on (min_fovs)" in text
    assert "JCB per object (averaging_cv 0.0025 to 0.4, 9 settings)" in text
    assert "resampling rules seeded with random_state 3" in text


def test_i7_the_report_clusters_the_declared_rare_label():
    objects, fovs = _acquisition(n_fovs=6, n_objects=4)
    objects = objects.assign(state=objects[READOUT] > objects[READOUT].quantile(0.9))
    setup = _setup(control=None, rare=_rare_target(), rare_label="state", stage_cols=None)
    result = report(objects, fovs, setup)
    clustering = result.results["rare_clustering"]
    assert clustering.settings["label_col"] == "state"
    assert clustering.settings["states"] == [True]
    profile = result.document.sections["profile"]
    assert "Are the state" in profile and result.document.inputs["profile"] == "given"
    assert "- State cells: clustered in a few fields" in result.document.short["profile"]
    assert "fov_clustering" in set(result.document.profile["source"])


def test_i8_document_refuses_parts_of_different_setups():
    first, other = _setup(), _setup(tolerances=(0.1,))
    with pytest.raises(ValueError, match="different Setups"):
        document(Report({}, None, first, source="s"), Plan({}, None, other, source="s"))
    # n_jobs changes no result, so parts differing only there merge (of one acquisition).
    merged = document(
        Report({}, None, first, source="s"), Plan({}, None, _setup(n_jobs=2), source="s")
    )
    assert merged.declaration == first.declaration()


def test_i13_the_unusual_labels_are_named_for_the_reader():
    objects, fovs = _acquisition(n_fovs=6, n_objects=4)
    result = report(objects, fovs, _setup(stage_cols=None, observation_unit="cell"))
    assert result.results["clustering"].settings["label_col"] == "unusual cells"
    assert "morphocoverage_unusual" not in result.summary()
    assert "Are the unusual cells spread over the fields?" in result.document.sections["profile"]


def test_i18_the_unusual_values_are_relative_to_the_control_of_their_repeat():
    # Plan v2 (owner, 2026-10-06): biological unusualness reads each value relative to the
    # control of its own repeat, so a shift of one repeat is no longer read as unusual and
    # the caution that the reference pools repeats has no object.
    objects, fovs = _acquisition(n_fovs=6, n_objects=4)
    result = report(objects, fovs, _setup(stage_cols=None))
    profile = result.document.sections["profile"]
    assert "pools the control cells of 2 repeats" not in profile
    declaration = " ".join(result.setup.declaration())
    assert "every value relative to the control of its repeat; exploratory" in declaration


def test_seed3_seed18_b12_embedding_only_gives_the_real_reason():
    objects, fovs, table = _one_per_field()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = report(objects, fovs, Setup(observation_unit="image"), feature_tables={"T": table})
        single = report(
            objects,
            fovs,
            Setup(control={"condition": "ctrl"}, observation_unit="image"),
            feature_tables={"T": table},
        )
    short = " ".join(alone.summary().split())
    # Plan v2 (owner, 2026-10-06): requested contrasts only, not yet supported by the report.
    assert "Do the conditions differ? — not applicable: no control is declared" in short
    assert "Did I image enough? — not applicable: no target declared; declare the" in short
    assert "fingerprint) or a labelled phenotype (rare with rare_label)" in short
    assert "unusual images not assessed without a control" in short
    # One image per field: the unusual images run (plan v2), only their clustering within
    # fields is said not to apply; the Foundation needs explainable features.
    short = " ".join(single.summary().split())
    assert "What limits my sampling? — unusual images" in short
    assert "cluster in a few fields is not applicable: each field holds one image" in short
    assert "Foundation. Why count fields? — not applicable: no explainable features" in short
    assert "unusual images on the 6 columns of T (each relative to its own control's mean" in short


def test_b8_b9_embedding_only_values_and_space_are_said_as_they_are():
    *_, result = _embedding_only(normalize="control_mean")
    full = " ".join(result.summary(detail="full").split())
    assert "Values: as given (not normalised)" not in full
    assert "Values: the other feature tables centred per biological repeat" in full
    # One table: its columns, not a weighted combined space.
    # Centred tables, against each own control: never "as normalised" (audit 10, B7, C11).
    space = "unusual cells on the 12 columns of DINO (centred per biological repeat, against "
    assert space in full
    assert "exploratory), no definition of new" in full
    assert "weighted combined space" not in full


def test_seed6_the_batch_line_says_unusual_observations_read_the_explainable_features():
    objects, fovs, table = _cells()
    objects["area"] = np.random.default_rng(1).normal(10, 1, len(objects))
    setup = Setup(
        readout="area",
        features=("area", "mitotic"),
        control={"condition": "ctrl"},
        normalize="control_mean",
        observation_unit="cell",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup, feature_tables={"DINO": table})
    full = " ".join(result.summary(detail="full").split())
    assert (
        "the centred map, the populations and the separation of the conditions read them, "
        "never a test" in full
    )


def test_b10_embedding_only_says_the_rows_across_experiments_are_not_tested():
    objects, fovs, tables = _several()
    setup = Setup(control=SEVERAL, master_control="cA", observation_unit="cell")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup, feature_tables={"DINO": tables["DINO"]})
    full = " ".join(result.summary(detail="full").split())
    assert "tested feature by feature only" not in full
    assert "there are no explainable features to test them on" in full


def test_b5_without_a_technical_repeat_the_fields_alone_are_resampled():
    objects, fovs, _ = _several()
    setup = Setup(readout="area", control={"condition": "cA"}, observation_unit="cell")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup)
    full = " ".join(result.summary(detail="full").split())
    assert "from resampling the fields as acquired" in full
    assert "resampling the technical repeats" not in full and "within wells" not in full


def test_item10_one_image_per_field_leaves_the_rare_clustering_out_of_question_3():
    import sys
    import warnings
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from _helpers_embedding import FEATURES, MITOTIC, _one_per_field

    from morphocoverage.workflows import Setup, report

    objects, fovs, table = _one_per_field()
    objects["mitotic"] = (np.random.default_rng(2).random(len(objects)) < 0.3).astype(int)
    common = {"control": {"condition": "ctrl"}, "observation_unit": "image"}
    rare = {"rare": MITOTIC, "rare_label": "mitotic"}
    explainable = Setup(readout="f1", features=FEATURES, **common, **rare)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for setup, tables in ((explainable, None), (Setup(**common, **rare), {"T": table})):
            short = " ".join(report(objects, fovs, setup, feature_tables=tables).summary().split())
            # Plan v2: “What limits my sampling?” runs on the images; only the clustering within
            # fields of the labelled state (and of the unusual images) is said not to apply.
            assert "or unusual images cluster in a few fields is not applicable" in short
            assert "spread like random images" not in short
