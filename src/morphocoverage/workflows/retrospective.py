"""``report``, ``optimise`` and ``benchmark``: the retrospective workflows on a new dataset.

Each takes the two linked tables (every acquired FOV, including empty ones,
and the observations) and a ``Setup``, runs the package's analyses in the
order of ``docs/advanced/report/questions.md`` and ``docs/advanced/optimise/optimise.md``, and
returns every result with a ``summary()`` in sentences:

- ``report`` (REPORT: the Foundation, then R1 to R8): fields against objects, the representation
  control, what each rule says, the sampling profile with rare-object
  clustering, the fields to inspect, each condition against the control, and the populations;
- ``optimise`` (OPTIMISE): how often ``k`` random fields preserve the
  readout in held-back fields, across samples, what the extra fields bought,
  how reliable each stopping rule was, more fields or more samples, and the
  order of acquisition;
- ``benchmark``: fields saved against a fixed field count at matched risk,
  for rule families swept over threshold grids (``retrospective.frontier``;
  defined in ``workflows.benchmarks`` and re-exported here).

Their scientific choices are the ``Setup``'s fields and the explicit
arguments; the few defaults they carry (``protocol_threshold``, ``alphas``,
the numbers of replayed orders, the benchmark's resamples and grids) are
printed in the summaries, and every random order, draw and resample is
seeded from ``Setup.random_state``. When the setup
asks for it, the observation table is normalised to the control condition's
mean, repeat by repeat (``Setup.prepared``), for the outcome criteria judged
on held-back fields, the condition contrast and the feature ranking; every
stopping rule and every other analysis reads the raw values, so a rule gives
the verdict here that it gives live. Each document opens with the setup's
declaration of what the acquisition was asked to preserve; every replay runs
under the objective made of the declared targets (``Setup.objective()``), and
``optimise`` and ``benchmark`` judge every declared criterion
(``Setup.criteria()``: the mean, the fingerprint, the labelled rare state) on
held-back fields. An analysis the declared analysis groups cannot support
(``group_cols`` that pool the repeats a comparison needs apart) says "not
assessed" and why. ``document`` merges a report and a plan of one setup
into the full microscopist's report, with the settings of both.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from functools import partial
from typing import Any

import pandas as pd

from .._checks import is_share
from .._integrity_tables import integrity_by_table
from .._progress import stage
from .._single_levels import single_levels
from .._unpaired_declared import INFLUENCE_KEY, INFLUENCE_UNDER_UNPAIRED
from ..feature_tables import any_explainable
from ..retrospective import (
    MicroscopistReport,
    Summary,
    inspect_fovs,
    protocol_reliability,
)
from ..retrospective.hierarchy import SamplingHierarchy
from ..sampling_unit import (
    fov_variability,
)
from ..schema import resolve_observation_unit
from ..sufficiency import sufficiency_report
from ._document import (
    assemble,
    no_hierarchy_reasons,
    plan_settings,
    protocol_reason,
    report_settings,
    with_reasons,
    with_settings,
)
from ._embedding_report import embedding_plan, embedding_report, plan_document
from ._feature_space import (
    attached,
    copy_tables,
    novelty_space,
)
from ._fingerprint_space import fingerprint_space
from ._label_control import label_control
from ._one_per_field import field_setup, listed_once, one_per_field, one_per_field_reasons
from ._pairing import paired_inputs, pairing_said, unused_control, with_folder_labels
from ._precision_now import precision_now
from ._report_steps import (
    check_criteria,
    comparisons,
    effect_in_plan,
    overview,
    positive_control,
    rebuilt_embedding_report,
    reliability,
    replay_results,
    report_document,
    said_as_run,
    unknown_empty_sufficiency,
)
from ._result_influence import influence_on_result, with_result_influence
from ._results import (
    CALIBRATION_SHORT,
    CALIBRATION_TITLE,
    PLAN_QUESTIONS,
    REPORT_ORDERS,
    REPORT_QUESTIONS,
    Plan,
    Report,
)
from ._sampling_unit import refuse_rows, with_sampling_unit
from ._setup_parts import planning_jobs, report_jobs, with_own_workers
from ._shared import (
    check_workflow_inputs,
    control_checks,
    named_columns,
    rare_clustering,
    replay_rules,
    report_only,
    reservoir_sizes,
    sufficiency_rules,
)
from ._shared import orders as _orders
from ._source import (
    labelled_by_position,
    rows_identity,
    same_source,
    source_identity,
    tables_source,
)
from ._unpaired_screen import unpaired_said
from .benchmarks import Benchmark, Family, benchmark, default_families
from .setup import Setup


@with_own_workers
def report(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    setup: Setup,
    *,
    integrity: bool = False,
    feature_tables: Mapping[str, pd.DataFrame | tuple[pd.DataFrame, str]] | None = None,
    fovs_from_observations: bool = False,
) -> Report:
    """REPORT on a finished acquisition: what can be trusted, and what cannot.

    Runs, as the setup allows: ``fov_variability`` and, with a control,
    ``object_rule_check`` (the Foundation); ``representation_control`` with a positive
    control and a definition of new (R1), its fields paired within each repeat
    unless ``PositiveControl.pair_cols`` says otherwise; ``sufficiency_report``
    for the setup's rules in the recorded order and ``REPORT_ORDERS`` random
    orders seeded from ``random_state``, with next-field novelty when
    ``novelty`` is set (R2, R3); ``unusual_objects`` and ``fov_clustering``
    with a control and features, and ``fov_clustering`` of the declared rare
    phenotype's ``rare_label`` (R4); ``inspect_fovs`` (R5);
    ``condition_contrast`` when the control is
    declared by condition and the FOV table holds other conditions, and
    with several declared features ``feature_ranking``, the gated ranking
    that chooses what ``plots`` draws by default (R7). The contrast and the
    ranking read the raw values and give their tests raw and normalised to the control of
    the same repeat (owner, 2026-10-05); what else reads the normalised values is listed
    once, in ``_contrasts.normalised_readers``. The analyses
    against the control need the control's columns (and, for the contrast, the
    condition and the repeat) kept apart by the analysis groups; with
    ``group_cols`` that pool them they are "not assessed", with the reason.

    With ``integrity=True`` (opt-in) the overview also reports the exact
    data-integrity checks (``integrity_checks``: copied, reordered or scaled
    fields, repeated blocks and field summaries) on every declared column.

    ``feature_tables`` are other feature tables for the same observations, by name, each a
    DataFrame (non-explainable, a DINO embedding, owner 2026-10-05) or ``(DataFrame,
    "explainable" or "non-explainable")`` (owner, 2026-10-06), checked and attached
    (``attach_feature_tables``). An explainable table's columns are explainable features,
    tested one by one. The others are never tested feature by feature; they join the maps, the
    populations (in each table and in the weighted combined space, ``_feature_space``), the
    copy checks (on each table apart) and their own fingerprints, never novelty or unusual
    observations (owner, 2026-10-06); the report's ``setup`` names them.

    ``fovs_from_observations=True`` says that ``fovs`` was rebuilt from the observations
    (``schema.fov_table_from_observations``), no acquisition's FOV table (Spec ADR 0007 T5):
    the data check warns as without one, the overview says the fields acquired empty are
    unknown (never none), every answer is read with the note that the effort is undercounted,
    and ``settings["fovs_from_observations"]`` records it. A FOV table given is unchanged.

    ``fovs=None``: the tables have no list of fields. The sampling unit is then the field or
    the column ``Setup(fov_col=...)`` names, and each row when there is neither (a western
    blot): ``settings["sampling_unit"]`` and the notes say so (``_sampling_unit``).

    When row labels (the index) of ``objects`` repeat, the results aligned with its rows (the
    populations, the unusual observations) are labelled by position, as
    ``objects.reset_index(drop=True)`` is, and ``settings["rows_by_position"]`` says so.
    """
    objects, fovs, *_ = sampled = with_sampling_unit(objects, fovs, setup, fovs_from_observations)
    # Paired by repeat group; without, what needs no pairing runs and says why (#617).
    paired = paired_inputs(objects, fovs, setup, feature_tables)
    objects, fovs, given, setup = paired[:4]
    # Explainable tables hold declared features: the data are checked once they are attached.
    now, first = not any_explainable(given), sampled.objects
    rebuilt = {"fovs_from_observations": True} if sampled.rebuilt else {}
    vet = partial(check_workflow_inputs, warn=False, **rebuilt)  # refused or checked
    objects, fovs, data_check = vet(objects, fovs, setup, tables_given=feature_tables, check=now)
    source, rows = source_identity(*sampled[:2]), rows_identity(first)
    objects, setup, tables = attached(objects, fovs, setup, given)
    if not now:
        data_check = vet(objects, fovs, setup)[2]
    objects, fovs, single = single_levels(objects, fovs, setup)  # 82
    single |= sampled.settings | labelled_by_position(first) | tables_source(feature_tables)
    if setup.embedding_only:  # the other tables alone (owner, 2026-10-06)
        alone = embedding_report(objects, fovs, setup, data_check, tables, integrity, paired)
        return replace(rebuilt_embedding_report(alone, single, **rebuilt), source=source, rows=rows)
    # One observation per field: the rows are read as fields, new judged across fields (plan v2).
    per_field = not one_per_field(objects, fovs, setup)
    reasons: dict[str, str] = {} if per_field else one_per_field_reasons(setup)
    declared, setup = setup, setup if per_field else field_setup(setup)
    results: dict[str, Any] = {}
    results["overview"] = overview(objects, fovs, setup, data_check, tables, **rebuilt)
    results["variability"] = fov_variability(objects, fovs, feature=setup.readout, **setup.common)
    prepared = setup.prepared(objects, fovs)
    # The definition of new reads the normalised values when normalize is declared (plan v2).
    novel = prepared if setup.normalize is not None else objects
    if setup.reference_control is not None:
        results.update(control_checks(objects, fovs, setup, reasons, per_field, prepared))
    if setup.positive is None and setup.rare_label is not None:
        # The labelled rare state is a positive control of its own (owner, 2026-10-02).
        results["label_control"] = label_control(objects, fovs, setup)
    # "New" is judged on the declared features alone, whatever the tables (owner, 2026-10-06).
    space = novelty_space(setup)
    if setup.positive is not None and setup.novelty is not None:  # judged where novelty is
        results["controls"] = positive_control(novel, fovs, setup, space)
    if integrity:  # on each feature table apart, the union said (owner, 2026-10-06)
        tables_read = copy_tables(setup)
        results["integrity"] = integrity_by_table(objects, fovs, tables=tables_read, **setup.common)
    if setup.rare_label is not None:
        results["rare_clustering"] = rare_clustering(objects, fovs, setup)
    gaps = comparisons(objects, fovs, setup, prepared, reasons, results, paired)
    enough = _sufficiency(objects, fovs, setup, space)
    if enough is not None:  # fields without observations unknown when rebuilt (bq B2)
        results["sufficiency"] = report_only(unknown_empty_sufficiency(enough, **rebuilt), setup)
        each = results.get("enough_features")
        judged = [setup.readout] if each is None else list(each.contrasts)
        results["precision_now"] = precision_now(objects, fovs, setup, judged)
    results["inspection"] = _inspection(novel, objects, fovs, setup, space, results, per_field)
    settings = {
        "recorded_order": setup.acquisition_order_col is not None,
        "permuted_orders": REPORT_ORDERS,
        "random_state": setup.random_state,
        "fovs_from_observations": sampled.rebuilt,
        **(single | unpaired_said(results)),  # an unpaired design screened (owner, 2026-12-12)
    }
    declared = pairing_said(paired, declared, settings, reasons, "contrast" in results)
    said_as_run(reasons, paired.refused, results)
    with_folder_labels(results, paired.pairing)
    now_read, unused = sampled.now(objects, fovs), unused_control(paired)
    document = report_document(results, setup, per_field, reasons, gaps, now_read, unused)
    return Report(results, document, declared, reasons, settings, source, rows)


def _sufficiency(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, space: tuple[Any, list[str]]
) -> Any:
    """R2, R3: the setup's rules in the recorded and the report's random orders, with
    next-field novelty when ``novelty`` is set; ``None`` without a rule or a definition of
    new (``tolerances=()`` without novelty: nothing to judge)."""
    stage("reading the stopping rules and the fields to look at")
    combined, novelty_cols = space
    novelty = setup.novelty
    rules, novelty_target = sufficiency_rules(setup)
    if novelty is None:
        novelty_target = None
    if not (rules or novelty is not None):
        return None
    return sufficiency_report(
        objects,
        fovs,
        # The rules read the same columns, and the same raw values, in report,
        # optimise, benchmark and live.
        feature_cols=list(dict.fromkeys([*setup.columns, *(novelty_cols if novelty else [])])),
        strategies=rules,
        objective=setup.objective(),
        # sufficiency_report seeds a permutation by its order's seed alone.
        orders=_orders(setup, permuted=REPORT_ORDERS, dispersed=0, seed_permuted=True),
        novelty=combined if novelty is not None else None,
        novelty_target=novelty_target,
        few_fovs=setup.resolved_few_fovs if novelty is not None else None,
        # Setup refuses a calibration without novelty: the prediction it checks.
        calibration=setup.calibration if novelty is not None else None,
        acquisition_order_col=setup.acquisition_order_col,
        # "New" is judged on the declared features only, as in the controls and the
        # inspection; the rules read the readout.
        novelty_cols=novelty_cols if novelty is not None else None,
        # The order check beside every stop: the readout against order and stage.
        readout=setup.readout,
        stage_cols=setup.stage_cols,
        n_jobs=report_jobs(setup),
        **setup.common,
    )


def _inspection(
    novel: pd.DataFrame,
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    space: tuple[Any, list[str]],
    results: dict[str, Any],
    per_field: bool,
) -> Any:
    """R5: the fields to inspect, every reason at once: new states on the declared
    features, influence, empty or crowded fields and stage neighbours on the readout."""
    combined, novelty_cols = space
    judged = setup.novelty is not None and bool(setup.features)
    # With a contrast, a field's influence is on the result (the repeat means the paired
    # test compares, on the values it compares, _result_influence); without one, on the
    # field-weighted mean.
    on_result = influence_on_result(results.get("contrast"))
    unpaired = results.get("unpaired") is not None  # no result within a repeat (Spec ADR 0017)
    inspection = inspect_fovs(
        novel,
        fovs,
        feature_cols=[setup.readout],
        summaries=[] if on_result or unpaired else [Summary(setup.readout, "mean")],
        novelty=combined if judged else None,
        novelty_cols=novelty_cols if judged else None,
        stage_cols=setup.stage_cols,
        label_col=setup.rare_label,
        **setup.common,
    )
    if on_result:
        inspection = with_result_influence(inspection, objects, fovs, results["contrast"], setup)
    if unpaired:
        said = {**inspection.settings, INFLUENCE_KEY: INFLUENCE_UNDER_UNPAIRED}
        inspection = replace(inspection, settings=said)
    if not per_field:  # one per field: a field the acquisition names is not listed again
        inspection = listed_once(inspection, results["acquisition"], setup)
    return inspection


def optimise(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    *,
    fov_counts: Sequence[int],
    reservoir_fraction: float,
    n_splits: int = 5,
    draws: int = 50,
    permuted_orders: int = 10,
    dispersed_orders: int = 5,
    protocol_threshold: float = 0.9,
    redundancy_bins: Sequence[float] | None = None,
) -> Plan:
    """OPTIMISE: what the next experiment should do, from what this one preserved.

    ``fov_counts`` are the numbers of fields to judge (for example
    ``[2, 4, 8, 12]``) and ``reservoir_fraction`` the share of each group's
    fields held back as the reference, a design choice with no default. Runs
    ``sampling_reliability`` with one curve per declared criterion (each
    tolerance of the readout's mean, each fingerprint criterion, the labelled
    rare state) (P1), ``protocol_reliability`` across samples when a hierarchy
    is declared or derived from a ``technical_repeat`` column and every sample
    and stratum is an analysis group (P2), with a control ``effect_preservation``: how many
    fields a side keep the readout's difference from it (P1), a replay of the setup's rules
    against the same held-back fields for their calibration and adequacy points
    (P3 to P6), ``order_efficiency`` and, with ``redundancy_bins``,
    ``redundancy_distance`` when stage coordinates are set (P7, P8), and
    ``effort_projection`` with that hierarchy (P10: more fields, or more
    technical repeats?). The outcome criteria read the normalised values when
    ``normalize`` is set; the rules, the effort projection and the redundancy
    distance read the raw values. ``protocol_threshold`` (default 0.9, a
    provisional preset) is the share of random acquisitions of ``k`` fields
    that must preserve a criterion for a sample to count as adequately
    represented; the summary prints it. A count of fields is a recommendation
    only once it holds on samples it was not chosen on.
    """
    given_tables = refuse_rows(objects, fovs, "optimise")
    # Paired by repeat group; a declared target that needs pairing is refused without (#617).
    objects, fovs = paired_inputs(objects, fovs, setup, strict=True)[:2]
    objects, fovs, _ = check_workflow_inputs(objects, fovs, setup)
    source = source_identity(*given_tables)
    if not is_share(protocol_threshold, closed_high=True):  # read even where no hierarchy runs it
        raise ValueError(
            f"protocol_threshold must be a share in (0, 1], not {protocol_threshold!r}"
        )
    # One observation per field: the field version of new, as the report and the estimator
    # read it (plan v2); the Plan keeps the declared Setup.
    declared, setup = setup, field_setup(setup) if one_per_field(objects, fovs, setup) else setup
    hierarchy = setup.resolved_hierarchy(objects, fovs)
    strata = setup.resolved_effort_strata(fovs)
    prepared = setup.compared_values(objects, fovs)
    # A wide table's fingerprint on its first components, as the report reads it.
    space = fingerprint_space(prepared, fovs, setup)
    criteria = check_criteria(space)
    reasons: dict[str, str] = {}
    judged = (criteria, fov_counts, reservoir_fraction, n_splits, draws)
    results: dict[str, Any] = {"reliability": reliability(prepared, fovs, setup, *judged)}
    results.update(effect_in_plan(objects, fovs, setup, *judged[1:]))
    _protocol(fovs, setup, hierarchy, strata, protocol_threshold, results, reasons)
    if not setup.stopping_rules():  # no readout, no rule (owner, 2026-10-06)
        return replace(embedding_plan(objects, fovs, setup, results, reasons, space), source=source)
    replay = replay_rules(
        objects,
        prepared,
        fovs,
        setup,
        strategies=list(setup.stopping_rules()),
        criteria=criteria,
        reservoir_fraction=reservoir_fraction,
        orders=_orders(setup, permuted_orders, dispersed_orders),
        acquisition_order_col=setup.acquisition_order_col,
        stage_cols=setup.stage_cols,
        n_splits=n_splits,
        random_state=setup.random_state,
        incremental=True,
        n_jobs=planning_jobs(setup),
    )
    results.update(replay_results(objects, fovs, setup, replay, redundancy_bins, hierarchy, strata))
    document = assemble(
        {k: v for k, v in results.items() if k != "calibration"}, setup, setup is declared
    )
    settings = {
        "protocol_threshold": protocol_threshold,
        "reservoir_fraction": reservoir_fraction,
        "n_splits": n_splits,
        "draws": draws,
        "random_state": setup.random_state,
        "reservoir_fovs": reservoir_sizes(replay),
        "recorded_order": setup.acquisition_order_col is not None,
        "permuted_orders": permuted_orders,
        "dispersed_orders": dispersed_orders if setup.stage_cols is not None else 0,
        "columns": named_columns(objects, fovs, setup),
    }
    unit = resolve_observation_unit(setup.observation_unit)[0]
    document = plan_document(document, reasons, setup, space, (objects, fovs), unit)
    return Plan(results, document, declared, reasons, settings, source)


def _protocol(
    fovs: pd.DataFrame,
    setup: Setup,
    hierarchy: SamplingHierarchy | None,
    strata: Sequence[str],
    threshold: float,
    results: dict[str, Any],
    reasons: dict[str, str],
) -> None:
    """P2: protocol reliability across samples, added to ``results`` (in place), when the
    hierarchy's samples and the strata are analysis groups; else why not, in ``reasons``."""
    if hierarchy is None:
        reasons.update(no_hierarchy_reasons(setup, fovs))
        return
    groups = results["reliability"].group_cols
    reason = protocol_reason(hierarchy, strata, groups)
    if reason is not None:
        reasons["next_time"] = reason
        return
    results["protocol"] = protocol_reliability(
        results["reliability"],
        hierarchy,
        threshold=threshold,
        strata=strata,
        random_state=setup.random_state,
    )


def _same_setup(first: Setup, other: Setup) -> bool:
    """Whether two setups declare the same analysis (``n_jobs`` changes no result)."""
    return all(
        _same_value(getattr(first, f.name), getattr(other, f.name))
        for f in fields(Setup)
        if f.name != "n_jobs"
    )


def _same_value(first: Any, other: Any) -> bool:
    """Whether two values of a Setup field are the same: a contrast table by its values
    (``DataFrame.equals``), since a DataFrame's ``==`` has no truth value (#551)."""
    if isinstance(first, pd.DataFrame) or isinstance(other, pd.DataFrame):
        return (
            isinstance(first, pd.DataFrame)
            and isinstance(other, pd.DataFrame)
            and first.equals(other)
        )
    return bool(first == other)


def _check_parts(parts: tuple[Report | Plan, ...]) -> None:
    """The parts ``document`` merges: results of ``report``/``optimise``, at most one of each,
    of one setup and of one acquisition (the digest of the tables each was computed on)."""
    for part in parts:
        if not isinstance(part, Report | Plan):
            raise TypeError("document takes the results of report() and optimise()")
    for kind in (Report, Plan):
        if sum(isinstance(part, kind) for part in parts) > 1:
            raise ValueError(
                f"document takes one report and one plan; got several {kind.__name__} "
                "results: merge only the parts of one acquisition"
            )
    for part in parts[1:]:
        if not _same_setup(parts[0].setup, part.setup):
            raise ValueError(
                "document merges parts of one setup: these were computed under different "
                "Setups, so one declaration cannot describe them; run report and optimise "
                "with the same Setup"
            )
    for part in parts[1:]:
        if not same_source(parts[0].source, part.source):
            raise ValueError(
                "document merges parts of one acquisition: these were computed on different "
                "observation or FOV tables (or one records no source), so the answers would "
                "describe different data; run report and optimise on the same tables"
            )


def document(*parts: Report | Plan) -> MicroscopistReport:
    """The full microscopist's report from a ``report`` and a ``plan`` of the same data.

    Every part must come from one setup (``n_jobs`` aside): the declaration
    printed first is the one every answer was computed under. The settings
    sentence of each part is kept among the closing notes.
    """
    if not parts:
        raise ValueError("document takes the results of report() and optimise()")
    _check_parts(parts)
    merged: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    sentences: list[str] = []
    for part in parts:
        clash = sorted(set(merged) & set(part.results))
        if clash:
            raise ValueError(f"document found the same analysis in two parts: {clash}")
        merged.update(part.results)
        reasons.update(part.not_assessed)
        if isinstance(part, Report):  # "" when nothing is to say (#724)
            sentences.append(report_settings(part.settings))
        elif "random_state" in part.settings:
            sentences.append(plan_settings(part.settings))
    merged_document = with_reasons(assemble(merged, parts[0].setup), reasons)
    return with_settings(merged_document, [said for said in sentences if said])


__all__ = [
    "CALIBRATION_SHORT",
    "CALIBRATION_TITLE",
    "PLAN_QUESTIONS",
    "REPORT_ORDERS",
    "REPORT_QUESTIONS",
    "Benchmark",
    "Family",
    "Plan",
    "Report",
    "benchmark",
    "default_families",
    "document",
    "optimise",
    "report",
]
