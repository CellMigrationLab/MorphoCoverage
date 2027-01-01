"""Steps of ``report`` and ``optimise`` (private; split out of ``workflows.retrospective``):
the dataset overview, the positive control, the questions between the conditions, the
report's document, the targets ``optimise`` can judge, its sampling reliability and the
analyses of its replay.

Shared-private: used by ``workflows.retrospective``. The steps that call an analysis tests
replace there (``sufficiency_report``, ``protocol_reliability``, ``inspect_fovs``) stay in
that module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import pandas as pd

from .._acquisition_scope import REBUILT_LIMIT, with_scope
from .._condition_ids import PairingRefused
from .._parallel import one_beside
from .._progress import stage
from .._single_values import SINGLE_VALUES
from .._too_few import none_run
from .._unpaired_declared import UNPAIRED_DESIGN
from ..embedding import kept_from, with_maps
from ..metadata import CONDITION_COLUMN, MORPHOBRICKS_GROUP_COLUMNS, REPEAT_COLUMN
from ..retrospective import (
    EffectPreservation,
    MicroscopistReport,
    RepresentationControl,
    adequacy_points,
    dataset_overview,
    effect_preservation,
    effort_projection,
    order_efficiency,
    redundancy_distance,
    representation_control,
    sampling_reliability,
    stopping_calibration,
)
from ..retrospective.hierarchy import SamplingHierarchy
from ..retrospective.overview import with_unknown_empty
from ..sampling_unit._discovery_ranking import none_screened
from ..sufficiency_tables import enough_table
from ._acquisition_block import acquisition_in_report, gap_moved, with_acquisition
from ._acquisition_gap import with_gap_caution, with_gaps
from ._answers import answers_in_report
from ._contrasts import experiments
from ._distribution import distribution_by_feature
from ._document import assemble, with_reasons
from ._enough_features import enough_by_feature, every_contrast, in_order
from ._enough_targets import NO_TARGET, fingerprint_precision
from ._feature_space import (
    analysed_tables,
    centring_line,
    separation_in_report,
    table_columns,
    table_lines,
)
from ._missing_features import missing_notes
from ._normalised import not_assessed_note
from ._pairing import Paired, screen_inputs, screen_reason, screen_recorded
from ._populations import populations_in_report
from ._precision_now import precision_now
from ._rare_share import unlabelled_note
from ._sampling_unit import UNIT_KEY, SampledTables, no_field, with_unit_note, without_field_results
from ._setup_parts import planning_jobs, report_jobs
from ._shared import conditions, pooled_columns
from ._similarity import similarity_in_report
from ._unpaired_answer import (
    unpaired_in_report,
    with_one_test,
    with_split_folders,
    with_split_folders_recorded,
    with_unpaired,
    with_unpaired_evidence,
)
from ._unpaired_screen import described_only, unpaired_design, unpaired_screen
from ._unshared_repeats import unshared_in_report, with_unshared
from ._whole_table import parts_in_report, whole_table_in_report
from .setup import Setup

# What the exploratory screen of unpaired tables computes (``comparisons``).
SCREENED = ("contrast", "discovery", "ranking", "enough_features", "distribution")


def overview(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    data_check: Any,
    tables: Any,
    fovs_from_observations: bool = False,
) -> Any:
    """What the tables hold, with the data check, the feature tables and the controls; a FOV
    table rebuilt from the observations said so (``fovs_from_observations``)."""
    counted = dataset_overview(
        objects,
        fovs,
        feature_cols=setup.columns,
        normalized=setup.normalized_sentence(fovs, objects),
        control=setup.single_control,
        data_check=data_check,
        feature_tables=table_lines(setup, tables, centring_line(objects, fovs, setup)),
        control_experiments=experiments(setup),
        **setup.common,
    )
    # Which fields were acquired empty is unknown, never none (Spec ADR 0007 T5; bq B2).
    return with_unknown_empty(counted) if fovs_from_observations else counted


def unknown_empty_sufficiency(sufficiency: Any, fovs_from_observations: bool = False) -> Any:
    """``sufficiency``, and on a FOV table rebuilt from the observations (review bq B2) its
    fields without observations of each group unknown, ``pd.NA`` in ``next_fov``'s
    ``fovs_without_observations``, never 0 (every rebuilt field holds an observation), with
    ``next_fov``'s and ``enough``'s provenance said (``with_scope``: ``acquisition_scope``,
    #688), and its answers counting fields with observations, not fields acquired (#731)."""
    frame = sufficiency.next_fov
    if not fovs_from_observations:
        return sufficiency
    if "fovs_without_observations" in frame.columns:
        frame = with_scope(frame, True, "fovs_without_observations")
    enough = sufficiency.enough
    if len(enough):
        enough = enough_table(
            sufficiency.final, sufficiency.stops, list(sufficiency.group_cols), rebuilt=True
        )
    return replace(sufficiency, next_fov=frame, enough=enough, fovs_from_observations=True)


def rebuilt_embedding_report(
    report: Any, single: Mapping[str, str] | None = None, fovs_from_observations: bool = False
) -> Any:
    """An embedding-only ``report``, and on a FOV table rebuilt from the observations its
    overview's acquired-empty count unknown (``with_unknown_empty``), the note every answer is
    read with (``REBUILT_LIMIT``) and ``settings["fovs_from_observations"]``, as the report
    with features has them (review bq B2: the public report API keeps the provenance);
    ``settings["fovs_from_observations"]`` is there either way, ``False`` with a FOV table.
    ``single``: the levels read as ``single`` (``_single_levels.single_levels``), recorded in
    the settings as the report with features records them (review ci, F1)."""
    settings = {
        **(single or {}),
        **report.settings,
        "fovs_from_observations": bool(fovs_from_observations),
    }
    report = replace(report, document=with_unit_note(report.document, settings.get(UNIT_KEY)))
    if not fovs_from_observations:
        return replace(report, settings=settings)
    results = {**report.results, "overview": with_unknown_empty(report.results["overview"])}
    document = replace(report.document, notes=(REBUILT_LIMIT, *report.document.notes))
    return replace(report, results=results, document=document, settings=settings)


def positive_control(
    novel: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, space: tuple[Any, list[str]]
) -> Any:
    """R1: the positive control's fields against the reference, on the definition of new
    and the columns it reads (``space``)."""
    combined, novelty_cols = space
    positive = setup.positive
    assert positive is not None
    return representation_control(
        novel,
        fovs,
        feature_cols=novelty_cols,
        novelty=combined,
        control=RepresentationControl(
            positive=positive.selector,
            reference=setup.reference_control,
            planted_objects=positive.planted_objects,
        ),
        pair_cols=list(positive.resolved_pair_cols(fovs)),
        fovs_seen=positive.fovs_seen,
        draws=positive.draws,
        random_state=setup.random_state,
        fov_col=setup.fov_col,
        observation_unit=setup.observation_unit,
        n_jobs=report_jobs(setup),
        # Group columns beyond condition and repeat (a well, say) still name the FOV.
        identity_cols=[c for c in (setup.group_cols or ()) if c not in MORPHOBRICKS_GROUP_COLUMNS],
        # The leave-one-field-out rates within the inspection's analysis groups.
        lofo_group_cols=setup.common["group_cols"],
    )


def _screen_run(results: Mapping[str, Any]) -> bool:
    """Whether the cell-level screen was run for any feature (the readout's, without a
    discovery), not left out everywhere for too few values."""
    discovery = results.get("discovery")
    if discovery is not None and len(discovery.tests):
        return not none_screened(discovery.tests)
    return not none_run(results["contrast"].cells)


def said_as_run(
    reasons: dict[str, str], refused: PairingRefused | None, results: Mapping[str, Any]
) -> None:
    """The conditions' reason in place: never "exploratory screen only" (``screen_reason`` of
    ``refused``) where too few values left the screen run for no feature."""
    if refused is None or "contrast" not in results or _screen_run(results):
        return
    if reasons.get("conditions") == screen_reason(refused):
        reasons["conditions"] = described_only(refused)


def comparisons(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    prepared: pd.DataFrame,
    reasons: dict[str, str],
    results: dict[str, Any],
    paired: Paired | None = None,
) -> list[dict]:
    """The conditions compared, the acquisition, every feature's and table's answers, the
    fingerprint's precision, the populations, how precise each mean is now, what the report
    answers of each result (``_answers``) and how similar the conditions are, added to
    ``results`` (in place); returns the controls apart in intensity. The populations, often the
    longest step, are found beside the others, in a worker process when the report has several."""
    # “Are there distinct groups of cells?”: populations on every condition pooled, then their
    # enrichment. The tables centred per repeat with normalize, as the features are divided.
    analysed = analysed_tables(prepared, fovs, setup)
    stage(f"looking for groups of {setup.unit_words}")
    with one_beside(report_jobs(setup)) as start:
        given = analysed, fovs, setup, objects
        populations = start(with_maps, populations_in_report, *given)
        gaps, contrasts = _compared(objects, fovs, setup, reasons, results, paired)
        results["populations"] = kept_from(populations())  # the page shows their maps
    # Per feature table, how far the conditions separate (descriptive, owner 2026-10-05).
    results["separation"] = separation_in_report(analysed, fovs, setup, raw=objects)
    each = results.get("enough_features")
    ranked = in_order(setup.columns, results.get("discovery"))
    judged = [setup.readout] if each is None else ranked
    results["precision_now"] = precision_now(objects, fovs, setup, judged)
    results["answers"] = answers_in_report(results, objects, fovs, setup, contrasts)
    results["similarity"] = similarity_in_report(
        objects, fovs, setup, paired, results.get("discovery")
    )
    return gaps


def _compared(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    reasons: dict[str, str],
    results: dict[str, Any],
    paired: Paired | None,
) -> tuple[list[dict], dict[str, Any]]:
    """``comparisons`` but the populations and the separation, and each feature's contrast when
    it reads these very tables. When the repeats could not be
    paired (``paired``, the
    workflow's inputs), the conditions and each feature's answers read the tables and the
    Setup of the exploratory screen (``_pairing.screen_inputs``, owner decision 68), the rest
    the tables as run; so do they when the repeats were paired but none holds a condition and
    its control (``_unpaired_screen``, owner decision of 12 December 2026)."""
    # The tests read the raw values and normalise to each condition's own control
    # themselves, so their raw columns are raw (owner, 2026-10-05); the populations read
    # the figures' values.
    screen = None if paired is None else screen_inputs(paired, objects, fovs, setup)
    read = (objects, fovs, setup) if screen is None else screen[:3]
    found = conditions(*read, reasons)
    design = unpaired_design(paired, found) if screen is None else None
    if design is not None and paired is not None:
        # Paired, yet no repeat holds a condition and its control: the screen runs too
        # (owner decision of 12 December 2026, #708 “What did the extra fields buy?”).
        screen = unpaired_screen(paired, design, read, reasons)
        if screen is not None:
            read = screen[:3]
            found = conditions(*read, reasons)
    results.update(found)
    said_as_run(reasons, design, results)
    gaps = with_gaps(results, objects, fovs, setup)  # several controls apart in intensity
    gap_moved(results)  # said in the acquisition block, beside the fields far from their group
    results["acquisition"] = acquisition_in_report(objects, fovs, setup)
    contrasts = {}
    if "contrast" in results:
        # “Did I image enough?” for every feature alike: the report is neutral (owner, 2026-10-01).
        contrasts = every_contrast(*read, results.get("discovery"))
        results["enough_features"] = enough_by_feature(contrasts, results.get("discovery"))
        results["distribution"] = distribution_by_feature(*read)
    unpaired = unpaired_in_report(paired, objects, fovs, setup)
    if unpaired is not None:  # the declared unpaired design (Spec ADR 0017)
        results["unpaired"] = unpaired
    if screen is not None:  # the same fields, the folder label under the screen's column
        screen_recorded(results, SCREENED, results["overview"], screen[3])
        with_unpaired_evidence(results)
        with_one_test(results)
        with_split_folders_recorded(results, paired)
    elif found:  # the conditions sharing no repeat with their control (owner, 2026-12-23)
        results["unshared"] = unshared_in_report(paired, found["contrast"], *read)
    # Every other table tested whole, beside the features (owner, 2026-10-06).
    results["whole_table"] = whole_table_in_report(objects, fovs, setup)
    results["whole_parts"] = parts_in_report(objects, fovs, setup)
    if setup.fingerprint:
        results["fingerprint_precision"] = fingerprint_precision(objects, fovs, setup)
    return gaps, contrasts if screen is None else {}


def report_document(
    results: dict[str, Any],
    setup: Setup,
    per_field: bool,
    reasons: dict[str, str],
    gaps: list[dict],
    tables: SampledTables,
    unused: str | None = None,
) -> MicroscopistReport:
    """The report's document: the assembled answers, the reasons, the acquisition block and
    the note on unlabelled observations; with a FOV table rebuilt from the observations, the
    note every answer is read with that the effort is undercounted (``REBUILT_LIMIT``).
    ``unused``: ``_pairing.unused_control``."""
    without_field_results(results, tables.said)
    document = assemble(results, setup, per_field, not no_field(tables.said), unused)
    if tables.rebuilt:  # said where the answers are, as the data check says it
        document = replace(document, notes=(*document.notes, REBUILT_LIMIT))
    document = with_unpaired(with_reasons(document, reasons), results.get("unpaired"))
    document = with_split_folders(document, results.get("contrast"))
    document = with_unshared(document, results.get("unshared"))
    document = with_gap_caution(document, gaps)
    document = with_acquisition(document, results.get("acquisition"), gaps)
    # What missing values take out of the analyses reading every feature (owner, 2026-12-22).
    document = replace(document, notes=(*document.notes, *missing_notes(*tables[:2], setup)))
    lost = not_assessed_note(setup, *tables[:2])
    if lost:
        document = replace(document, notes=(*document.notes, lost))
    unlabelled = unlabelled_note(tables[0], setup)
    if unlabelled:
        # Said once, where the label is used: the notes every answer is read with.
        document = replace(document, notes=(*document.notes, unlabelled))
    single = bool(results["overview"].settings.get(SINGLE_VALUES))
    return with_unit_note(document, tables.said, single)


def check_criteria(space: Any) -> list[Any]:
    """The criteria ``optimise`` judges on held-back fields; none is refused, with why."""
    criteria = space.setup.criteria()
    if criteria:
        return criteria
    # An embedding-only Setup whose targets cannot be judged.
    unread = space.unread()
    if unread:  # declared, as the report says it (tolerances=() or no readout)
        raise ValueError(
            f"optimise judges the declared targets on held-back fields. {NO_TARGET} "
            + " ".join(unread)
        )
    raise ValueError(
        "optimise judges the declared targets on held-back fields, and this Setup has "
        "none it can judge: without a readout, declare the fingerprint of a table or a "
        "labelled phenotype (rare, rare_label)"
    )


def reliability(
    prepared: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    criteria: list[Any],
    fov_counts: Sequence[int],
    reservoir_fraction: float,
    n_splits: int,
    draws: int,
) -> Any:
    """P1: how often ``k`` random fields preserve each criterion in held-back fields."""
    return sampling_reliability(
        prepared,
        fovs,
        feature_cols=setup.judged_columns or table_columns(setup),
        criteria=criteria,
        fov_counts=fov_counts,
        reservoir_fraction=reservoir_fraction,
        n_splits=n_splits,
        draws=draws,
        random_state=setup.random_state,
        n_jobs=planning_jobs(setup),
        **setup.common,
    )


def effect_in_plan(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    fov_counts: Sequence[int],
    reservoir_fraction: float,
    n_splits: int,
    draws: int,
) -> dict[str, EffectPreservation]:
    """The readout's difference from the control at each number of fields, as the plan's
    ``effect`` result, or nothing when the Setup compares nothing within a
    biological repeat, or its analysis groups pool conditions or repeats."""
    if setup.readout is None or not setup.compares or setup.design == UNPAIRED_DESIGN:
        return {}
    apart = [CONDITION_COLUMN, REPEAT_COLUMN]
    if REPEAT_COLUMN not in fovs.columns or pooled_columns(objects, fovs, setup, apart):
        return {}
    effect = effect_preservation(
        objects,
        fovs,
        setup=setup,
        fov_counts=fov_counts,
        reservoir_fraction=reservoir_fraction,
        n_splits=n_splits,
        n_draws=draws,
    )
    return {"effect": effect} if len(effect.table) else {}


def replay_results(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    replay: Any,
    redundancy_bins: Sequence[float] | None,
    hierarchy: SamplingHierarchy | None,
    strata: Sequence[str],
) -> dict[str, Any]:
    """The stopping rules' calibration and adequacy points from the replay, the order
    efficiency and redundancy distance with stage coordinates, and the effort projection
    with a hierarchy (P3 to P8, P10)."""
    results: dict[str, Any] = {}
    results["calibration"] = stopping_calibration(replay)
    results["adequacy"] = adequacy_points(replay)
    if setup.stage_cols is not None:
        results["efficiency"] = order_efficiency(replay, results["adequacy"])
        if redundancy_bins is not None:
            results["redundancy"] = redundancy_distance(
                objects,
                fovs,
                feature_cols=[setup.readout],
                stage_cols=setup.stage_cols,
                bin_edges=list(redundancy_bins),
                random_state=setup.random_state,
                **setup.common,
            )
    if hierarchy is not None:
        results["effort"] = effort_projection(
            objects,
            fovs,
            feature=setup.readout,
            hierarchy=hierarchy,
            strata=strata,
            random_state=setup.random_state,
            observation_unit=setup.observation_unit,
        )
    return results
