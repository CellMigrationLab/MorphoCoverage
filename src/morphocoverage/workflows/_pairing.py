"""The workflows pair biological repeats by their repeat group, or say why they cannot (#617).

Every workflow reads the tables through ``paired_inputs`` first (``_repeat_groups``): with a
valid ``repeat_group`` column the folder labels are replaced by the repeat groups in working
copies of the tables (the feature tables too, so they still match their observations), and
every analysis behind the workflow pairs conditions, normalises to the control of the same
repeat and counts biological repeats by the repeat group. Tables whose labels already are their
groups are used as given.

When the repeats cannot be paired (no ``repeat_group`` column, or an ambiguous one) and the
Setup compares conditions or reads values relative to a control, ``report`` and the figures
run what needs no pairing (``unpaired_setup``: the declaration without its control, contrasts,
normalisation and positive control) and the report says, in each section that would have
paired, that the conditions were not compared and why; the planning workflows refuse
(``PairingRefused``), since a target they were asked to judge would otherwise be dropped. A
Setup that pairs nothing reads the repeats as given. Unpaired, the conditions are still named
by their ``condition_id`` (``paired_tables(..., repeats=False)``), as the overview names them.
The entry never reaches the degraded report: with a control, ``check_tables`` and
``scan_design`` report the refusal as an error, and the entry pairs the tables for the Setup
it will run, strictly, before anything is computed (``data_check._check_pairing``,
``entry.refuse_unpaired``). A control that is none of the conditions is refused
(``NOT_FOUND``), never dropped with the pairing, and an ID that is not a label (``INVALID``)
is refused by name. The page reads the same paired tables (``_html_maps``, ``_html_figures``).

Shared-private: used by ``retrospective``, ``figures``, ``_html_figures`` and ``benchmarks``.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import replace
from typing import Any, NamedTuple

import pandas as pd

from .._repeat_groups import (
    FOLDER_CONTROL,
    INVALID,
    NOT_FOUND,
    Pairing,
    PairingRefused,
    declared_conditions,
    held_conditions,
    paired_tables,
    pairing_note,
    refuse_unmatched,
    with_folders,
)
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ._contrasts import declared_conditions as contrast_conditions
from ._described import check_described
from .setup import Setup

# The sections of the report that pair repeats: the Foundation's object rule and the unusual
# observations (against the control of the same repeat), and the conditions (question 9).
PAIRED_SECTIONS = ("unit", "profile", "conditions")


class Paired(NamedTuple):
    """The tables a workflow reads, the Setup it runs, the pairing, why the repeats could not
    be paired (``None`` when they were, or when nothing needed pairing) and the Setup given."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    feature_tables: Mapping[str, Any] | None
    setup: Setup
    pairing: Pairing
    refused: PairingRefused | None
    given: Setup


def needs_pairing(setup: Setup) -> bool:
    """Whether the Setup pairs repeats: a control or contrasts (the tests, and every analysis
    against the control of the same repeat), a normalisation, or a positive control."""
    return (
        setup.compares
        or setup.reference_control is not None
        or setup.normalize is not None
        or setup.positive is not None
    )


def paired_inputs(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    feature_tables: Mapping[str, Any] | None = None,
    *,
    strict: bool = False,
) -> Paired:
    """The workflow's tables paired by repeat group (module docstring). A refusal raises with
    ``strict``, else gives the unpaired Setup and the refusal."""
    if not isinstance(objects, pd.DataFrame) or not isinstance(fovs, pd.DataFrame):
        return Paired(
            objects, fovs, feature_tables, setup, Pairing({}), None, setup
        )  # refused later
    check_described(setup, fovs)  # the description read beside these fields (MC-2)
    names, frames = _frames(feature_tables)
    read = {
        "others": frames,
        "names": setup_conditions(setup),
        "selected": selected_conditions(setup),
        # A lean table's condition and repeat, attached as the validator will (bx B1).
        "field": (setup.fov_col, setup.group_cols),
    }
    try:
        paired_objects, paired_fovs, others, pairing = paired_tables(objects, fovs, **read)
    except PairingRefused as refused:
        if refused.code in (FOLDER_CONTROL, NOT_FOUND, INVALID):
            # A declaration to correct, or an ID that is not a label (a list): tables no
            # analysis can read, refused by name rather than read without their pairing.
            raise
        if strict and needs_pairing(setup):
            raise
        # Unpaired, the conditions are still named by their IDs, as the overview names them.
        objects, fovs, others, pairing = paired_tables(objects, fovs, **read, repeats=False)
        tables = _rebuilt(feature_tables, names, others)
        if not needs_pairing(setup):
            return Paired(objects, fovs, tables, setup, pairing, None, setup)
        # The control the report will not read is still one of the conditions (by B5).
        refuse_unmatched(
            reference_conditions(setup), held_conditions(objects, fovs, {}, CONDITION_COLUMN)
        )
        return Paired(objects, fovs, tables, unpaired_setup(setup), pairing, refused, setup)
    tables = _rebuilt(feature_tables, names, others)
    return Paired(paired_objects, paired_fovs, tables, setup, pairing, None, setup)


def said_alone(
    paired: Paired | None, setup: Setup, reasons: dict[str, str], results: MutableMapping[str, Any]
) -> tuple[Setup, dict[str, Any]]:
    """An embedding-only report's record of the pairing, as the report with features records
    it (``pairing_said``, ``with_folder_labels``): the declaration to keep and the settings
    (ChatGPT review by, B3). The Foundation's reason stays its own: it needs explainable
    features, paired or not."""
    settings: dict[str, Any] = {}
    if paired is None:
        return setup, settings
    unit = reasons.get("unit")
    declared = pairing_said(paired, setup, settings, reasons)
    reasons.update({} if unit is None else {"unit": unit})
    with_folder_labels(results, paired.pairing)
    return declared, settings


def reference_conditions(setup: Setup) -> list[Any]:
    """The conditions a Setup reads as a control: its control, or every own control of the
    several-control form (``Setup.reference_control``), when declared on the condition. The
    treatments of that form and the conditions of a contrast table are not listed: the
    analyses that read them check them."""
    return declared_conditions(setup.reference_control, CONDITION_COLUMN)


def setup_conditions(setup: Setup) -> list[Any]:
    """The conditions a Setup names: its control declaration, master control and parents, its
    positive control, the conditions of its experiment mapping, of its confirmed targets and of
    its contrast table
    (conditions are named by their ``condition_id`` when the tables hold it). The workflows
    read the Setup on tables whose conditions are already named by their IDs, where a folder
    label would select nothing without a word, so each is refused here, with the ID to use."""
    names = declared_conditions(setup.control, CONDITION_COLUMN)
    if setup.master_control is not None:
        names += declared_conditions({CONDITION_COLUMN: setup.master_control})
    if setup.control_parents:
        names += declared_conditions({CONDITION_COLUMN: dict(setup.control_parents)})
    if setup.positive is not None:
        names += declared_conditions(setup.positive.selector, CONDITION_COLUMN)
    if isinstance(setup.experiment, Mapping):
        names += declared_conditions({CONDITION_COLUMN: list(setup.experiment)})
    names += list(setup.targets or ())
    return names + contrast_conditions(setup)


def selected_conditions(setup: Setup) -> list[Any]:
    """The conditions a Setup selects, each of which must be in the tables: its positive
    control's, the keys of its experiment mapping and of its confirmed targets (MC-2). One that
    matches no condition would
    leave the positive control unassessed, or the condition in a correction family of its own,
    without a word, so it is refused (#628). The control declaration is checked by the
    analyses that read it (its several-control form also holds treatment keys)."""
    names = []
    if setup.positive is not None:
        names += declared_conditions(setup.positive.selector, CONDITION_COLUMN)
    if isinstance(setup.experiment, Mapping):
        names += declared_conditions({CONDITION_COLUMN: list(setup.experiment)})
    return names + list(setup.targets or ())


def unpaired_setup(setup: Setup) -> Setup:
    """The Setup without what pairs repeats: its control, contrasts, normalisation and
    positive control (what needs no pairing runs as declared)."""
    return replace(
        setup,
        control=None,
        contrasts=None,
        normalize=None,
        positive=None,
        master_control=None,
        control_parents=None,
        experiment=None,
        scales=None,
    )


def refusal_reasons(refused: PairingRefused) -> dict[str, str]:
    """The reason each paired section of the report gives: not compared, and why."""
    reason = f"not compared ({refused.code}): {refused}"
    return dict.fromkeys(PAIRED_SECTIONS, reason)


def pairing_said(
    paired: Paired, declared: Setup, settings: dict[str, Any], reasons: dict[str, str]
) -> Setup:
    """What the report records of the pairing: the folders paired under another name in
    ``settings["repeat_pairing"]`` (absent when none is), and when the repeats could not be
    paired, the reason in each paired section; returns the declaration to keep (the Setup
    given, when the report ran without its pairing)."""
    note = pairing_note(paired.pairing)
    if note is not None:
        settings["repeat_pairing"] = note
        # Each working (condition, repeat) with its folders, to write code on the given tables.
        settings["folder_labels"] = [
            (*working, *folders) for working, folders in paired.pairing.folders.items()
        ]
    if paired.refused is None:
        return declared
    reasons.update(refusal_reasons(paired.refused))
    return paired.given


def with_folder_labels(results: MutableMapping[str, Any], pairing: Pairing) -> None:
    """Name each folder beside its IDs in the report's results, when the pairing renamed any
    (experiment-v1 section 3.4): the per-repeat rows of the condition contrast gain ``folder``
    and ``control_folder``, the acquisition anomalies' rows ``folder`` and the folders in their
    ``field`` (#628), and the fields to check name their group's folders
    (``settings["folders"]``, ``inspection_text.field_group``)."""
    if not pairing.folders:
        return
    contrast = results.get("contrast")
    if contrast is not None:
        results["contrast"] = replace(contrast, table=with_folders(contrast.table, pairing))
    anomalies = results.get("acquisition")
    if anomalies is not None and anomalies.found:
        results["acquisition"] = replace(anomalies, fields=_anomaly_folders(anomalies, pairing))
    inspection = results.get("inspection")
    if inspection is not None:
        folders = [
            (condition, repeat, folder)
            for (condition, repeat) in pairing.folders
            if (folder := pairing.folder_of(condition, repeat)) is not None
        ]
        results["inspection"] = replace(
            inspection, settings={**inspection.settings, "folders": folders}
        )


def _anomaly_folders(anomalies: Any, pairing: Pairing) -> pd.DataFrame:
    """The acquisition anomalies' rows, each with its condition and repeat's folders where the
    pairing named them by IDs (``Pairing.folder_of``): ``folder`` and, in ``field``, ``"ctrl ·
    repeat rep1 · img_003 (folder control/rep1)"``; a field whose folders are its IDs as
    given."""
    fields = anomalies.fields.copy()
    if CONDITION_COLUMN not in fields:
        return fields
    repeats = fields[REPEAT_COLUMN] if REPEAT_COLUMN in fields else [None] * len(fields)
    folders = [
        pairing.folder_of(condition, repeat)
        for condition, repeat in zip(fields[CONDITION_COLUMN], repeats, strict=True)
    ]
    fields["folder"] = folders
    fields["field"] = [
        f"{field} (folder {folder})" if folder else field
        for field, folder in zip(fields["field"], folders, strict=True)
    ]
    return fields


def _frames(
    feature_tables: Mapping[str, Any] | None,
) -> tuple[list[str], list[pd.DataFrame]]:
    """The feature tables' names and frames (a table given with its tag gives its frame)."""
    if not isinstance(feature_tables, Mapping):
        return [], []
    names, frames = [], []
    for name, given in feature_tables.items():
        frame = given[0] if isinstance(given, tuple) and given else given
        if isinstance(frame, pd.DataFrame):
            names.append(name)
            frames.append(frame)
    return names, frames


def _rebuilt(
    feature_tables: Mapping[str, Any] | None, names: list[str], frames: list[pd.DataFrame]
) -> Mapping[str, Any] | None:
    """``feature_tables`` with each frame replaced by its paired copy, tags kept."""
    if not names or feature_tables is None:
        return feature_tables
    paired = dict(zip(names, frames, strict=True))
    rebuilt: dict[str, Any] = {}
    for name, given in feature_tables.items():
        if name not in paired:
            rebuilt[name] = given
        elif isinstance(given, tuple):
            rebuilt[name] = (paired[name], *given[1:])
        else:
            rebuilt[name] = paired[name]
    return rebuilt


__all__ = [
    "PAIRED_SECTIONS",
    "Paired",
    "needs_pairing",
    "paired_inputs",
    "pairing_said",
    "reference_conditions",
    "refusal_reasons",
    "said_alone",
    "selected_conditions",
    "setup_conditions",
    "unpaired_setup",
    "with_folder_labels",
]
