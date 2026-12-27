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
normalisation and positive control); the planning workflows refuse (``PairingRefused``), since
a target they were asked to judge would otherwise be dropped. A Setup that pairs nothing
reads the repeats as given, and the report says the folder names were read as the repeat
identity when they could not be confirmed (``Paired.unconfirmed``, ChatGPT review cd,
B1). Unpaired, the conditions are still named by their
``condition_id`` (``paired_or_named``), as the overview names them.

Unpaired, the conditions are still compared (owner decision 68 of 8 December 2026, which
amends 59): ``report`` runs the exploratory screen, the control kept, on ``screen_inputs``:
each condition against the control over the whole table, the folder label an analysis group
and never a repeat to pair. Only the paired test across biological repeats, the test of
reproducibility, is skipped, and the conditions' section says so with the code
(``screen_reason``); the object rule and the unusual observations, which read the control of
the same repeat, say "not compared". The report also says that what it still reads per
repeat used the folder names as the repeat identity (``folder_repeats_note``, decision 77.1).
The data check warns of the same refusal by the same routine (``data_check._check_pairing``)
and the entry runs. A control that is none of the conditions is refused (``NOT_FOUND``),
never dropped with the pairing, and an ID that is not a label (``INVALID``) is refused by
name, by the report, the check and the entry's preflight (``entry.refuse_unreadable``) alike.
The page reads the same paired tables (``_html_maps``, ``_html_figures``, ``_html_tests``).

Shared-private: used by ``retrospective``, ``figures``, ``_html_figures`` and ``benchmarks``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import replace
from typing import Any, NamedTuple

import pandas as pd

from .._acquisition import ACQUISITION, recorded, result_identity
from .._control import control_name
from .._repeat_groups import (
    Pairing,
    PairingRefused,
    declared_conditions,
    held_conditions,
    paired_or_named,
    pairing_note,
    pairs_nothing,
    pairs_nothing_declared,
    refuse_screen_column,
    refuse_unmatched,
    with_folders,
)
from .._statistics_roles import (
    EVIDENCE_NOTE_COLUMN,
    EXPLORATORY_SCREEN,
    REPRODUCIBILITY_ROLE,
    screen_role,
    unpaired_note,
)
from .._style import SINGLE_LEVEL
from .._unpaired import UNPAIRED
from .._unpaired_declared import (
    NEEDS_PAIRED_DESIGN,
    NOT_UNDER_UNPAIRED,
    UNPAIRED_DESIGN,
    counted_repeats,
    uncounted,
    without_repeat_group,
)
from .._unpaired_tables import screen_groups, without_repeats
from .._wording import UNPAIRED_COLUMN, UNPAIRED_KEY, UNPAIRED_REPEAT_COLUMN
from ..metadata import (
    CONDITION_COLUMN,
    REPEAT_COLUMN,
)
from ._contrasts import declared_conditions as contrast_conditions
from ._described import check_described
from ._sampling_unit import with_sampling_unit
from .setup import Setup

# The sections of the report that pair repeats: the Foundation's object rule and the unusual
# observations (against the control of the same repeat), and the conditions (“Do the conditions
# differ?”).
PAIRED_SECTIONS = ("unit", "profile", "conditions")
# What still reads the control of the same repeat, so is not run without the pairing: the
# Foundation's object rule and the unusual observations. The conditions are screened.
UNPAIRED_SECTIONS = ("unit", "profile")
# ``UNPAIRED_COLUMN`` (``_wording``): the column the exploratory screen of unpaired tables keeps
# each repeat folder in, a unit of the acquisition, never a biological repeat to pair with the
# control's (owner decision 68).


class Paired(NamedTuple):
    """The tables a workflow reads, the Setup it runs, the pairing, why the repeats could not
    be paired (``None`` when they were, or when nothing needed pairing), the Setup given, and
    why they could not be paired when nothing needed pairing (``unconfirmed``): the folder
    names are then still read as the repeat identity, and the report says so (decision 77.1,
    ChatGPT review cd, B1)."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    feature_tables: Mapping[str, Any] | None
    setup: Setup
    pairing: Pairing
    refused: PairingRefused | None
    given: Setup
    unconfirmed: PairingRefused | None = None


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
    # A declaration to correct, or an ID that is not a label (a list): tables no analysis can
    # read, refused by name; unpaired, the conditions are still named by their IDs, as the
    # overview names them (``paired_or_named``).
    with counted_repeats(setup.design):
        objects, fovs, others, pairing, refused = paired_or_named(
            objects, fovs, strict and needs_pairing(setup), **read
        )
    tables = _rebuilt(feature_tables, names, others)
    if setup.design == UNPAIRED_DESIGN:
        # No repeat column, or the one level it is then read as (decision 82): none to count.
        held = set(fovs.get(REPEAT_COLUMN, ())) - {SINGLE_LEVEL}
        if refused is None and not held and not strict and needs_pairing(setup):
            refused = without_repeat_group()
        refused = declared_refusal(setup, refused, strict)
    if refused is None and _screens_unpaired(setup, fovs):
        # Paired, but an unpaired design: the report runs the exploratory screen on it
        # (``_unpaired_screen``), so its column is refused here too, as the check refuses it.
        refuse_screen_column(objects, fovs)
    if refused is None or not needs_pairing(setup):
        return Paired(objects, fovs, tables, setup, pairing, None, setup, refused)
    # The screen will read them: its column, refused before it computes. An embedding-only
    # report runs no screen (its whole-table test reads the tables as given; cu F3).
    if setup.compares and not setup.embedding_only:
        refuse_screen_column(objects, fovs)
    # The control the report will not pair is still one of the conditions (by B5).
    refuse_unmatched(
        reference_conditions(setup), held_conditions(objects, fovs, {}, CONDITION_COLUMN)
    )
    return Paired(objects, fovs, tables, unpaired_setup(setup), pairing, refused, setup)


def declared_refusal(
    setup: Setup, refused: PairingRefused | None, strict: bool
) -> PairingRefused | None:
    """Why a declared unpaired design pairs nothing (Spec ADR 0017), from why its repeats
    could not be paired (``refused``): the design itself when its ``repeat_group`` is valid,
    the missing column, or the problem found in it (``uncounted``). A planning workflow
    (``strict``) runs when it needs no control of the same repeat, and refuses a normalisation
    to one."""
    if refused is not None:
        return uncounted(refused)
    if not needs_pairing(setup):
        return None
    if not strict:
        return PairingRefused(NEEDS_PAIRED_DESIGN, NOT_UNDER_UNPAIRED)
    if setup.normalize is not None:
        raise PairingRefused(NEEDS_PAIRED_DESIGN, f"normalize: {NOT_UNDER_UNPAIRED}")
    return None


def _screens_unpaired(setup: Setup, fovs: pd.DataFrame) -> bool:
    """Whether the report will screen the paired tables as an unpaired design: it compares
    conditions (not embedding-only) and no repeat holds a condition beside its control: the
    one declared (``pairs_nothing``), or with several controls each condition's own
    (``pairs_nothing_declared``, as the figures read it)."""
    if not setup.compares or setup.embedding_only:
        return False
    control = setup.single_control
    if control is not None:
        return CONDITION_COLUMN in control and pairs_nothing(fovs, control)
    own = setup.own_references
    first = (setup.figure_control or {}).get(CONDITION_COLUMN)
    return own is not None and pairs_nothing_declared(fovs, first, own)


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


def refusal_reasons(
    refused: PairingRefused, screened: bool = False, positive: Any = None
) -> dict[str, str]:
    """The reason each section of the report that pairs repeats gives: not compared, and why.
    ``screened``, the conditions were compared by the exploratory screen (``screen_inputs``): their
    section says which test was skipped, with the same code (``screen_reason``). ``positive``: the
    declared positive control, which was not checked (``positive_reason``)."""
    reason = f"not compared ({refused.code}): {refused}"
    controls = {} if positive is None else {"controls": positive_reason(positive)}
    if not screened:
        return {**dict.fromkeys(PAIRED_SECTIONS, reason), **controls}
    return {
        **dict.fromkeys(UNPAIRED_SECTIONS, reason),
        "conditions": screen_reason(refused),
        **controls,
    }


def positive_reason(positive: Any) -> str:
    """Why “Would I see a known effect?” did not check a declared positive control: never "needs
    a positive
    control" when one is declared and only the pairing is missing."""
    return (
        f"the positive control, {control_name(positive.selector)}, is declared but was not "
        "checked: the report checks it only when the biological repeats can "
        "be paired with the control's (how to pair them: “Do the conditions differ?”)"
    )


def declared_reasons(given: Setup) -> dict[str, str]:
    """What each section that reads the control of the same repeat says under a declared
    unpaired design (Spec ADR 0017, UD7); “Do the conditions differ?” has its own test, and
    “Which fields have unusual measurements?” says the influence is not assessed."""
    reads = "comparing unusual observations and fields with the control"
    reasons = {"unit": reads, "profile": reads, "populations": "enrichment against the control"}
    if given.normalize is not None:
        reasons["unit"] = f"normalising to the control, and {reads}"
    if given.positive is not None:
        reasons["controls"] = "the positive control"
    return {key: f"{what}: {NOT_UNDER_UNPAIRED}" for key, what in reasons.items()}


def screen_reason(refused: PairingRefused) -> str:
    """What the conditions' section says when the repeats could not be paired (owner decision
    68): the screen that ran and its role, the test that was skipped and its role, the code
    and the correction."""
    return (
        f"{EXPLORATORY_SCREEN} screen only ({refused.code}): the biological repeats could not "
        "be paired with the control, so each condition was compared with the control over the "
        f"whole table. The screen is {screen_role('observation')}. Where a randomization "
        "shuffles whole units, they are the technical repeats when the table has them, else "
        "the repeat folders. The paired t-test on the biological repeat means, which "
        f"{REPRODUCIBILITY_ROLE}, was skipped; no "
        "test was balanced over repeats, and normalised values are divided by the control's "
        f"mean over the whole table, never by the control of a repeat. The reason: {refused}"
    )


def screen_inputs(
    paired: Paired, objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup
) -> tuple[pd.DataFrame, pd.DataFrame, Setup, str] | None:
    """The tables and the Setup of the exploratory screen of unpaired tables (owner decision
    68), from the tables and the Setup the report runs without the pairing, with the refusal's
    code; ``None`` when the
    repeats were paired, or when the Setup given compares no condition.

    The screen keeps the control and the comparisons of the Setup given and pairs nothing:
    the folder label leaves ``biological_repeat`` for ``UNPAIRED_COLUMN``, an analysis group
    like a well, and an unreadable ``repeat_group`` is dropped, so the comparing analyses
    read tables without biological repeats, as they read any such table: each condition
    against the control over the whole table, the folders the units a randomization
    shuffles, no paired test and no control "of the same repeat". Nothing is joined by a
    folder label."""
    given = paired.given
    if paired.refused is None or not given.compares:
        return None
    column = _screen_column(paired)
    restored = replace(
        setup,
        control=given.control,
        contrasts=given.contrasts,
        master_control=given.master_control,
        control_parents=given.control_parents,
        experiment=given.experiment,
        scales=given.scales,
        group_cols=screen_groups(setup.group_cols, fovs, column),
    )
    declared = given.design == UNPAIRED_DESIGN
    code = NEEDS_PAIRED_DESIGN if declared else paired.refused.code
    return without_repeats(objects, column), without_repeats(fovs, column), restored, code


def _screen_column(paired: Paired) -> str:
    """The column the screen keeps the repeats under: the repeat folders', or, under a declared
    unpaired design whose repeat groups are valid, the confirmed biological repeats'."""
    confirmed = paired.refused is not None and paired.refused.code == NEEDS_PAIRED_DESIGN
    return UNPAIRED_REPEAT_COLUMN if confirmed else UNPAIRED_COLUMN


def screen_recorded(
    results: MutableMapping[str, Any], names: Iterable[str], known: Any, code: str
) -> None:
    """Record, in the screen's results (``names``), that the repeats were not paired
    (``settings[UNPAIRED_KEY]``, the code: their words then name the test skipped, never "one
    repeat") and the acquisition of the result ``known``: the screen read the same fields,
    their folder label under another column name, which alone changes the digest of the
    field keys (``_acquisition``)."""
    identity = result_identity(known)
    for name in names:
        result = results.get(name)
        if identity is not None and recorded(getattr(result, "settings", None)) is not None:
            said = {**result.settings, ACQUISITION: identity, UNPAIRED_KEY: code}
            tests = getattr(result, "tests", None)
            noted = {"tests": unpaired_note(tests, code)} if _noted(tests) else {}
            results[name] = replace(result, settings=said, **noted)


def _noted(tests: Any) -> bool:
    """Whether ``tests`` is a discovery's table with the evidence note to restate."""
    return isinstance(tests, pd.DataFrame) and EVIDENCE_NOTE_COLUMN in tests


def folder_repeats_note(refused: PairingRefused, declared: bool = False) -> str:
    """What the report says of the repeat identity it read without the pairing (owner
    decision 77.1; ``declared``: the design is declared unpaired, so nothing was to pair)."""
    could = "counted" if declared else "paired"
    return (
        f"The biological repeats could not be {could} ({refused.code}): what the report reads "
        "per repeat without a control (the analysis groups, the separation of the conditions "
        "within each repeat, and the centring per repeat where a view is centred) used the "
        f"folder names in '{REPEAT_COLUMN}' as the repeat identity, so two conditions' "
        "folders of one name were read as one repeat."
    )


def compared_inputs(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """The tables the report's comparisons read, from the tables and the Setup given, with
    their validation arguments: paired by repeat group, else the screen's
    (``screen_inputs``), so what the page counts beside a comparison names the conditions
    and the repeats as the comparison does."""
    paired = paired_inputs(objects, fovs, setup)
    screen = screen_inputs(paired, paired.objects, paired.fovs, paired.setup)
    if screen is None:
        return paired.objects, paired.fovs, paired.setup.common
    return screen[0], screen[1], screen[2].common


def pairing_said(
    paired: Paired,
    declared: Setup,
    settings: dict[str, Any],
    reasons: dict[str, str],
    screened: bool = False,
) -> Setup:
    """What the report records of the pairing: the folders paired under another name in
    ``settings["repeat_pairing"]`` (absent when none is), and when the repeats could not be
    paired, the reason in each paired section; returns the declaration to keep (the Setup
    given, when the report ran without its pairing, with the feature tables attached and the
    features left out)."""
    note = pairing_note(paired.pairing)
    if note is not None:
        settings["repeat_pairing"] = note
        # Each working (condition, repeat) with its folders, to write code on the given tables.
        settings["folder_labels"] = [
            (*working, *folders) for working, folders in paired.pairing.folders.items()
        ]
    if paired.refused is None:
        if paired.unconfirmed is not None:  # nothing compared, the folders still read (77.1)
            settings["folder_repeats"] = folder_repeats_note(paired.unconfirmed)
        return declared
    if paired.given.design == UNPAIRED_DESIGN:  # recorded as declared (Spec ADR 0017, UD5, UD9)
        settings["design"] = UNPAIRED_DESIGN
        settings["design_evidence"] = design_evidence(paired)
    # Else the repeats are the repeat groups, or no column holds any folder name.
    if paired.refused.code != NEEDS_PAIRED_DESIGN and REPEAT_COLUMN in paired.fovs.columns:
        unpaired = paired.given.design == UNPAIRED_DESIGN
        settings["folder_repeats"] = folder_repeats_note(paired.refused, unpaired)
    settings["repeats_unpaired"] = paired.refused.code
    if paired.given.design == UNPAIRED_DESIGN:  # whatever refused the design's own test
        reasons.update(declared_reasons(paired.given))
    else:
        reasons.update(refusal_reasons(paired.refused, screened, paired.given.positive))
    # What attaching the tables recorded (``_feature_space.attached``) stays, so the page maps
    # the same tables and leaves out the same features as the report.
    attached = ("feature_tables", "explainable_tables", "left_out_features")
    return replace(paired.given, **{name: getattr(declared, name) for name in attached})


def figure_inputs(objects: pd.DataFrame, fovs: pd.DataFrame | None, setup: Setup) -> Paired:
    """``paired_inputs`` for the figures: under a declared unpaired design the control is kept,
    to be drawn first (the pairs under a figure are then left out, ``figures.paired_only``);
    the values stay raw, as no repeat holds a control to divide by. Tables without a FOV table
    get the report's sampling unit (``_sampling_unit``)."""
    objects, fovs = with_sampling_unit(objects, fovs, setup)[:2]
    paired = paired_inputs(objects, fovs, setup)
    if paired.refused is None or paired.refused.code != NEEDS_PAIRED_DESIGN:
        return paired
    return paired._replace(setup=replace(paired.given, normalize=None, positive=None))


def unused_control(paired: Paired | None) -> str | None:
    """Why a declared control was left unused, for the sections the report writes without it:
    the refusal's code, ``NEEDS_PAIRED_DESIGN`` under a declared unpaired design; ``None`` when
    no control is declared or nothing was refused."""
    if paired is None or paired.refused is None or paired.given.reference_control is None:
        return None
    unpaired = paired.given.design == UNPAIRED_DESIGN
    return NEEDS_PAIRED_DESIGN if unpaired else paired.refused.code


def design_evidence(paired: Paired) -> str:
    """What the tables show of a declared unpaired design: the Spec's warning code when no
    biological repeat holds a condition and its control, as the design says, else empty; read
    only when the repeat groups are valid, never from folder names."""
    if paired.refused is None or paired.refused.code != NEEDS_PAIRED_DESIGN:
        return ""
    return UNPAIRED if _screens_unpaired(paired.given, paired.fovs) else ""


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
