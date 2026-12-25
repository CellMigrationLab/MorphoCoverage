"""MorphoCoverage on a feature output or a feature table: the entry of MorphoBricks-Spec ADR 0007
(J2, E8, R2; amendment of 5 December 2026, T1-T13).

``run_folder(feature_output, settings=...)`` is MorphoCoverage's entry, under the name every
brick's entry has (the one contract; ADR 0007 "MorphoCoverage", owner decision of 19 November
2026). Its one required path is a **feature output**, not a run folder: MorphoFeature's run
folder holding its MorphoCoverage export (``_entry_export``), or a **feature table**, one file
of observations from any brick or software (``table_input``), decided by what the path is
(``_entry_input``). It opens no preprocessing run folder, reads no image and imports neither
preprocessing nor normalization: upstream validation is the feature brick's, done before, and
MorphoCoverage verifies each file of an export against the digests of MorphoFeature's
``run_manifest.json``, validates its tables' structure and goes on. The command line's
``morphocoverage run`` and ``morphocoverage check`` call it (``cli``).

The steps; every refusal comes before anything is computed or written:

1. The input: a feature output (a folder with an export) or a feature table (a file), else
   ``coverage_input_missing``. A feature output's ``run_manifest.json`` must be readable, with
   its files' digests (``EXPORT_MALFORMED``). Each file of the export is verified against its
   digest before any of its values is read, in this step and the next (``EXPORT_MALFORMED``,
   naming the file).
2. The settings (``_entry_settings``): ``ENTRY_SETTING_INVALID``, else
   ``ENTRY_SETTING_MISSING``, with the allowed values from the export (its object sets, its
   feature columns, its observation unit). ``defaults.toml``'s defaults are never applied;
   ``entry.n_jobs``, an execution setting, keeps its default when not given. A feature table's
   keys (``entry.format``, ``fovs``, ``columns``, ``group_cols``, ``select``) are refused with a
   feature output, ``entry.object_set`` with a feature table.
3. The set's structure: its ``coverage.json`` and tables (``DescriptionRefused`` with its
   codes), the experiment description against the FOV table (``read_experiment``), the data
   check (``TABLES_REFUSED``), then the answers and their ``Setup`` (a value they refuse is an
   ``ENTRY_SETTING_INVALID`` item). The guided session's answers (``workflows.guided.Answers``)
   are the settings of ``[entry]``: the saved answers are its recorded settings.
   ``[objective]``, ``[rare]`` and ``[calibration]``, when given, are the ``Setup``'s
   ``sampling_objective``, ``rare`` (in place of the guided preset of ``entry.rare_label``) and
   ``calibration`` (owner decision of 2 December 2026, B7 Q4); ``[stopping]`` gives its
   ``rules`` and ``watched_rules`` (owner, 24 December 2026). Every other ``Setup`` field is
   made from the settings, a fact of the export or fixed at ``Setup``'s default, never a hidden
   setting (``_entry_inventory``, row E5). A feature table is read by ``load_table`` instead
   (``coverage_table_unreadable``, ``coverage_tables_refused``), its control only
   ``entry.control`` (T10).
4. The output (``<parent>/<feature output name>__morphocoverage`` by default, a table's
   ``<table stem>__morphocoverage``,
   ``ENTRY_OUTPUT_PLACE``), then reuse or refusal by identity (RE10): an equal output is reused,
   nothing computed or written; another is never overwritten (preprocessing's record code,
   ``_entry_record``).
5. The report of the guided session (``report``, its text and page, the scan and the saved
   answers), written by ``_entry_report.write_report``, the one writer ``guide`` writes with
   too (owner decision 101), into a staging folder beside the output, with
   ``settings_used.toml`` and, last, ``morphobricks_entry.json``; then one exclusive rename
   publishes it (preprocessing's ``publish``).

``check=True`` stops after step 4; on a feature table it is ``check_table`` (T8): steps 1
and 3's reading of the table and its data check, the output's place, and no other setting
asked for (``_check_table``): a data check, not a full preflight (``run`` may still refuse
the other settings, an empty readout or an existing output). Results of two acquisitions
are never assembled: one entry run reads one exported set or one table, and every result
records its acquisition (``_acquisition``).
"""

from __future__ import annotations

import os
import shutil
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from morphobricks_preprocessing import (
    ENTRY_FILENAME,
    InvalidSetting,
    brick_identity,
    build_record,
    check_entry_record,
    check_output_place,
    entry_setting_invalid,
    output_files,
    publish,
    recorded_settings,
    staging_folder,
    write_entry_record,
)

from .. import _brick_settings as brick
from .._described_shape import TABLES_REFUSED, DescriptionRefused
from .._progress import saying
from .._repeat_groups import FOLDER_CONTROL, NOT_FOUND, PairingRefused
from ..described import read_experiment
from ..objectives import RareTarget
from ..provenance import table_checksum
from ..settings import (
    CALIBRATION,
    ENTRY,
    OBJECTIVE,
    RARE,
    STOPPING,
    calibration_settings,
    default_settings,
    stopping_rules,
)
from ._entry_export import (
    ExportedSet,
    ExportTables,
    FeatureOutput,
    open_feature_output,
    read_set,
    read_tables,
)
from ._entry_input import (
    OUTPUT_ABSENT,
    TABLE_ABSENT_SETTINGS,
    FeatureTable,
    open_input,
    table_notes,
    table_parts,
)
from ._entry_record import EntryResult, default_output, reuse_or_refuse
from ._entry_report import write_report
from ._entry_settings import (
    ALL,
    FEATURES,
    EntrySettings,
    changes_of,
    given_values,
    recorded_problems,
    resolve,
    template,
    with_changes,
)
from ._guided_tables import entries, tagged
from ._pairing import paired_inputs
from ._scan_fields import few_fields_line
from ._setup_parts import own_workers, workers_for
from .guided import Answers, save_answers
from .scan import Declared, DesignScan, scan_declared
from .setup import Setup
from .table_input import LoadedTable, check_table, load_table

BRICK_ID = "morphocoverage"
DISTRIBUTION = "morphocoverage"
SETTINGS_USED = "settings_used.toml"
# What a feature table needs named, in the file written without a feature output: comments, so the
# file still holds the defaults only.
TO_FILL = """\
# For a feature table, remove the "# " of these lines and write your own names:
# aim = "population"                    # compare the mean of the readout between conditions
# features = ["area"]                   # the measured columns
# readout = "area"                      # the one you report
# observation_unit = "cell"             # what one row is: "cell", "blot", "mouse", ...
# control = {condition = "control"}     # the control, as written in the condition column
"""
# The commands that write a file to fill, named by ENTRY_SETTING_MISSING's fix (#674).
SETTINGS_FIX = "Correct the settings file."
# The answers' fields the settings of [entry] give (the others are facts of the tables).
ANSWER_SETTINGS = (
    "control",
    "aim",
    "features",
    "readout",
    "observation_unit",
    "fingerprint_tolerance",
    "positive",
    "control_parents",
    "master_control",
    "rare_label",
    "scales",
    "experiment",
    "targets",
    "design",
)
# The answers' fields that are not settings: the dataset they were given for, the file's own, and
# the column naming what was sampled, which the entry reads from [entry.columns] position_id.
ANSWER_FACTS = ("loaded_correctly", "dataset", "saved", "version", "sampling_unit")


WATCHED_UNUSED = (
    "[stopping] watched is not used here: its rules are only shown by a live session, and the "
    "report does not change"
)


class ProducerRecordWarning(UserWarning):
    """The feature output's own run record is there but cannot be used (information only)."""


@dataclass(frozen=True)
class Prepared:
    """What step 3 found: the settings, the answers, scan and ``Setup``, the record's parts of
    the input read (``run_folder`` and ``source``) and what the report says first (``notes``)."""

    values: EntrySettings
    answers: Answers
    scan: DesignScan
    setup: Setup
    run_folder: Mapping[str, object]
    source: Mapping[str, object]
    notes: tuple[str, ...] = ()


def _given(settings: str | os.PathLike | Mapping | None) -> tuple[object, dict | None]:
    """``(settings to read, recorded settings)``: an earlier entry output (a folder holding
    ``morphobricks_entry.json``) gives its record's settings; a file or mapping is read."""
    if settings is None or isinstance(settings, Mapping):
        return settings, None
    path = Path(settings)
    if path.is_dir():
        return None, recorded_settings(check_entry_record(path / ENTRY_FILENAME))
    return path, None


def _allowed_of(output: FeatureOutput, chosen: object) -> Any:
    """The allowed values from the export, by source; the set's own only once it is known."""
    exported = read_set(output, chosen) if chosen in output.sets else None

    def allowed(source: str) -> tuple | None:
        if source == "object_sets":
            return output.sets
        if exported is None:
            return None
        if source == "feature_columns":
            return exported.feature_columns
        unit = exported.observation_unit
        return None if unit is None else (unit,)

    return allowed


def _every_feature(exported: ExportedSet, given: Mapping[str, object]) -> list[str]:
    """The names ``entry.features = "all"`` stands for: the set's ``measurements``, and the
    readout the user names, a position too."""
    named = given.get(f"{ENTRY}.readout")
    chosen = {*exported.measurements, *([named] if isinstance(named, str) else [])}
    return [c for c in exported.explainable_columns if c in chosen]


def resolve_settings(
    output: FeatureOutput | FeatureTable, settings: str | os.PathLike | Mapping | None
) -> EntrySettings:
    """Step 2: the settings of a run on ``output`` (see the module), or refused."""
    source, recorded = _given(settings)
    given, problems = given_values(source)
    if isinstance(output, FeatureTable):  # nothing to choose from: any value of its type
        return resolve(given, problems, lambda _: None, recorded, TABLE_ABSENT_SETTINGS)
    key = f"{ENTRY}.object_set"
    chosen = given.get(key, (recorded or {}).get(key))
    if chosen is None and len(output.sets) == 1:
        chosen = output.sets[0]
    allowed = _allowed_of(output, chosen)
    if given.get(FEATURES) == ALL:  # none without a valid object set: resolve refuses that first
        every = read_set(output, chosen) if chosen in output.sets else None
        given[FEATURES] = [] if every is None else _every_feature(every, given)
    return resolve(given, problems, allowed, recorded, OUTPUT_ABSENT)


def _answers(values: EntrySettings, tables: ExportTables, exported: ExportedSet) -> Answers:
    """The guided session's answers these settings give, for these tables."""
    dataset = {
        "objects": f"{exported.object_set}/objects",
        "fovs": f"{exported.object_set}/fovs",
        "rows": len(tables.objects),
        "checksum": table_checksum(tables.objects),
        "fovs_checksum": table_checksum(tables.fovs),
        "feature_tables": entries(tables.tables, tables.objects),
    }
    block = exported.coverage.experiment
    if block is not None:
        dataset["description"] = block.description_sha256
    return _given_answers(values, dataset, tables.dropped)


def _given_answers(
    values: EntrySettings, dataset: dict[str, Any], dropped: tuple[str, ...] = ()
) -> Answers:
    """The answers of ``[entry]`` for ``dataset``, without the ``dropped`` feature columns."""
    given = {name: values.entry(name) for name in ANSWER_SETTINGS}
    given["features"] = [f for f in given["features"] or [] if f not in dropped]
    try:
        return Answers(loaded_correctly=True, dataset=dataset, **given)
    except (TypeError, ValueError) as error:
        raise _invalid(error) from error


def _invalid(error: Exception, subject: str = "settings") -> Exception:
    """A value the answers or their ``Setup`` refuse, as one ``ENTRY_SETTING_INVALID`` item."""
    reason = " ".join(str(error).split()).rstrip(".")
    return entry_setting_invalid([InvalidSetting(subject, reason, SETTINGS_FIX)])


def configured(values: EntrySettings) -> dict[str, Any]:
    """The ``Setup`` fields ``[objective]``, ``[rare]``, ``[calibration]`` and ``[stopping]`` give,
    those given only: ``sampling_objective``, ``rare`` (a whole ``RareTarget``), ``calibration``,
    ``rules`` and ``watched_rules``; a value they refuse is an ``ENTRY_SETTING_INVALID`` item
    naming the section."""
    sections = values.as_settings()
    found: dict[str, Any] = {}
    if OBJECTIVE in sections:
        found["sampling_objective"] = sections[OBJECTIVE]["objective"]
    if RARE in sections:
        try:
            found["rare"] = RareTarget(**sections[RARE])
        except (TypeError, ValueError) as error:
            raise _invalid(error, RARE) from error
    try:
        calibration = calibration_settings(sections)
    except ValueError as error:  # SettingsError
        raise _invalid(error, CALIBRATION) from error
    if calibration is not None:
        found["calibration"] = calibration
    if STOPPING in sections:
        try:
            found["rules"], found["watched_rules"] = stopping_rules(sections)
        except ValueError as error:  # SettingsError
            raise _invalid(error, STOPPING) from error
    return found


def _setup(
    values: EntrySettings,
    answers: Answers,
    scan: DesignScan,
    folder: object,
    whole: tuple[str, ...] = (),
) -> Setup:
    """The ``Setup`` of the answers on a scan the data check accepted (``TABLES_REFUSED``).
    ``whole``: the features taken whole, not named one by one (``Setup.unnamed_features``)."""
    fields = {**configured(values), "unnamed_features": whole}
    if not scan.data_check.ok:
        message = f"{folder}: {scan.data_check.summary(detail='full')}"
        raise DescriptionRefused(TABLES_REFUSED, message)
    try:
        setup = answers.setup(scan, n_jobs=values.entry("n_jobs", 0), **fields)
    except (TypeError, ValueError) as error:
        raise _invalid(error) from error
    refuse_unreadable(scan, setup, folder)
    return setup


def refuse_unreadable(scan: DesignScan, setup: Setup, folder: object) -> None:
    """Refuse tables the report cannot read for the ``Setup`` the run will read
    (``TABLES_REFUSED``): the pairing the report makes (``paired_inputs``), on the scan's
    tables and the effective control, the one of the settings or of the experiment
    description. Both input forms and both ``check`` and ``run`` pass here, before anything
    is computed (ChatGPT review bx, B3). Repeats that cannot be paired with the control are
    not refused (owner decision 68, which amends 59): the run screens the conditions
    (exploratory) and skips the paired test across repeats, and the data check warns of it.
    What stays refused is what the report itself refuses: an ID that is not a label,
    conditions that cannot be named, and a declaration to correct (a control named by a
    folder label, a selected condition not found), raised as the report raises it."""
    try:
        paired_inputs(scan.objects, scan.fovs, setup)
    except PairingRefused as refused:
        if refused.code in (FOLDER_CONTROL, NOT_FOUND):
            raise
        title = f"The tables cannot be read as the report reads them ({refused.code})"
        raise DescriptionRefused(TABLES_REFUSED, f"{folder}: {title}: {refused}.") from refused


def prepare(output: FeatureOutput | FeatureTable, values: EntrySettings) -> Prepared:
    """Step 3: the set's structure checked and its ``Setup`` made (see the module)."""
    if isinstance(output, FeatureTable):
        return prepare_table(output, values)
    configured(values)
    exported = read_set(output, values.entry("object_set"))
    tables = read_tables(exported)
    _refuse_empty_readout(values, tables.dropped)
    description = read_experiment(exported.coverage, tables.fovs)
    answers = _answers(values, tables, exported)
    told = Declared(
        # The control the analysis reads, when the settings give it (else the description's).
        control=answers.control,
        observation_unit=answers.observation_unit,
        feature_tables=tagged(tables.tables) or None,
        description=description,
        design=answers.design,
    )
    scan = scan_declared(tables.objects, tables.fovs, told)
    # Every feature of the object set, by "all" or typed, is taken whole (owner, 2026-12-25).
    whole = exported.taken_whole(answers.features, tables.dropped)
    setup = _setup(values, answers, scan, exported.folder, whole)
    run_folder = {
        "path": str(exported.output.path),
        "object_set": exported.object_set,
        "tables": dict(tables.digests),
        "plane_histograms": {},
    }
    source = exported.output.source
    left = exported.not_tested_note(whole, tables.dropped)
    notes = (*exported.output.notes, *tables.notes, *left)
    return Prepared(values, answers, scan, setup, run_folder, source, notes)


def _table_dataset(loaded: LoadedTable) -> dict[str, Any]:
    """The answers' dataset of a feature table: its files, rows and checksums."""
    return {
        "objects": Path(loaded.files["observations"]).name,
        "fovs": Path(loaded.files["fovs"]).name if "fovs" in loaded.files else None,
        "rows": len(loaded.objects),
        "checksum": table_checksum(loaded.objects),
        "fovs_checksum": None if loaded.fovs_from_observations else table_checksum(loaded.fovs),
        "feature_tables": {},
    }


def _refuse_empty_readout(values: EntrySettings, dropped: tuple[str, ...]) -> None:
    """Refuse (``ENTRY_SETTING_INVALID``) a readout among the columns without a value."""
    readout = values.entry("readout")
    if readout in dropped:
        reason = f"the column {readout!r} holds no value in any row"
        fix = "Choose a readout among the feature columns with values."
        raise entry_setting_invalid([InvalidSetting(f"{ENTRY}.readout", reason, fix)])


def prepare_table(table: FeatureTable, values: EntrySettings) -> Prepared:
    """Step 3 on a feature table: ``load_table``'s tables, its control ``entry.control``
    alone (T10), the ``Setup`` the answers make on them."""
    configured(values)
    loaded = load_table(table.path, values.as_settings())
    _refuse_empty_readout(values, loaded.dropped)
    answers = _given_answers(values, _table_dataset(loaded), loaded.dropped)
    # The scan is told what the analysis uses (review bn FILE): the declared control (none
    # when entry.control is not given, so a control named like one is only suggested) and
    # the feature columns kept, never other columns read as candidates.
    told = Declared(
        feature_cols=list(answers.features),
        control=answers.control,
        observation_unit=answers.observation_unit,
        group_cols=loaded.group_cols,
        design=answers.design,
    )
    # A rebuilt FOV table is no acquisition's (T5): the scan is given none, as the library is,
    # so it says so and reads condition_id from the observations (no control guessed, #631).
    given_fovs = None if loaded.fovs_from_observations else loaded.fovs
    scan = scan_declared(loaded.objects, given_fovs, told)
    setup = _setup(values, answers, scan, table.path)
    run_folder, source = table_parts(table, loaded)
    return Prepared(values, answers, scan, setup, run_folder, source, table_notes(loaded))


def _record(
    prepared: Prepared, outputs: Mapping[str, str], used: int | None = None
) -> dict[str, object]:
    """The run record of this call (``outputs`` empty before anything is computed); ``used``:
    the processes it ran with, those it would choose when it has not run."""
    if used is None:
        used = workers_for(prepared.setup, prepared.scan.objects, prepared.scan.fovs)
    return build_record(
        brick=brick_identity(DISTRIBUTION, BRICK_ID),
        run_folder=prepared.run_folder,
        source=prepared.source,
        resolver={},  # MorphoCoverage calls no resolver
        settings=prepared.values.record(),
        outputs=outputs,
        execution={"n_jobs": used},
    )


def run_folder(
    feature_output: str | os.PathLike,
    output: str | os.PathLike | None = None,
    *,
    check: bool = False,
    settings: str | os.PathLike | Mapping | None = None,
) -> EntryResult:
    """Report on a feature output or a feature table with these settings, or reuse an equal
    output (ADR 0007).

    ``feature_output``, the only required path, is a feature brick's output (MorphoFeature's run
    folder with its MorphoCoverage export) or a feature table (one file of observations, CSV,
    TSV or Parquet, read with the settings' ``[entry]``; ``load_table``). ``output`` is where the
    output goes, by default ``<parent>/<feature output name>__morphocoverage`` (a table's
    ``<table stem>__morphocoverage``). ``check=True`` makes every check and refusal and computes
    and writes nothing; on a feature table it is ``check_table``'s data check (T8), not a full
    preflight (a passing data check does not mean ``run`` will accept the other settings, the
    readout or an existing output), which needs the ``[entry]`` settings that say how to read
    the table and the ones the check reads (the features, the readout, the observation unit,
    the control) and no other, and returns its ``DataCheck`` in the
    result's ``check``, every problem with its fix, never raising for bad data (the output's
    place is checked too; no record is planned). ``settings`` is a settings file (TOML, or
    JSON by suffix), an ADR 0011 mapping (``{"entry": {...}}``) or an earlier entry output,
    whose recorded settings are taken again.

    Returns the ``EntryResult``: the output, whether it was reused, and its record. Raises
    ``DescriptionRefused`` (the input's structure, its codes: ``coverage_input_missing``,
    ``coverage_table_unreadable``, ``coverage_tables_refused``, the export's), ``EntryError``
    (the ``ENTRY_*`` refusals) and ``PairingRefused`` as the analyses raise it, each before
    anything is written.
    """
    source = open_input(Path(feature_output))
    if check and isinstance(source, FeatureTable):
        return _check_table(source, output, settings)
    values = resolve_settings(source, settings)
    prepared = prepare(source, values)
    if isinstance(source, FeatureOutput):  # said of these features, an output reused too
        for note in source.notes:
            warnings.warn(note, ProducerRecordWarning, stacklevel=2)
    if prepared.setup.watched_rules:
        warnings.warn(WATCHED_UNUSED, UserWarning, stacklevel=2)
    target = default_output(source.path, BRICK_ID) if output is None else Path(output)
    target = check_output_place(target, source.path)
    planned = _record(prepared, {})
    reused = reuse_or_refuse(target, planned)
    if reused is not None:
        return reused
    if check:
        return EntryResult(target, False, planned, notes=_check_notes(prepared))
    return _compute(prepared, target)


def _check_notes(prepared: Prepared) -> tuple[str, ...]:
    """What the check of a feature output says: the report's first notes, and too few fields."""
    scan = prepared.scan
    few = few_fields_line(scan.objects, scan.settings["fov_col"], prepared.setup.control)
    return (*prepared.notes, *([few] if few else []))


def _check_table(
    table: FeatureTable,
    output: str | os.PathLike | None,
    settings: str | os.PathLike | Mapping | None,
) -> EntryResult:
    """The check of a feature table (T8): ``check_table`` with the settings given (an earlier
    output's recorded ones), then the output's place; no other setting is asked for."""
    given, recorded = _given(settings)
    problems = recorded_problems(recorded, TABLE_ABSENT_SETTINGS)
    if problems:  # as run refuses them (resolve), owner decision 18 of 7 December 2026
        raise entry_setting_invalid(problems)
    if recorded is not None:  # an earlier output: its recorded settings, as sections
        given = {}
        for key, value in recorded.items():
            section, name = key.split(".", 1)
            given.setdefault(section, {})[name] = value
    found = check_table(table.path, given)
    target = default_output(table.path, BRICK_ID) if output is None else Path(output)
    return EntryResult(check_output_place(target, table.path), False, {}, found)


def _write_report(prepared: Prepared, folder: Path) -> None:
    """The entry's report files in ``folder``: the saved answers, then ``write_report``'s (the
    writer ``guide`` writes with too), with the input's notes."""
    save_answers(folder, prepared.answers)
    write_report(
        folder,
        prepared.scan,
        prepared.setup,
        notes=prepared.notes,
        # A FOV table rebuilt from the observations is never passed on as the acquisition's (T5).
        fovs_from_observations=bool(prepared.run_folder.get("fovs_from_observations")),
    )


def _compute(prepared: Prepared, target: Path) -> EntryResult:
    """Step 5: compute into a staging folder, write the record last, publish it exclusively."""
    staging = staging_folder(target)
    try:
        tables = prepared.scan.objects, prepared.scan.fovs
        with saying(), own_workers(prepared.setup, *tables) as workers:
            _write_report(prepared, staging)
        brick.save_settings(prepared.values.as_settings(), staging / SETTINGS_USED)
        record = _record(prepared, output_files(staging), workers.n_jobs)
        write_entry_record(staging, record)
        published = publish(staging, target)
    finally:
        # A published staging folder was renamed onto the output, a losing one removed by
        # publish; one left by a failure is removed here, never the output.
        if staging.exists():
            shutil.rmtree(staging)
    if not published:  # another call published first: decide again against it
        reused = reuse_or_refuse(target, _record(prepared, {}))
        if reused is None:  # fallback: the other output vanished; never written over
            raise FileNotFoundError(f"{target} was published by another run, then removed")
        return reused
    return EntryResult(target, False, record)


def write_settings(
    path: str | os.PathLike, feature_output: str | os.PathLike | None = None
) -> Path:
    """Write a settings file to fill (``morphocoverage settings -o FILE``): every setting at its
    default (ADR 0011); with ``feature_output`` (``--feature-output``, or its other name
    ``--run-folder``), the entry's file: the export's allowed values in each
    ``"<CHOOSE: ...>"`` placeholder (step 1 runs first). An existing file is refused
    (``FileExistsError``)."""
    if feature_output is None:
        defaults = default_settings()
        text = brick.dumps({k: v for k, v in defaults.items() if k != "settings_version"})
        text = text.replace("[entry]\n", f"[entry]\n{TO_FILL}", 1)
    else:
        source = open_feature_output(Path(feature_output))
        chosen = source.sets[0] if len(source.sets) == 1 else None
        text = template(_allowed_of(source, chosen))
    target = Path(path)
    with open(target, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return target


__all__ = [
    "ANSWER_FACTS",
    "ANSWER_SETTINGS",
    "BRICK_ID",
    "SETTINGS_USED",
    "EntryResult",
    "Prepared",
    "changes_of",
    "check_table",
    "configured",
    "load_table",
    "prepare",
    "resolve_settings",
    "run_folder",
    "with_changes",
    "write_settings",
]
