"""Check a dataset before analysing it, and say in plain words what is wrong and how to fix it.

``check_tables`` runs every check of ``validate_input_tables`` without stopping
at the first problem, and a few more that do not stop the analysis but are
often mistakes. It returns a ``DataCheck`` whose ``summary()`` lists, for each
problem, what is wrong, where (the table, the column, how many rows and a few
example rows) and how to fix it, together with what was understood about the
tables. ``validate_input_tables`` and every workflow attach the same summary
to the error they raise, so the full list reaches the user whichever way the
data were loaded. The format itself is described in ``docs/common/data_format.md``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import pandas as pd

from ._condition_ids import refuse_not_labels
from ._control import _accepted, split_controls
from ._data_check_steps import (
    FORMAT_DOC,
    _check_as_validator,
    _check_fields,
    _check_repeated_columns,
    _not_tables,
    _read_arguments,
    _understand_empty_columns,
    _understand_sizes,
)
from ._data_rules import (
    ERROR,
    WARNING,
    Collector,
    Problem,
    _check_control,
    _check_spellings,
    _names,
    _resolve_fov_col,
)
from ._design_rules import check_control_repeats, check_unpaired_design
from ._feature_rules import _check_features
from ._gels import check_gels
from ._repeat_groups import (
    FOLDER_CONTROL,
    INVALID,
    SCREEN,
    PairingRefused,
    declared_conditions,
    named_by_id,
    paired_or_named,
    pairs_nothing,
    pairs_nothing_declared,
    refuse_screen_column,
)
from ._single_levels import ask_line, assumed_line, missing_levels
from ._statistics_roles import EXPLORATORY_SCREEN
from ._style import CAUTION, PROBLEM, Status, check_detail, headline, wrap
from ._unpaired_declared import PAIRED, UNPAIRED_DESIGN, understood_design, without_repeat_group
from ._wording import count
from .metadata import (
    CONDITION_COLUMN,
    CONDITION_ID_COLUMN,
    REPEAT_COLUMN,
    REPEAT_GROUP_COLUMN,
    drop_empty_optional_columns,
)
from .schema import ValidatedInput, _validate_input_tables, unhashable_values

# The canonical ID columns, in the words of the error that says one cannot be read.
_ID_WORDS = {CONDITION_ID_COLUMN: "condition IDs", REPEAT_GROUP_COLUMN: "repeat groups"}


@dataclass(frozen=True)
class DataCheck:
    """Every problem found, and what was understood about the tables (see the module)."""

    problems: tuple[Problem, ...]
    understood: tuple[str, ...] = field(default_factory=tuple)

    @property
    def errors(self) -> list[Problem]:
        """Problems that stop the analysis."""
        return [p for p in self.problems if p.level == ERROR]

    @property
    def warnings(self) -> list[Problem]:
        """Problems that do not stop the analysis but are probably mistakes."""
        return [p for p in self.problems if p.level == WARNING]

    @property
    def ok(self) -> bool:
        """Whether the tables can be analysed (warnings may remain)."""
        return not self.errors

    @property
    def status(self) -> Status:
        """❌ with an error, ⚠️ with a warning, ✅ with neither."""
        if self.errors:
            return Status.PROBLEM
        return Status.CAUTION if self.warnings else Status.OK

    def summary(self, detail: str = "short") -> str:
        """What was understood, then every error and warning and how to fix it.

        ``"short"`` (the default) gives each problem's title and fix; ``"full"``
        also where it is (the table, the column, a few example rows). Errors
        raised for refused tables carry the full form.
        """
        short = check_detail(detail) == "short"
        n_errors, n_warnings = len(self.errors), len(self.warnings)
        verdict = (
            "the tables can be analysed"
            if self.ok
            else "the tables cannot be analysed until the errors are fixed"
        )
        tally = f"{count(n_errors, 'error')}, {count(n_warnings, 'warning')}; {verdict}"
        lines = [wrap(headline(self.status, "MorphoCoverage data check", tally), 0, hang=3)]
        if self.understood:
            lines += ["", "What was understood"]
            lines += [wrap(f"- {u}", 2, hang=4) for u in self.understood]
        for title, level, marker in (
            ("Errors (must be fixed)", ERROR, PROBLEM),
            ("Warnings (the analysis runs, but check these)", WARNING, CAUTION),
        ):
            found = [p for p in self.problems if p.level == level]
            if not found:
                continue
            lines += ["", title]
            for number, problem in enumerate(found, start=1):
                lines.append(wrap(f"{marker} {number}. {problem.title}", 2, hang=7))
                if not short:
                    lines.append(wrap(f"Where: {problem.where}", 7))
                lines.append(wrap(f"Fix: {problem.fix}", 7))
        closing = f"The expected format, column by column, is in {FORMAT_DOC}"
        if short and self.problems:
            closing = f"Where each problem is, with example rows: summary(detail='full'). {closing}"
        lines += ["", wrap(closing)]
        return "\n".join(lines)

    def raise_if_errors(self) -> None:
        """Raise ``ValueError`` with the summary when any error was found."""
        if not self.ok:
            raise ValueError(self.summary(detail="full"))


def check_tables(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None = None,
    *,
    feature_cols: Sequence[str],
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    control: Mapping[str, Any] | None = None,
    fovs_from_observations: bool = False,
) -> DataCheck:
    """Check the observation and FOV tables and report every problem (see the module).

    Arguments are those of ``validate_input_tables`` (``fovs`` may be passed
    by position here); ``control`` (for example ``{"condition": "MOCK"}``)
    also checks that the control exists in every repeat; several controls with their
    conditions (``{"condition": {"ctrlA": ["drug1"], "ctrlB": ["drug2"]}}``, as ``Setup``
    declares them) are each looked for in the repeats of their own conditions.
    ``fovs_from_observations`` says that ``fovs`` was rebuilt from the observations, no
    acquisition's FOV table (``schema.fov_table_from_observations``): it is checked as given,
    and the check warns as without one ("No FOV table was given.") and says the fields
    acquired empty are unknown. Never raises for bad data: the problems are in the result.
    Beyond the validator's rules (and its warnings) it warns about what is often a mistake: no
    FOV table, no
    declared unit, exact copies of rows, a ``label_id`` twice in one field,
    fields without observations, wells without an observation in any field,
    missing feature values, group labels that differ only in spaces, case,
    zero padding or number against text, a plate well named in two
    conditions of one repeat, an undeclared text column that splits analysis
    groups into blocks of fields (a well or a plate under another name),
    multi-position files that repeat a ``label_id``, repeats without a
    control, and a table without a ``condition`` or ``biological_repeat`` column (name the
    column, or accept one level, ``single``: ``_single_levels``, decision 82).
    With a ``control`` (the entry's case), once the tables are
    otherwise valid, the repeats are paired as every analysis reading the control pairs them
    (``_repeat_groups.paired_tables``): a refusal (``biological_repeat`` without
    ``repeat_group``: ``repeat_group_absent``) is an error naming its code. Without a control
    nothing is paired here, although in the library the contrasts, the discovery and the
    ranking pair repeats without one.
    """
    asked = _Asked(
        feature_cols, fov_col, group_cols, observation_unit, control, fovs_from_observations
    )
    return _checked(objects, fovs, asked, PAIRED)


def check_designed_tables(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    design: str,
    own: Mapping[Any, Any] | None = None,
    **arguments: Any,
) -> DataCheck:
    """``check_tables`` with its ``arguments`` under the declared ``design`` (``Setup.design``,
    Spec ADR 0017): ``"unpaired"``, the biological repeats are not paired with the control, and
    the check says so. ``own``: with several controls (``control`` then pools them), each
    condition's own control (``Setup.own_references``), which its repeats must hold."""
    return _checked(objects, fovs, _Asked(**arguments), design, own)


class _Asked(NamedTuple):
    """The keyword arguments of ``check_tables``."""

    feature_cols: Sequence[str]
    fov_col: str | None = None
    group_cols: Sequence[str] | None = None
    observation_unit: str | None = None
    control: Mapping[str, Any] | None = None
    fovs_from_observations: bool = False


def _checked(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    asked: _Asked,
    design: str,
    own: Mapping[Any, Any] | None = None,
) -> DataCheck:
    """Every check of ``check_tables``, the repeats read as the ``design`` says."""
    feature_cols, fov_col, group_cols, observation_unit, control, rebuilt = asked
    c = Collector()
    if _not_tables(c, objects, fovs):
        return _found(c)
    given = (objects, fovs)
    _check_repeated_columns(c, objects, fovs)
    if c.has_errors():
        # Every other rule reads columns by name, which is ambiguous here.
        return _found(c)
    arguments = _read_arguments(c, feature_cols, group_cols, observation_unit, fov_col)
    feature_cols = arguments.feature_cols
    explicit = arguments.explicit

    _understand_empty_columns(c, objects, fovs, explicit)
    objects, fovs = drop_empty_optional_columns(objects, fovs, explicit)
    _check_spellings(c, objects, fovs, explicit)
    _understand_sizes(c, objects, fovs, arguments, rebuilt)
    # A missing condition or repeat column: asked, and what the report then assumes (82).
    missing = missing_levels(objects, fovs)
    for level in missing:
        c.understood.append(assumed_line(level))
        c.warning(*ask_line(level), code="level_not_recorded")

    resolved = _resolve_fov_col(c, objects, fovs, fov_col) if arguments.fov_col_usable else None
    taken: set[str] = set()
    if resolved is not None:
        objects, taken = _check_fields(c, objects, fovs, arguments, resolved, missing)
    if arguments.features_readable:
        _check_features(c, objects, feature_cols, taken)
    c.understood.append(
        f"{count(len(feature_cols), 'feature column')}: {_names(feature_cols)}."
        if feature_cols
        else "No feature column."
    )
    # Several controls: pooled where one reference is read, each condition's own beside them.
    control, own = _several_controls(c, control, own)
    # The condition IDs are read as the analyses read them, control or not (by B2).
    named = _named_by_id(c, objects, fovs, control)
    if control is not None and named is not None:
        # Without a FOV table, the fields seen in the observations are all that is known.
        _check_control(c, named, control, fovs is None)
        _check_named_conditions(c, named, own, control)
    if not c.has_errors():
        _check_as_validator(c, objects, fovs, arguments, fov_col)
    if control is not None and not c.has_errors():
        # Once the tables are valid: the pairing every analysis reading the control makes,
        # on the tables as given and the columns as declared (bx B1).
        columns = (fov_col, arguments.group_cols)
        _check_pairing(c, given, control, columns, design, own, arguments.observation_unit)
    _understand_uncompared(c, control, design)
    return _found(c)


def _several_controls(
    c: Collector, control: Any, own: Mapping[Any, Any] | None
) -> tuple[Any, Mapping[Any, Any] | None]:
    """The control as one reference population and each condition's own control
    (``split_controls``), a declaration that cannot be read so recorded as an error."""
    pooled, declared, wrong = split_controls(control)
    if wrong is not None:
        c.error(
            f"The controls cannot be read: {wrong}.",
            f"control={control!r}.",
            "Name each control with its conditions, e.g. control={'condition': {'ctrlA': "
            "['drug1'], 'ctrlB': ['drug2']}}.",
            code="control_invalid",
        )
    return pooled, own if declared is None else declared


def _check_named_conditions(
    c: Collector, fovs: pd.DataFrame, own: Mapping[Any, Any] | None, control: Any
) -> None:
    """With several controls (``control`` pools them), every condition declared must be in the
    tables: the report refuses one that is not. One in the tables and under no control is not
    compared, so it is named (#832)."""
    if not own or CONDITION_COLUMN not in fovs.columns:
        return
    held = fovs[CONDITION_COLUMN]
    if unhashable_values(held).any():
        return  # reported with the field identity
    absent = [name for name in dict.fromkeys([*own, *own.values()]) if name not in set(held)]
    if absent:
        c.error(
            f"{count(len(absent), 'condition')} declared with the controls "
            f"{'is' if len(absent) == 1 else 'are'} not in the tables.",
            f"declared: {_names(absent)}; conditions present: {_names(list(held.unique()))}.",
            "Check the spelling, or leave out what was not imaged.",
            code="condition_not_found",
        )
    pooled = _accepted(control[CONDITION_COLUMN])  # a control without a condition of its own
    alone = [name for name in held.dropna().unique() if name not in {*own, *own.values(), *pooled}]
    if alone:
        c.warning(
            f"{count(len(alone), 'condition')} {'is' if len(alone) == 1 else 'are'} under none "
            "of the controls declared.",
            f"conditions: {_names(alone)}.",
            "Described, but not compared: to compare it, list it under its control.",
            code="condition_without_control",
        )


def _understand_uncompared(c: Collector, control: Mapping[str, Any] | None, design: str) -> None:
    """Say of a declared unpaired design without a control that it compares nothing."""
    if control is None and design == UNPAIRED_DESIGN:
        c.understood.append(understood_design(False, compares=False))


def _named_by_id(
    c: Collector, objects: pd.DataFrame, fovs: pd.DataFrame | None, control: Any
) -> pd.DataFrame | None:
    """The table the control is looked up in (the FOV table, else the observations), its
    conditions named by their ``condition_id`` when the tables hold it, as the analyses name
    them (``_repeat_groups.named_by_id``, #628); ``None`` after recording why they cannot be
    named, with or without a control (a control given as a folder label, or condition IDs
    that cannot be read: the report refuses those tables whatever it compares)."""
    table = objects if fovs is None else fovs
    if CONDITION_COLUMN in table.columns and unhashable_values(table[CONDITION_COLUMN]).any():
        return table  # the identity columns are reported on their own
    declared = control if isinstance(control, Mapping) else None  # its form: _check_control
    try:
        # A repeat group that is not one label, as the pairing refuses it (bx B4).
        held = {"observation": objects} if fovs is None else {"FOV": fovs, "observation": objects}
        refuse_not_labels(held, REPEAT_GROUP_COLUMN, INVALID)
        named = named_by_id(objects, fovs, declared)
    except PairingRefused as refused:  # fallback: the refusal is a problem of the check
        folder = refused.code == FOLDER_CONTROL
        column = REPEAT_GROUP_COLUMN if refused.code == INVALID else CONDITION_ID_COLUMN
        c.error(
            f"The control cannot be read on the condition IDs ({refused.code})."
            if folder
            else f"The {_ID_WORDS[column]} cannot be read ({refused.code}).",
            f"control={dict(declared)}." if folder else f"the '{column}' column.",
            f"{str(refused)[:1].upper()}{str(refused)[1:]}.",
            code=refused.code,
        )
        return None
    return named[0] if fovs is None else named[1]


def _sentence(refused: PairingRefused) -> str:
    """A refusal's message as a sentence without its full stop."""
    return f"{str(refused)[:1].upper()}{str(refused)[1:]}"


def _pairs_nothing(
    fovs: pd.DataFrame, control: Mapping[str, Any], own: Mapping[Any, Any] | None
) -> bool:
    """Whether no repeat of the paired table holds a condition and its control: its own
    (``own``) with several controls, else ``control``."""
    if own is None:
        return pairs_nothing(fovs, control)
    return pairs_nothing_declared(fovs, None, dict(own))


def _check_shared_gels(
    c: Collector,
    objects: pd.DataFrame,
    unit: str | None,
    control: Mapping[str, Any],
    own: Mapping[Any, Any] | None,
    donors: bool,
) -> None:
    """``check_gels`` of the paired ``objects``; with different ``donors``, over the whole table."""
    of = None if own is None else {name: (name, other) for name, other in own.items()}
    within = None if donors or REPEAT_COLUMN not in objects.columns else REPEAT_COLUMN
    check_gels(c, objects, unit, control, of, within)


def _holds_screen_column(
    c: Collector, given: tuple[pd.DataFrame, pd.DataFrame | None], where: str
) -> bool:
    """Record that the tables hold the screen's column, refused as the run refuses it (cd B4)."""
    try:
        refuse_screen_column(*given)
    except PairingRefused as held:  # fallback: the refusal is a problem of the check
        said = f"The tables hold the column of the {EXPLORATORY_SCREEN} screen ({held.code})."
        c.error(said, where, f"{_sentence(held)}.", code=held.code)
        return True
    return False


def _check_pairing(
    c: Collector,
    given: tuple[pd.DataFrame, pd.DataFrame | None],
    control: Mapping[str, Any],
    columns: tuple[Any, Any],
    design: str = PAIRED,
    own: Mapping[Any, Any] | None = None,
    unit: str | None = None,
) -> None:
    """Record why the repeats cannot be paired, as the report pairs them
    (``_repeat_groups.paired_or_named``, #617): a control is read in the control of each
    repeat's own repeat group, so with ``biological_repeat`` and no valid ``repeat_group``
    the report runs the exploratory screen alone and skips the paired test across repeats
    (owner decision 68). That is a warning here, with the code, as the run goes on (Spec
    T13); tables no analysis reads (``UNREADABLE``, or conditions that cannot be named) are
    an error, as the run refuses them. The tables are paired as ``given`` (a lean
    observation table's identity attached by the pairing itself), by the one routine, with
    no rule of this check's own. Paired, the control is looked for in every repeat group
    (``check_control_repeats``), each condition's own (``own``) with several controls, and on the
    gels of blots (``check_gels``; ``unit``: what one row is)."""
    objects, fovs = given
    table, read = (objects, "observation") if fovs is None else (fovs, "FOV")
    title = "The biological repeats cannot be paired to their control"
    where = f"control={dict(control)}; the {read} table."
    names = [*declared_conditions(control, CONDITION_COLUMN), *(own or {})]
    try:
        paired = paired_or_named(objects, table, names=names, field=columns)
    except PairingRefused as refused:  # fallback: the refusal is a problem of the check
        c.error(f"{title} ({refused.code}).", where, f"{_sentence(refused)}.", code=refused.code)
        return
    refused = paired[4]
    declared = design == UNPAIRED_DESIGN
    if refused is None:
        _check_shared_gels(c, paired[0], unit, control, own, declared)
    unpaired = declared or (refused is None and _pairs_nothing(paired[1], control, own))
    screened = (refused is not None or unpaired) and CONDITION_COLUMN in control
    if screened and _holds_screen_column(c, given, where):
        return
    if declared:
        if refused is None and REPEAT_COLUMN not in paired[1].columns:
            refused = without_repeat_group()
        check_unpaired_design(c, paired[1], control, refused)
        return
    if refused is not None:  # the run screens the conditions without the paired test (68)
        said = f"{title} ({refused.code}): only the {EXPLORATORY_SCREEN} screen can run."
        c.warning(said, where, f"{_sentence(refused)}. Until then, {SCREEN}.", code=refused.code)
        return
    check_control_repeats(c, paired[1], control, paired[3], own)


def _found(c: Collector) -> DataCheck:
    """The check's result: the problems and what was understood, as collected."""
    return DataCheck(tuple(c.problems), tuple(c.understood))


def validate_input_tables(
    objects: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    fov_col: str | None = None,
    fovs: pd.DataFrame | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
) -> ValidatedInput:
    """Validate linked observation/FOV tables using MorphoBricks conventions.

    ``objects`` holds one row per phenotype observation (the name is kept for
    backwards compatibility; rows may be cells, nuclei, patches, slices, ...),
    ``fovs`` one row per acquired field, fields without observations included.
    The rules, all described column by column in ``docs/common/data_format.md``:

    - ``feature_cols`` are named explicitly, once each, in an ordered sequence
      (not a set), and hold real numbers; NaN is kept (never imputed or
      dropped), infinity and complex values are refused. A within-field
      coordinate (``z``, ``z0``, ``z1``, ``c``, ``t``) is never a feature
      (``planes_as_features`` turns a feature into one per plane).
    - The field identifier is ``fov_col``, or the first of ``position_id``,
      ``image_file`` and ``fov_id`` present in the tables; the analysis groups
      are ``group_cols``, or the MorphoBricks ``condition``,
      ``biological_repeat`` and ``technical_repeat`` present, and all of these
      are part of the field identity. Identity values are complete labels (no
      missing or blank value, no list). Near-miss spellings
      (``Biological_Repeat``, ``bio_repeat``, ``technical.repeat``, ``Z``) are
      refused unless named explicitly. The former name ``repeat`` is refused even
      then, naming ``biological_repeat``.
    - An optional shared column (``position_id``, ``technical_repeat``) empty
      in every row of a table is read as absent from it; when only the
      observation table's copy is empty, the FOV table's values are used.
      Group columns held only by the FOV table are attached to the
      observations through the field identifier (with the other group
      columns when a field name restarts in each repeat).
    - A position spread over several files must tell its files apart by
      ``z``/``c``/``t``; with an automatically chosen file-level identifier,
      fields that each hold one plane of a varying ``z``/``c``/``t`` are
      refused (a warning with one row per field).
    - A table made from RGB images holds one stain setting (``rgb_preset``),
      unless that column is a group.
    - ``fovs`` lists every observation's field exactly once. Without it the
      FOV table is rebuilt from the observations, with a warning and
      ``ValidatedInput.fovs_from_observations=True``: fields without
      observations are then missing.
    - ``observation_unit`` says what one row is; when omitted, rows are
      assumed to be objects and results record
      ``observation_unit_declared=False``.

    When the tables are refused, the error (same type, first line unchanged)
    carries the full ``check_tables`` report: every problem, where, and how
    to fix it.
    """
    arguments = {
        # An iterator is read once here, so that the report sees the same names.
        "feature_cols": tuple(feature_cols) if isinstance(feature_cols, Iterator) else feature_cols,
        "fov_col": fov_col,
        "fovs": fovs,
        "group_cols": tuple(group_cols) if isinstance(group_cols, Iterator) else group_cols,
        "observation_unit": observation_unit,
    }
    try:
        return _validate_input_tables(objects, **arguments)
    except (ValueError, TypeError) as exc:
        try:
            report = check_tables(objects, **arguments).summary(detail="full")
        except Exception:  # noqa: BLE001 -- the report is a courtesy; never hide the real error
            raise exc from None
        raise type(exc)(f"{exc}\n\n{report}") from exc


__all__ = ["DataCheck", "Problem", "check_designed_tables", "check_tables", "validate_input_tables"]
