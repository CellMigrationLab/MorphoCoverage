"""Biological repeats are paired by their confirmed repeat group, never by folder label (#617).

The MorphoBricks FOV key keeps the **source** repeat, the folder label, in
``biological_repeat``; the canonical repeat ID the user confirmed is added beside it as
``repeat_group`` (MorphoBricks-Spec experiment-v1 section 3.4, ADR 0001 AQ5). Two folders of
different conditions may be one repeat under different names (``CTRL/rep1`` with
``DrugA/experiment_23``: fixture ``v03``), and one folder name may be two repeats (``rep1`` of
``CTRL`` in ``Day1``, ``rep1`` of ``DrugA`` in ``Day2``: fixture ``v30``). Grouping and pairing
must use ``repeat_group``: the pairing of conditions and families and every statement about
biological N. A consumer must not pair by ``biological_repeat`` and must not fall back to
folder-name grouping.

``paired_tables`` is the one place that reads the column. When the FOV table has a
``biological_repeat`` column it requires ``repeat_group`` beside it and checks it: a value in
every field, one repeat group per folder of a condition (``repeat_group`` is a function of the
key) and at most one folder of a condition per repeat group (otherwise the pairing is
ambiguous), and the observation table's copy, when it has one, equal to the FOV table's.
Anything else is refused (``PairingRefused``, its ``code`` naming the reason); nothing is
guessed and nothing falls back to the folder label. A valid column then replaces the folder
label by the repeat group in working copies of the tables, so every paired analysis behind it
pairs, normalises and counts repeats by the repeat group. When every folder label already
equals its repeat group the tables are returned as given, so those analyses are unchanged.

Within a condition a folder and its repeat group correspond one to one (the checks above), so
the working copies identify every field exactly as the given tables do.

Conditions are named by their ``condition_id`` the same way (MC-1): with that column beside the
MorphoBricks ``condition`` folder label, each folder must have one ID in every field and each ID
one folder, and the working copies name every condition by its ID, so a control is declared by
its ID (``ctrl``, not the folder ``control``: a folder label that is not an ID is refused with
the ID to use). The analyses that pair take ``repeat_col="repeat_group"`` by default
(``pair_by_repeat_group``); naming ``repeat_col="biological_repeat"`` while the tables hold
``repeat_group`` asks to pair by folder label and is refused. The given tables are never changed,
and ``Pairing`` keeps every folder label beside its ID, for the outputs to name both
(experiment-v1 section 3.4: the source label is never replaced in what the user reads).
The IDs are read and the declared names checked in ``_condition_ids`` (re-exported here);
``named_by_id`` names the conditions by their IDs, the repeats as given, for the analyses
that do not pair (#628).

The figures place one column as their biological-repeat level (``repeat_level``, #642): the
canonical ``repeat_group`` when the analysis groups name it, else ``biological_repeat``. Both
in the analysis groups are refused rather than one chosen without a word.

Shared-private: called by the paired analyses (``sampling_unit``, ``retrospective``,
``normalize``), the workflows and the figures (``plots``, ``plots_pairwise``, ``_plots_text``).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ._condition_ids import (
    FOLDER_CONTROL,
    ID_DISAGREES,
    ID_EMPTY,
    ID_INCOMPLETE,
    ID_INVALID,
    ID_MERGED,
    ID_NO_SOURCE,
    ID_SPLIT,
    NOT_FOUND,
    PairingRefused,
    checked_condition_ids,
    declared_conditions,
    held_conditions,
    refuse_folder_names,
    refuse_not_labels,
    refuse_unmatched,
)
from ._control import VS, control_mask
from ._field_identity import with_field_identity
from ._repeat_checks import (
    _BY_GROUP,
    ABSENT,
    DISAGREES,
    EMPTY,
    FOLDER_PAIRING,
    INCOMPLETE,
    INVALID,
    MERGED,
    NO_SOURCE,
    SCREEN_COLUMN,
    SPLIT,
    _checked_groups,
)
from ._statistics_roles import EXPLORATORY_SCREEN, REPRODUCIBILITY_ROLE, screen_role
from ._too_few import WHERE_ENOUGH
from ._wording import UNPAIRED_COLUMN, UNPAIRED_REPEAT_COLUMN
from .metadata import (
    CONDITION_COLUMN,
    CONDITION_ID_COLUMN,
    REPEAT_COLUMN,
    REPEAT_GROUP_COLUMN,
)

CODES = (
    ABSENT,
    EMPTY,
    SPLIT,
    MERGED,
    DISAGREES,
    NO_SOURCE,
    INVALID,
    INCOMPLETE,
    FOLDER_PAIRING,
    SCREEN_COLUMN,
    ID_EMPTY,
    ID_SPLIT,
    ID_MERGED,
    ID_DISAGREES,
    ID_NO_SOURCE,
    ID_INVALID,
    ID_INCOMPLETE,
    FOLDER_CONTROL,
    NOT_FOUND,
)

# The columns a figure's biological-repeat level can be, the canonical one first (``repeat_level``).
REPEAT_LEVEL_COLUMNS = (REPEAT_GROUP_COLUMN, REPEAT_COLUMN)


@dataclass(frozen=True)
class Pairing:
    """How the repeats were paired and the conditions named: ``renamed`` maps each
    ``(condition folder, repeat folder)`` whose repeat group differs from its label to that
    group, ``conditions`` each condition folder whose ``condition_id`` differs from it to the
    ID (both empty when every label is its ID, or when nothing was paired), and ``folders``
    each ``(condition ID, repeat group)`` of the working tables to its ``(condition folder,
    repeat folder)`` when anything was renamed (the repeat ``None`` without repeats)."""

    renamed: dict[tuple[Any, Any], Any]
    conditions: dict[Any, Any] = field(default_factory=dict)
    folders: dict[tuple[Any, Any], tuple[Any, Any]] = field(default_factory=dict)

    def folder_of(self, condition: Any, repeat: Any = None) -> str | None:
        """``"control/rep1"``: the folders of a working-table condition and repeat when they
        differ from it, else ``None`` (also for a pair the tables do not hold)."""
        path = _folder_path(self, condition, repeat)
        same = "/".join(str(part) for part in (condition, repeat) if part is not None)
        return None if path is None or path == same else path


def paired_tables(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    condition_col: str = CONDITION_COLUMN,
    others: Sequence[pd.DataFrame] = (),
    names: Iterable[Any] = (),
    selected: Iterable[Any] = (),
    repeats: bool = True,
    field: tuple[str | None, Sequence[str] | None] = (None, None),
) -> tuple[pd.DataFrame, pd.DataFrame, list[pd.DataFrame], Pairing]:
    """The tables with each folder label replaced by its repeat group and each condition
    folder by its ``condition_id``, and the pairing.

    Without a ``biological_repeat`` column in the FOV table the repeats are left as given
    (one implicit repeat, as before). With one, ``repeat_group`` must be beside it and valid
    (module docstring), else ``PairingRefused``; so must ``condition_id`` when the tables hold
    it. ``names`` are the conditions the caller declared (a control): a folder label that is
    not an ID is refused (``FOLDER_CONTROL``). ``selected`` are declared conditions that must
    each select one (a positive control, an experiment mapping's keys): one that matches no
    condition is refused (``NOT_FOUND``) after the folder labels. ``others`` (feature tables
    holding the FOV key) are relabelled the same way. When every label is its ID the tables
    are returned as given (not copied). ``repeats=False`` leaves the repeats as given and names
    the conditions alone, with the same checks, for tables whose repeats cannot be paired
    (``paired_inputs``), so the analyses name the conditions as the overview does (#628).

    A lean table (the observations, or one of ``others``) that leaves the condition or the
    repeat to the FOV table is read with them attached through the field identifier, as the
    validator attaches them (``_field_identity.with_field_identity``; ``field`` is the
    ``(fov_col, group_cols)`` the validator is given), so the data check and every analysis
    pair the same representation of the tables (ChatGPT review bx, B1).
    """
    lean = (objects, *others)
    objects, *others = (with_field_identity(t, fovs, *field) for t in lean)
    groups = _checked_groups(objects, fovs, condition_col) if repeats else {}
    ids = checked_condition_ids(objects, fovs, condition_col)
    selected = list(selected)
    refuse_folder_names([*names, *selected], ids)
    refuse_unmatched(selected, held_conditions(objects, fovs, ids, condition_col))
    pairing = _pairing(groups, ids)
    if not pairing.renamed and not pairing.conditions:
        return lean[0], fovs, list(lean[1:]), pairing
    tables = [_relabelled(t, groups, ids, condition_col) for t in (objects, fovs, *others)]
    return tables[0], tables[1], tables[2:], pairing


# The refusals no analysis reads the tables under: a declaration to correct, or an ID that is
# not a label. Every other refusal of the repeats leaves the exploratory screen
# (``paired_or_named``).
UNREADABLE = (FOLDER_CONTROL, NOT_FOUND, INVALID)
SCREEN = (
    f"the {EXPLORATORY_SCREEN} screen still runs {WHERE_ENOUGH}, each condition against the "
    f"control over the whole table ({screen_role('observation')}); the paired t-test on the "
    f"biological repeat means, which {REPRODUCIBILITY_ROLE}, is skipped"
)


def paired_or_named(
    objects: pd.DataFrame, fovs: pd.DataFrame, strict: bool = False, **read: Any
) -> tuple[pd.DataFrame, pd.DataFrame, list[pd.DataFrame], Pairing, PairingRefused | None]:
    """``paired_tables``, or, when the repeats cannot be paired, the tables with their
    conditions named alone (``repeats=False``) and the refusal (owner decision 68): what the
    report then reads, and what the data check then warns of, by this one routine. A refusal
    no analysis reads the tables under (``UNREADABLE``), any refusal with ``strict`` (the
    planning workflows), and conditions that cannot be named are raised."""
    try:
        return (*paired_tables(objects, fovs, **read), None)
    except PairingRefused as refused:  # fallback: the refusal is returned, and reported
        if strict or refused.code in UNREADABLE:
            raise
        return (*paired_tables(objects, fovs, **read, repeats=False), refused)


def refuse_screen_column(*tables: pd.DataFrame | None) -> None:
    """Refuse tables holding ``UNPAIRED_COLUMN``, or ``UNPAIRED_REPEAT_COLUMN``, its name
    under a declared unpaired design (``SCREEN_COLUMN``), when the exploratory
    screen of repeats that cannot be paired will read them: the screen keeps the repeat
    folders under that name, and a column of the user's is never overwritten. Called by the
    pairing the report makes (``_pairing.paired_inputs``, so the entry's preflight too) and by
    the data check, before anything is computed (ChatGPT review cd, B4)."""
    held = [
        name
        for name in (UNPAIRED_COLUMN, UNPAIRED_REPEAT_COLUMN)
        if any(t is not None and name in t.columns for t in tables)
    ]
    if held:
        raise PairingRefused(
            SCREEN_COLUMN,
            f"the tables hold a column {held[0]!r}, the name the exploratory screen of "
            "repeats that cannot be paired keeps the repeat folders under: rename that column, "
            f"or pair the repeats ({REPEAT_GROUP_COLUMN!r})",
        )


def pairs_nothing(fovs: pd.DataFrame, control: Mapping[str, Any] | None) -> bool:
    """Whether the paired working table ``fovs`` (its repeats by their confirmed repeat
    groups) is an unpaired design for ``control``: some repeat holds another condition, and
    none of those holds the control too (Spec ``W_REFERENCE_UNPAIRED``). Read from the
    metadata alone, before anything is computed: the data check warns of it, and the report,
    which then runs the exploratory screen, refuses the screen's column first
    (``refuse_screen_column``)."""
    if not control or REPEAT_COLUMN not in fovs.columns:
        return False
    if any(column not in fovs.columns for column in control):
        return False
    is_control = control_mask(fovs, control)
    with_control = set(fovs.loc[is_control, REPEAT_COLUMN])
    others = set(fovs.loc[~is_control, REPEAT_COLUMN])
    return bool(others) and not others & with_control


def pairs_nothing_declared(fovs: pd.DataFrame, control: Any, own: dict[Any, Any] | None) -> bool:
    """Whether the declared design pairs nothing: some condition has its own control (``own``,
    else ``control``) among the conditions of ``fovs``, and none shares a biological repeat
    with it. Read over every condition, never over the conditions one figure shows; ``False``
    without a declared control or without the condition and repeat columns."""
    if CONDITION_COLUMN not in fovs.columns or REPEAT_COLUMN not in fovs.columns:
        return False
    own = own or {}
    repeats = fovs.groupby(CONDITION_COLUMN, sort=False)[REPEAT_COLUMN].agg(set)
    pairs = [
        (condition, own.get(condition, control))
        for condition in repeats.index
        if own.get(condition, control) is not None
        and own.get(condition, control) != condition
        and own.get(condition, control) in repeats.index
    ]
    return bool(pairs) and not any(repeats[c] & repeats[r] for c, r in pairs)


def pair_by_repeat_group(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    repeat_col: str | None,
    condition_col: str = CONDITION_COLUMN,
    control: Mapping[str, Any] | None = None,
    *,
    field: tuple[str | None, Sequence[str] | None] = (None, None),
) -> tuple[pd.DataFrame, pd.DataFrame, str | None, Pairing]:
    """The tables an analysis pairing by ``repeat_col`` reads, the repeat column to use in
    them, and the pairing.

    ``repeat_group`` (the default of the analyses) pairs by the repeat groups
    (``paired_tables``): the working tables carry each group in ``biological_repeat``, which
    is returned as the column to use. ``biological_repeat`` named explicitly pairs by folder
    label, refused while the tables hold ``repeat_group`` (``FOLDER_PAIRING``), else read as
    before (refused when the tables hold ``biological_repeat`` without ``repeat_group``).
    Another column is the caller's own declaration of the repeats, and ``None`` compares
    within the whole table: both are used as given, and only the conditions are named by
    their IDs. ``control`` names the control (by ``condition_id`` when the tables hold it).
    ``field`` is the analysis's ``(fov_col, group_cols)``, as the validator is given them: a
    lean table's condition and repeat are attached through them before the pairing, as
    ``check_tables`` and the report attach them (``paired_tables``).
    """
    names = declared_conditions(control, condition_col)
    if repeat_col == REPEAT_COLUMN and any(
        REPEAT_GROUP_COLUMN in table.columns for table in (objects, fovs)
    ):
        raise PairingRefused(
            FOLDER_PAIRING,
            f"repeat_col={REPEAT_COLUMN!r} pairs by folder name, while the tables hold "
            f"{REPEAT_GROUP_COLUMN!r}: {_BY_GROUP}. Leave repeat_col at its default, "
            f"{REPEAT_GROUP_COLUMN!r}, to pair the repeats as confirmed",
        )
    if repeat_col in (REPEAT_GROUP_COLUMN, REPEAT_COLUMN):
        paired = paired_tables(objects, fovs, condition_col=condition_col, names=names, field=field)
        return paired[0], paired[1], REPEAT_COLUMN, paired[3]
    objects, fovs, pairing = named_by_id(objects, fovs, control, condition_col)
    return objects, fovs, repeat_col, pairing


def repeat_level(group_cols: Iterable[str] | None) -> str:
    """The column a figure places as its biological-repeat level, from the analysis groups.

    ``repeat_group`` when ``group_cols`` name it: the repeats are kept apart, and labelled, by
    their confirmed repeat groups. Else ``biological_repeat``, as before (absent from the tables,
    each condition is one cluster). ``group_cols`` naming both are refused (``ValueError``): a
    figure has one repeat level, and keeping the folder label apart beside the repeat group
    would split or pair repeats by folder label, so neither is chosen in silence.
    """
    named = [c for c in REPEAT_LEVEL_COLUMNS if c in (group_cols or ())]
    if len(named) > 1:
        raise ValueError(
            f"group_cols hold both {REPEAT_GROUP_COLUMN!r} and {REPEAT_COLUMN!r}, and a figure "
            f"has one biological-repeat level: {_BY_GROUP}. Leave {REPEAT_COLUMN!r} out of "
            "group_cols"
        )
    return named[0] if named else REPEAT_COLUMN


def named_by_id(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None = None,
    control: Mapping[str, Any] | None = None,
    condition_col: str = CONDITION_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame | None, Pairing]:
    """The tables with each condition folder replaced by its ``condition_id`` (the repeats as
    given), and the pairing, for an analysis that reads conditions without pairing repeats
    (``check_tables``, ``scan_design``, the figures): ``control`` names conditions by their IDs,
    a folder label that is not an ID refused (``FOLDER_CONTROL``). Without the column, or with
    a condition column of the caller's own, the tables are returned as given. ``fovs`` may be
    ``None`` (the observation table then carries the IDs); tables that are not DataFrames are
    returned as given, for the analysis's own check to refuse."""
    if not isinstance(objects, pd.DataFrame) or not isinstance(fovs, (pd.DataFrame, type(None))):
        return objects, fovs, Pairing({})
    ids = checked_condition_ids(objects, objects if fovs is None else fovs, condition_col)
    refuse_folder_names(declared_conditions(control, condition_col), ids)
    pairing = _pairing({}, ids)
    if not pairing.conditions:
        return objects, fovs, pairing
    named = _relabelled(objects, {}, ids, condition_col)
    return named, None if fovs is None else _relabelled(fovs, {}, ids, condition_col), pairing


def repeat_groups(
    objects: pd.DataFrame, fovs: pd.DataFrame, *, condition_col: str = CONDITION_COLUMN
) -> dict[tuple[Any, Any], Any]:
    """Each ``(condition, folder label)`` whose repeat group is not its label, mapped to the
    group; refused (``PairingRefused``) as ``paired_tables`` says. A table using the former
    name ``repeat`` is refused first, naming ``biological_repeat``."""
    return _renamed(_checked_groups(objects, fovs, condition_col))


def _renamed(groups: dict[tuple[Any, Any], Any]) -> dict[tuple[Any, Any], Any]:
    """The folders whose repeat group is not their label."""
    return {key: group for key, group in groups.items() if str(key[-1]) != str(group)}


def _pairing(groups: dict[tuple[Any, Any], Any], ids: dict[Any, Any]) -> Pairing:
    """The ``Pairing`` of the checked repeat groups and condition IDs (every folder)."""
    renamed = _renamed(groups)
    conditions = {folder: cid for folder, cid in ids.items() if str(folder) != str(cid)}
    if not renamed and not conditions:
        return Pairing({})
    folders = {
        (ids.get(condition, condition), group): (condition, label)
        for (condition, label), group in groups.items()
    }
    for folder, cid in ids.items():
        folders.setdefault((cid, None), (folder, None))
    return Pairing(renamed, conditions, folders)


def _relabelled(
    table: pd.DataFrame,
    groups: dict[tuple[Any, Any], Any],
    ids: dict[Any, Any],
    condition_col: str,
) -> pd.DataFrame:
    """``table`` with each folder label replaced by its repeat group and each condition folder
    by its ID (a copy); ``groups`` holds every folder, so a table without the condition column
    is relabelled only where each label has one group whatever the condition."""
    has_repeat = REPEAT_COLUMN in table.columns and bool(groups)
    has_condition = condition_col in table.columns and bool(ids)
    if not has_repeat and not has_condition:
        return table
    out = table.copy()
    if has_repeat:
        labels = table[REPEAT_COLUMN]
        if condition_col in table.columns:
            pairs = list(zip(table[condition_col], labels, strict=True))
        else:
            by_label = _by_label(groups)
            pairs = [(None, label) for label in labels]
            groups = {(None, label): group for label, group in by_label.items()}
        relabelled = [_mapped(groups, _pair(pair), REPEAT_GROUP_COLUMN) for pair in pairs]
        out[REPEAT_COLUMN] = pd.Series(relabelled, index=table.index, dtype=object)
    if has_condition:
        named = [_mapped(ids, c, CONDITION_ID_COLUMN) for c in table[condition_col]]
        out[condition_col] = pd.Series(named, index=table.index, dtype=object)
    return out


def _mapped(known: Mapping[Any, Any], key: Any, column: str) -> Any:
    """The ID of a folder (``key``: a condition, or a ``(condition, label)`` pair). A folder
    the FOV table does not list has no ID and is refused, never left under its folder label
    among the IDs (ChatGPT reviews bx, B2, and by, B4); a missing or unhashable label is left
    for the validator, which refuses it by name."""
    label = key[-1] if isinstance(key, tuple) else key
    if not isinstance(label, Hashable) or (pd.api.types.is_scalar(label) and pd.isna(label)):
        return label
    if key in known:
        return known[key]
    code = INCOMPLETE if column == REPEAT_GROUP_COLUMN else ID_INCOMPLETE
    where = "/".join(str(part) for part in (key if isinstance(key, tuple) else (key,)) if part)
    raise PairingRefused(
        code,
        f"a table holds the folder {where!r}, which the FOV table does not list, so its "
        f"{column!r} is unknown: list every field of every table in the FOV table",
    )


def _by_label(groups: dict[tuple[Any, Any], Any]) -> dict[Any, Any]:
    """The repeat group by folder label alone, for a table without the condition column;
    refused when one label is in different groups in two conditions (one of them may keep
    the label as its group)."""
    by_label: dict[Any, Any] = {}
    for (_, label), group in groups.items():
        if str(by_label.setdefault(label, group)) != str(group):
            raise PairingRefused(
                SPLIT,
                f"a table without the condition column holds the folder {label!r}, which is "
                "in different repeat groups in different conditions: add the condition column",
            )
    return by_label


def _pair(pair: tuple[Any, Any]) -> tuple[Any, Any]:
    """A ``(condition, label)`` key, hashable whatever the values."""
    return tuple(value if isinstance(value, Hashable) else str(value) for value in pair)


def with_folders(table: pd.DataFrame, pairing: Pairing) -> pd.DataFrame:
    """A per-repeat table (``condition``, ``biological_repeat``, and ``control_condition`` when
    it has one) with each row's folders beside its IDs, ``folder`` and ``control_folder``
    (``"DrugA/experiment_23"``), when the pairing renamed anything; else the table as given."""
    held = {CONDITION_COLUMN, REPEAT_COLUMN} <= set(table.columns)
    if not pairing.folders or not held or "folder" in table.columns:
        return table
    out = table.copy()
    position = list(out.columns).index(REPEAT_COLUMN) + 1
    sides = [("folder", CONDITION_COLUMN), ("control_folder", "control_condition")]
    references = out.get("control_condition", pd.Series([None] * len(out), index=out.index))
    for name, column in sides:
        if column not in out.columns:
            continue
        compared = column == CONDITION_COLUMN
        rows = zip(out[column], out[REPEAT_COLUMN], references, strict=True)
        folders = [
            _row_folder(pairing, *row) if compared else _folder_path(pairing, *row[:2])
            for row in rows
        ]
        out.insert(position, name, folders)
        position += 1
    return out


def _row_folder(pairing: Pairing, condition: Any, repeat: Any, reference: Any) -> str | None:
    """The folders of a per-repeat row's condition; a comparison's row, labelled ``"DrugA vs
    CTRL"`` (``_control.comparison_label``), is its treated condition's."""
    found = _folder_path(pairing, condition, repeat)
    suffix = f"{VS}{reference}"
    if found is None and isinstance(condition, str) and condition.endswith(suffix):
        found = _folder_path(pairing, condition[: -len(suffix)], repeat)
    return found


def _folder_path(pairing: Pairing, condition: Any, repeat: Any) -> str | None:
    """``"DrugA/experiment_23"``: the folders of a working-table condition and repeat, ``None``
    for a pair the tables do not hold (never the IDs written as if they were folders)."""
    found = pairing.folders.get((condition, repeat)) or pairing.folders.get((condition, None))
    if found is None:
        return None
    return "/".join(str(part) for part in found if part is not None)


def pairing_note(pairing: Pairing) -> str | None:
    """The sentences naming the folders paired, and the conditions named, under another name
    (``None`` when none is): each folder label beside its ID."""
    sentences = []
    if pairing.renamed:
        parts = [
            f"{label}{'' if condition is None else f' ({condition})'} = {group}"
            for (condition, label), group in sorted(pairing.renamed.items(), key=str)
        ]
        sentences.append(
            f"Repeats are paired by their repeat group ({REPEAT_GROUP_COLUMN}), not by folder "
            f"label: {'; '.join(parts)}."
        )
    if pairing.conditions:
        parts = [
            f"{cid} (folder {folder})"
            for folder, cid in sorted(pairing.conditions.items(), key=str)
        ]
        sentences.append(
            f"Conditions are named by their ID ({CONDITION_ID_COLUMN}), each beside its folder "
            f"label: {'; '.join(parts)}."
        )
    return " ".join(sentences) or None


__all__ = [
    "ABSENT",
    "CODES",
    "DISAGREES",
    "EMPTY",
    "FOLDER_CONTROL",
    "FOLDER_PAIRING",
    "ID_DISAGREES",
    "ID_EMPTY",
    "ID_INCOMPLETE",
    "ID_INVALID",
    "ID_MERGED",
    "ID_NO_SOURCE",
    "ID_SPLIT",
    "INCOMPLETE",
    "INVALID",
    "MERGED",
    "NOT_FOUND",
    "NO_SOURCE",
    "REPEAT_GROUP_COLUMN",
    "REPEAT_LEVEL_COLUMNS",
    "SCREEN",
    "SCREEN_COLUMN",
    "SPLIT",
    "UNREADABLE",
    "Pairing",
    "PairingRefused",
    "checked_condition_ids",
    "declared_conditions",
    "held_conditions",
    "named_by_id",
    "pair_by_repeat_group",
    "paired_or_named",
    "paired_tables",
    "pairing_note",
    "pairs_nothing",
    "pairs_nothing_declared",
    "refuse_folder_names",
    "refuse_not_labels",
    "refuse_screen_column",
    "refuse_unmatched",
    "repeat_groups",
    "repeat_level",
    "with_folders",
]
