"""The rules of ``data_check.check_tables``, one function per kind of problem (private).

Each rule reads the tables, records problems on a ``Collector`` in plain words
(what is wrong, where, how to fix it) and never raises for bad data.

Shared-private: every ``_check_*`` rule, ``_attach``, ``_resolve_fov_col``,
``_resolve_groups``, ``_names`` and ``_tables``, used by ``data_check``; ``_loose``
(labels that print alike) by ``retrospective.overview``. The feature-column rule is in
``_feature_rules``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from ._condition_ids import PairingRefused
from ._control import control_mask, control_name, control_text
from ._copy_rules import check_copies
from ._data_problems import (  # noqa: F401  (re-exported)
    ERROR,
    EXAMPLES,
    WARNING,
    Collector,
    Problem,
    _examples,
    _names,
    _value,
)
from ._repeat_groups import pairs_nothing_declared
from ._unpaired import unpaired_check
from ._unpaired_declared import (
    DECLARE_UNPAIRED,
    near_identical,
    shared_repeats,
    uncounted,
    understood_design,
)
from ._wording import count
from .metadata import (
    CONDITION_COLUMN,
    EMPTY_MEANS_ABSENT,
    MORPHOBRICKS_FOV_CANDIDATES,
    MORPHOBRICKS_GROUP_COLUMNS,
    REPEAT_COLUMN,
    REPEAT_GROUP_COLUMN,
    WITHIN_FOV_METADATA_COLUMNS,
    attach_mapping,
    canonical_spelling,
    empty_values,
    near_miss_advice,
    repeated_names,
)
from .metadata import _tables as _linked_tables
from .schema import (
    unhashable_values,
)


def _tables(objects: pd.DataFrame, fovs: pd.DataFrame | None) -> list[tuple[str, pd.DataFrame]]:
    """The linked tables, named as these messages name them (``metadata._tables``)."""
    return _linked_tables(objects, fovs, ("observation table", "FOV table"))


def _check_spellings(
    c: Collector, objects: pd.DataFrame, fovs: pd.DataFrame | None, explicit: Sequence[str]
) -> None:
    """Near-miss spellings of the MorphoBricks columns (``bio_repeat``, ``Z``)."""
    for name, table in _tables(objects, fovs):
        for column in table.columns:
            if column in explicit:
                continue
            meant = canonical_spelling(column)
            if meant is not None:
                kind = (
                    "the within-field coordinate"
                    if meant in WITHIN_FOV_METADATA_COLUMNS
                    else "the MorphoBricks column"
                )
                c.error(
                    f"Column {column!r} looks like {kind} {meant!r} "
                    "but is spelt differently, so it would be ignored.",
                    f"{name}, column {column!r}.",
                    near_miss_advice(column, meant),
                )


def _resolve_fov_col(
    c: Collector, objects: pd.DataFrame, fovs: pd.DataFrame | None, fov_col: str | None
) -> str | None:
    """The field identifier, or ``None`` after recording why none can be used."""
    if fov_col is not None:
        missing = [name for name, t in _tables(objects, fovs) if fov_col not in t.columns]
        if missing:
            c.error(
                f"The field identifier fov_col={fov_col!r} is not a column of the "
                f"{' and the '.join(missing)}.",
                f"columns present: {_names(list(objects.columns))}.",
                "Pass the name of the column that identifies each acquired field.",
            )
            return None
        return fov_col
    for candidate in MORPHOBRICKS_FOV_CANDIDATES:
        in_objects = candidate in objects.columns
        in_fovs = fovs is not None and candidate in fovs.columns
        if not in_objects and not in_fovs:
            continue
        if fovs is not None and in_objects != in_fovs:
            present, absent = (
                ("observation table", "FOV table")
                if in_objects
                else ("FOV table", "observation table")
            )
            c.error(
                f"The field identifier {candidate!r} is in the {present} but not in the {absent}.",
                f"{present}, column {candidate!r}.",
                f"Add {candidate!r} to the {absent} so each observation can be matched to its "
                "field.",
            )
            return None
        return candidate
    c.error(
        "No column identifies the acquired fields.",
        f"observation table columns: {_names(list(objects.columns))}.",
        "Add 'position_id' (one value per stage position), or 'image_file' when one file is "
        "one field, or name your column (a field, a well, an animal) with fov_col=... Without any, "
        "report(objects, None, setup) reads each row as its own sampling unit.",
    )
    return None


def _resolve_groups(
    c: Collector,
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    group_cols: Sequence[str] | None,
    fov_col: str,
) -> tuple[list[str], list[str]]:
    """The analysis groups and the identity columns, after checking both tables hold them
    and that ``group_cols`` names each column once."""
    if group_cols is not None:
        groups = list(dict.fromkeys(group_cols))
        repeated = repeated_names(group_cols)
        if repeated:
            c.error(
                "A group column is named more than once.",
                f"group_cols={list(group_cols)}: {_names(repeated)} repeated.",
                "Name each group column once.",
            )
    else:
        groups = [g for g in MORPHOBRICKS_GROUP_COLUMNS if _in_either(g, objects, fovs)]
    identity = list(groups) + [
        g
        for g in MORPHOBRICKS_GROUP_COLUMNS
        if g not in groups and g != fov_col and _in_either(g, objects, fovs)
    ]
    for column in identity:
        _check_group_column(c, column, objects, fovs, group_cols)
    return groups, identity


def _in_either(column: str, objects: pd.DataFrame, fovs: pd.DataFrame | None) -> bool:
    """Whether the observation table or the FOV table holds ``column``."""
    return column in objects.columns or (fovs is not None and column in fovs.columns)


def _check_group_column(
    c: Collector,
    column: str,
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    group_cols: Sequence[str] | None,
) -> None:
    """A group column in some table, and in the FOV table when the observations hold it."""
    in_objects = column in objects.columns
    in_fovs = fovs is not None and column in fovs.columns
    if not in_objects and not in_fovs:
        c.error(
            f"The group column {column!r} is in neither table.",
            f"group_cols={list(group_cols or [])}.",
            f"Add {column!r} to the FOV table, or leave it out of group_cols.",
        )
    elif in_objects and fovs is not None and not in_fovs:
        # A named group column too: the validator requires every key column in the FOV table.
        c.error(
            f"{column!r} is in the observation table but not in the FOV table.",
            f"observation table, column {column!r}.",
            f"Add {column!r} to the FOV table too, so fields without observations keep their "
            "group.",
        )


def _unlisted_fix(spelling: str) -> str:
    """The advice for observations of fields the FOV table does not list (``spelling``: what
    must be spelt alike, with its verb). An entry may leave a field out of its FOV table on
    purpose (a failed image), so adding it back is advised only for a field that was sampled:
    a failed field counted as sampled would be wrong (#710)."""
    return (
        "Either add those fields to the FOV table, if they were sampled, or leave their "
        "observations out, if the field was left out on purpose (for example a failed image; "
        f"the entry's status table says why). Also check that {spelling} spelt the same way in "
        "both tables."
    )


def _attach(
    c: Collector,
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    fov_col: str,
    identity: Sequence[str],
) -> pd.DataFrame:
    """Copy FOV-table-only group columns onto the observations, when unambiguous.

    The copied columns are marked in ``enriched.attrs["attached"]``, so a missing
    value is reported once, in the FOV table it came from.
    """
    if fovs is None or fov_col not in fovs.columns:
        return objects
    enriched = objects.copy()
    enriched.attrs["attached"] = []
    unknown_reported = False
    for column in identity:
        if column in enriched.columns or column not in fovs.columns:
            continue
        # Through (repeat, field) when a field name restarts in each repeat, as the validator.
        key, mapping = attach_mapping(enriched, fovs, column, identity, fov_col)
        if fov_col in enriched.columns and not unknown_reported:
            present = pd.MultiIndex.from_frame(enriched[key]) if len(key) > 1 else enriched[fov_col]
            listed = pd.MultiIndex.from_frame(fovs[key]) if len(key) > 1 else fovs[fov_col]
            unknown = pd.Series(~np.asarray(present.isin(listed)), index=enriched.index)
            if unknown.any():
                # Their group values cannot be copied, so the field check below would not see
                # them.
                unknown_reported = True
                c.error(
                    "Some observations belong to fields that are not in the FOV table.",
                    f"observation table, {_examples(enriched, unknown, key)}.",
                    _unlisted_fix(f"{fov_col!r} is"),
                )
        reused = mapping[key].duplicated(keep=False)
        if reused.any():
            c.error(
                f"{column!r} is only in the FOV table, and the same {fov_col!r} has several "
                f"values of {column!r}, so observations cannot be matched to a {column!r}.",
                f"FOV table, {_examples(mapping, reused, [*key, column])}.",
                f"Add {column!r} to the observation table, or make {fov_col!r} unique across "
                f"{column!r} values.",
            )
            continue
        attached = [*enriched.attrs["attached"], column]
        enriched = enriched.merge(mapping, on=key, how="left").set_axis(enriched.index)
        enriched.attrs["attached"] = attached
    return enriched


def _loose(value: Any) -> str:
    """A value compared loosely: no outer spaces, case or zero padding (B02 is b2); a number
    by its value."""
    text = str(value).strip().casefold()
    try:
        # Exact: through a binary float, distinct IDs past 2**53 (or 1e999 and 2e999) would match.
        return str(Decimal(text).normalize())
    # fallback: not a number: compared as text without zero padding
    except (ArithmeticError, ValueError):
        return re.sub(r"^([a-z]+)0+(?=\d)", r"\1", text)


def _near_values(objects: pd.DataFrame, fovs: pd.DataFrame, key: Sequence[str]) -> str:
    """Why observation keys miss the FOV table, when it is spaces, case or number against text."""
    hints = []
    for column in key:
        seen = pd.Series(objects[column].dropna().unique())
        listed = pd.Series(fovs[column].dropna().unique())
        absent = seen[~seen.isin(listed)]
        if absent.empty:
            continue
        by_text = {_loose(v): v for v in listed}
        pairs = [(v, by_text[_loose(v)]) for v in absent if _loose(v) in by_text][:EXAMPLES]
        if pairs:
            shown = "; ".join(f"{_value(a)} against {_value(b)}" for a, b in pairs)
            why = " or ".join(dict.fromkeys(_why_different(a, b) for a, b in pairs))
            hints.append(f"'{column}' {why} ({shown})")
    return (" In these rows " + "; ".join(hints) + ".") if hints else ""


def _why_different(seen: Any, listed: Any) -> str:
    """Why two values that ``_loose`` finds equal are not the same value."""
    if isinstance(seen, str) != isinstance(listed, str):
        return "is text in one table and a number in the other"
    if str(seen).strip().casefold() == str(listed).strip().casefold():
        return "differs only in spaces or case"
    if not re.fullmatch(r"[-+.\deE]+", str(seen).strip()):
        return "writes the same label with and without zero padding"  # 'B2' against 'B02'
    return "writes the same number differently"  # '1' against '1.0'


def _check_copies(
    c: Collector, objects: pd.DataFrame, key: Sequence[str], feature_cols: Sequence[str] = ()
) -> None:
    """Exact copies, observations repeated in every feature of a field, labels twice in one.

    The rule lives in ``_copy_rules.check_copies``; the field is the one the
    validator uses (``key``), so labels that restart in each field, file or
    plane are fine.
    """
    check_copies(c, objects, key, feature_cols)


def _check_label_variants(
    c: Collector, objects: pd.DataFrame, fovs: pd.DataFrame | None, columns: Sequence[str]
) -> None:
    """Group labels of one table that differ only in spaces, case, padding, or number vs text.

    ``1`` and ``'1'`` (two files read differently), ``'drug'``, ``'drug '`` and
    ``'Drug'`` (a hand-typed table) are separate groups to the analysis, and
    print alike in its summaries. They may be real, so this is a warning,
    given once per column: from the FOV table, which lists every field, else
    from the observation table.
    """
    reported: set[str] = set()
    for name, table in reversed(_tables(objects, fovs)):
        for column in dict.fromkeys(columns):
            if column not in table.columns or column in reported:
                continue
            values = table[column].dropna()
            if unhashable_values(values).any():
                continue
            by_loose: dict[str, list] = {}
            for value in values.drop_duplicates().tolist():
                by_loose.setdefault(_loose(value), []).append(value)
            variants = [labels for labels in by_loose.values() if len(labels) > 1]
            if not variants:
                continue
            shown = "; ".join(
                " against ".join(_value(label) for label in labels)
                for labels in variants[:EXAMPLES]
            )
            more = f" and {len(variants) - EXAMPLES} more" if len(variants) > EXAMPLES else ""
            reported.add(column)
            c.warning(
                f"{column!r} holds labels that differ only in spaces, case, zero padding or number "
                "against text, so each is analysed as a group of its own.",
                f"{name}, column {column!r}: {shown}{more}.",
                "If they name one group, write them the same way in every row (strip the spaces, "
                "use one case, read the column as text in every file); if they are different "
                "groups, give them names that differ clearly.",
            )


def _check_key_values(
    c: Collector, objects: pd.DataFrame, fovs: pd.DataFrame | None, key: Sequence[str]
) -> None:
    """Every key column is complete in both tables; a copied column is checked at its source."""
    attached = set(objects.attrs.get("attached", []))
    for name, table in _tables(objects, fovs):
        for column in key:
            if column not in table.columns or (table is objects and column in attached):
                continue
            empty = empty_values(table[column])
            if not empty.any():
                continue
            role = "field identifier" if column == key[-1] else "group column"
            fix = f"Fill {column!r} in every row of the {name}."
            if column in EMPTY_MEANS_ABSENT:
                fix += " If it does not apply to this dataset, leave it empty in every row instead."
            c.error(
                f"The {role} {column!r} is empty in some rows, so their field or group is unknown.",
                f"{name}, {_examples(table, empty, [column])}.",
                fix,
            )


def _check_fov_table(
    c: Collector, objects: pd.DataFrame, fovs: pd.DataFrame, key: Sequence[str]
) -> None:
    """One row per field, and every observation's field listed (rows with a complete key).

    Skipped when a key column is missing from the FOV table (already reported):
    over the remaining columns, distinct fields would look like one listed twice.
    """
    if any(k not in fovs.columns for k in key):
        return
    key = [k for k in key if k in objects.columns]
    if not key:
        return
    objects = objects[objects[key].notna().all(axis=1)]
    fovs = fovs[fovs[key].notna().all(axis=1)]
    repeated = fovs.duplicated(key, keep=False)
    if repeated.any():
        c.error(
            "The FOV table lists a field more than once.",
            f"FOV table, {_examples(fovs, repeated, key)}.",
            "Keep exactly one row per acquired field (identified by " + ", ".join(key) + ").",
        )
    listed = set(zip(*(fovs[k].tolist() for k in key)))
    observed = pd.Series(
        [row not in listed for row in zip(*(objects[k].tolist() for k in key))],
        index=objects.index,
    )
    if observed.any():
        c.error(
            "Some observations belong to fields that are not in the FOV table.",
            f"observation table, {_examples(objects, observed, key)}."
            + _near_values(objects[observed], fovs, key),
            _unlisted_fix("condition, repeat and the field identifier are"),
        )
    seen = set(zip(*(objects[k].tolist() for k in key)))
    empty = pd.Series(
        [row not in seen for row in zip(*(fovs[k].tolist() for k in key))], index=fovs.index
    )
    if empty.any():
        c.warning(
            f"{count(int(empty.sum()), 'field')} of the FOV table "
            f"{'holds' if int(empty.sum()) == 1 else 'hold'} no observation.",
            f"FOV table, {_examples(fovs, empty, key)}.",
            "An empty field is a real result and counts as effort; if an image failed "
            "(unreadable, failed segmentation), mark it instead of listing it as empty.",
        )


def _check_control(
    c: Collector, fovs: pd.DataFrame, control: Any, from_observations: bool = False
) -> None:
    """The declared control is a non-empty mapping and exists (in every repeat:
    ``_check_control_repeats``, on the paired tables).

    ``fovs`` is the FOV table, or the observation table when there is none
    (``from_observations``): the fields seen there are then all that is known.
    """
    table = "observation table" if from_observations else "FOV table"
    if not isinstance(control, Mapping) or not control:
        c.error(
            "The control does not name a column and its value.",
            f"control={control!r}.",
            "Name the control by a column and its value, e.g. control={'condition': 'MOCK'}.",
        )
        return
    missing = [k for k in control if k not in fovs.columns]
    if missing:
        c.error(
            f"The control names a column that is not in the {table}.",
            f"control={dict(control)}, missing: {_names(missing)}.",
            f"Name the control by {table} columns, e.g. control={{'condition': 'MOCK'}}.",
        )
        return
    # A tuple of labels is several controls pooled (a Setup's reference population).
    listed = [
        k
        for k, value in control.items()
        if not pd.api.types.is_scalar(value)
        and not (isinstance(value, tuple) and all(pd.api.types.is_scalar(v) for v in value))
    ]
    if listed:
        c.error(
            "The control gives a column several values, or a value that is not one label.",
            f"control={dict(control)}, column {_names(listed)}.",
            "Name one value per column, e.g. control={'condition': 'MOCK'}.",
        )
        return
    read = [*control, *([REPEAT_COLUMN] if REPEAT_COLUMN in fovs.columns else [])]
    if any(unhashable_values(fovs[column]).any() for column in read):
        return  # lists in an identity column: reported with the field identity
    is_control = control_mask(fovs, control)
    if not is_control.any():
        values = fovs[next(iter(control))].drop_duplicates().tolist()
        c.error(
            f"No field matches the control {control_text(control)}.",
            f"values present: {_names(values)}.",
            "Check the spelling of the control condition.",
        )
        return


def check_unpaired_design(
    c: Collector, fovs: pd.DataFrame, control: Mapping[str, Any], refused: PairingRefused | None
) -> None:
    """The check of the repeats under a declared unpaired design (Spec ADR 0017, UD6 and
    UD9), in place of the pairing's: the design understood, with the biological repeats that
    hold both a condition and a control named, and those whose names are nearly identical; or
    why the repeats cannot be counted (``refused``, why they could not be paired), so that the
    test is not run."""
    if refused is not None:
        why = uncounted(refused)
        c.understood.append(understood_design(False, refused=why.code))
        c.warning(
            f"The biological repeats cannot be counted ({why.code}): Welch's t-test is not run, "
            "only the exploratory screen can run.",
            f"the '{REPEAT_GROUP_COLUMN}' column of the FOV table.",
            f"{str(why)[0].upper()}{str(why)[1:]}.",
        )
        return
    is_control = control_mask(fovs, control)
    both = set(fovs.loc[is_control, REPEAT_COLUMN]) & set(fovs.loc[~is_control, REPEAT_COLUMN])
    c.understood.append(understood_design(not both))
    if both:
        several = isinstance(control.get(CONDITION_COLUMN), (list, tuple, set))
        issue, fix = shared_repeats(sorted(map(str, both)), several)
        c.warning(issue, f"biological repeats: {_names(sorted(map(str, both)))}.", fix)
    spelled: dict[str, list[Any]] = {}
    for repeat in fovs[REPEAT_COLUMN].drop_duplicates():
        whole = isinstance(repeat, float) and repeat.is_integer()
        text = "".join(str(int(repeat) if whole else repeat).split()).casefold()
        spelled.setdefault(text, []).append(repeat)
    if alike := [names for names in spelled.values() if len(names) > 1]:
        issue, fix = near_identical([" and ".join(map(repr, names)) for names in alike])
        c.warning(issue, f"the '{REPEAT_GROUP_COLUMN}' column of the FOV table.", fix)


def _check_control_repeats(
    c: Collector,
    fovs: pd.DataFrame,
    control: Mapping[str, Any],
    pairing: Any,
    own: Mapping[Any, Any] | None = None,
) -> None:
    """Warn of the biological repeats without a control field. ``fovs`` is the paired working
    table (``_repeat_groups.paired_tables``): its conditions named by their IDs and its
    repeats by their confirmed repeat groups, so ``CTRL/rep1`` and ``DrugA/experiment_23`` of
    one repeat group are one repeat with its control, and two ``rep1`` folders of two repeat
    groups are two (ChatGPT review bx, B3). The control is the declaration as given (one
    label, or several controls pooled); never read from a folder label. With several controls,
    ``own`` names each condition's own, the one it is compared with
    (``_check_own_controls``, #732)."""
    if REPEAT_COLUMN not in fovs.columns or any(k not in fovs.columns for k in control):
        return
    if own is not None:
        _check_own_controls(c, fovs, own)
        return
    is_control = control_mask(fovs, control)
    with_control = set(fovs.loc[is_control, REPEAT_COLUMN])
    lacking = [r for r in fovs[REPEAT_COLUMN].drop_duplicates() if r not in with_control]
    if not lacking:
        return
    folders = [
        f"{group}: {'/'.join(str(part) for part in folder)}"
        for (_, group), folder in pairing.folders.items()
        if group in lacking and folder[1] is not None
    ]
    detail = f"repeats without {control_name(control)}: {_names(lacking)}" + (
        f" (folders, by repeat group: {'; '.join(folders)})." if folders else "."
    )
    if not set(fovs.loc[~is_control, REPEAT_COLUMN]) & with_control:
        # No repeat holds both a condition and its control: the design pairs nothing, and
        # leaving the repeats out would leave nothing (W_REFERENCE_UNPAIRED).
        issue, fix = unpaired_check(len(lacking))
        c.warning(issue, detail, f"{fix} {DECLARE_UNPAIRED}")
        return
    c.warning(
        f"{count(len(lacking), 'repeat')} {'has' if len(lacking) == 1 else 'have'} no "
        f"control field.",
        detail,
        "Normalising to the control and comparing conditions work within a repeat; add "
        "the control to those repeats or leave them out.",
    )


def _check_own_controls(c: Collector, fovs: pd.DataFrame, own: Mapping[Any, Any]) -> None:
    """With several controls, warn of the repeats that hold a condition without its own
    control (``own``), as the report compares them, whatever other control is there (#732)."""
    repeats = fovs.groupby(CONDITION_COLUMN, sort=False)[REPEAT_COLUMN].agg(
        lambda held: list(dict.fromkeys(held))
    )
    lacking = {
        condition: [r for r in held if r not in repeats.get(own[condition], [])]
        for condition, held in repeats.items()
        if own.get(condition, condition) != condition
    }
    lacking = {condition: missing for condition, missing in lacking.items() if missing}
    if not lacking:
        return
    detail = "; ".join(
        f"{condition} without {own[condition]}: {_names(missing)}"
        for condition, missing in lacking.items()
    )
    if pairs_nothing_declared(fovs, None, dict(own)):
        without = {r for missing in lacking.values() for r in missing}
        issue, fix = unpaired_check(len(without), several=True)
        c.warning(issue, f"{detail}.", f"{fix} {DECLARE_UNPAIRED}")
        return
    c.warning(
        f"{count(len(lacking), 'condition')} {'has' if len(lacking) == 1 else 'have'} repeats "
        "without the control declared for it.",
        f"{detail}.",
        "Each condition is compared with its own control within a repeat; add that control to "
        "those repeats, or leave them out.",
    )
