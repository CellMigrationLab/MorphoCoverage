"""A feature table from any brick or software, checked and loaded (MorphoBricks-Spec ADR 0007,
amendment of 5 December 2026, T2-T8).

``check_table(path, settings)`` and ``load_table(path, settings)`` read one file of observations
(and, with ``entry.fovs`` or ``fovs=``, its FOV table) by the rules MorphoCoverage's data format
already sets (``docs/common/data_format.md``); neither adds a rule of its own. Both:

1. read the settings' ``[entry]`` values (``ENTRY_SETTING_INVALID`` for a value of the wrong
   type or a key in its place before Spec ADR 0013, ``entry.object_set`` included: a table is
   one object set, T3);
2. read the file(s) (T2): CSV (``.csv``), TSV (``.tsv``, ``.tab``) or Parquet (``.parquet``), by
   the extension or ``entry.format`` (then the format of both files), the delimiter never
   sniffed; the identity columns of a CSV or TSV as text (#659), only an empty cell missing
   there (``IDENTITY_MISSING``: a label ``NA`` is kept), the other columns with pandas'
   default missing tokens (``NUMERIC_MISSING``). Each file's bytes are read once, hashed and
   parsed from that one snapshot (T9). Parquet is read with ``pyarrow``, a dependency (through
   preprocessing); a ``pyarrow`` that cannot be imported, an unknown extension (``.xlsx``
   included), a file that cannot be read or parsed, one that changed while it was read, a
   column name given twice in a file or a FOV table that is not there,
   ``coverage_table_unreadable``;
3. rename the columns ``[entry.columns]`` maps (T4), ``{data-format name = "column"}``, in both
   tables (``repeat_group`` mapped to the biological repeat's own column declares that the
   folder labels are the repeat groups, and writes the column from it: owner decision 68); a
   mapped column in neither is ``coverage_table_unreadable``, and a name a table then
   holds twice (mapped onto a column it has) ``ENTRY_SETTING_INVALID``, before any column is
   read by its name (review bn B2). A column that looks like
   a key and is not mapped stays the validator's near miss, whose fix offers the mapping line;
4. keep the rows ``entry.select`` names (T6), ``{column = value}``, the values compared as text;
   the selected column, now of one value, is then removed unless it is a data-format column
   (an identity column or ``z``/``c``/``t``). No row with the value is ``ENTRY_SETTING_INVALID``
   with the values found. ``entry.group_cols`` are analysed apart beside the condition and
   repeat columns (the library's ``group_cols``);
5. drop each named feature column (``entry.features`` and ``entry.readout``) that holds no
   value in any row, and list it (T7); a column with some values keeps every value, missing
   ones included (no imputation).

Then ``check_table`` runs ``check_tables`` and returns its ``DataCheck``: every problem with its
fix, never raising for bad data. ``load_table`` raises ``coverage_tables_refused`` with every
problem ``check_table`` finds, else returns the ``LoadedTable``: without a FOV table, the one
``fov_table_from_observations`` rebuilds (with its warning; ``fovs_from_observations``), in
which fields without observations cannot be counted (T5).
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any

import pandas as pd
from morphobricks_preprocessing import InvalidSetting, entry_setting_invalid

from .._copy_rules import LABEL_COLUMNS
from .._described_shape import TABLE_UNREADABLE, TABLES_REFUSED, DescriptionRefused
from .._single_values import (
    ADDED_FOV_COLUMN,
    GEL_COLUMN,
    READINGS_COLUMN,
    SATURATED_COLUMN,
    averaged_readings,
    readings_said,
    reads_gels,
    saturated,
    single_values,
)
from .._wording import listing
from ..data_check import DataCheck, check_tables, validate_input_tables
from ..metadata import (
    REPEAT_COLUMN,
    REPEAT_GROUP_COLUMN,
    TARGET_COLUMN,
    WITHIN_FOV_METADATA_COLUMNS,
    column_has_values,
)
from ..schema import MissingFovTableWarning, fov_table_from_observations
from ._entry_settings import given_checked
from ._guided_tables import TEXT_IDENTITY, text_identity
from ._sampling_unit import each_row
from ._scan_fields import check_lines, fov_column
from ._scan_parts import groups_with_values
from ._snapshot import ChangedWhileRead, snapshot
from ._table_read import MalformedTable, read_delimited, unique_header

FORMATS = {".csv": "csv", ".tsv": "tsv", ".tab": "tsv", ".parquet": "parquet"}
# The cells read as missing in a CSV or TSV are those of the one reader every entry route uses
# (``_table_read``; #659, review bn B2, decision 33): only an empty cell in an identity column.
SEPARATORS = {"csv": ",", "tsv": "\t"}
SPREADSHEETS = (".xlsx", ".xlsm", ".xls", ".ods")
PYARROW_INSTALL = "pip install pyarrow"
# A table is one object set (T3): the setting that chooses one is refused with a table.
TABLE_ABSENT = {
    "entry.object_set": "a feature table is one object set; it chooses none",
    "entry.images": "a feature table names no images",
}
OBSERVATIONS, FOVS = "observations", "fovs"
# The columns read by their name, without a setting; any other that no setting names is not used,
# and the first of them are named.
_READ_BY_NAME = (
    *TEXT_IDENTITY,
    *WITHIN_FOV_METADATA_COLUMNS,
    *LABEL_COLUMNS,
    *("patch_id", "mask_file", "patch_file", TARGET_COLUMN),
    *("acquisition_order", "stage_x_um", "stage_y_um"),
    *(ADDED_FOV_COLUMN, READINGS_COLUMN),
)
SHOWN_COLUMNS = 8


@dataclass(frozen=True)
class LoadedTable:
    """A feature table as ``load_table`` returns it: the observation and FOV tables (columns
    mapped, rows selected, empty feature columns dropped), the ``feature_columns`` kept, the
    SHA-256 of each file read and its path (``digests`` and ``files``, by role: ``observations``
    and, when a FOV table was read, ``fovs``), what was ``mapped`` (data-format name -> column),
    ``selected`` (column -> value) and ``dropped`` (the empty feature columns), the
    ``group_cols`` analysed apart beside the condition and repeat columns, whether the FOV table
    was rebuilt from the observations (``fovs_from_observations``), the data ``check`` and the
    columns that nothing reads (``unused``)."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    feature_columns: tuple[str, ...]
    digests: Mapping[str, str]
    files: Mapping[str, str]
    mapped: Mapping[str, str]
    selected: Mapping[str, Any]
    dropped: tuple[str, ...]
    group_cols: tuple[str, ...]
    fovs_from_observations: bool
    check: DataCheck
    unused: tuple[str, ...]


@dataclass(frozen=True)
class _Read:
    """The tables read, mapped, selected and dropped, and the settings that did it."""

    objects: pd.DataFrame
    fovs: pd.DataFrame | None
    features: tuple[str, ...]
    given: Mapping[str, object]
    digests: dict[str, str]
    files: dict[str, str]
    dropped: tuple[str, ...]


# The data check's fixes in the words of a settings file, by problem code.
_FIXES = {
    "no_feature": "Write in the settings file, under [entry], with your names: "
    'aim = "population", features = ["area"], control = {condition = "control"}.',
    "observation_unit_undeclared": "Say in the settings file, under [entry], what one row is, "
    'e.g. observation_unit = "cell", "blot" or "mouse"; the report otherwise says \'object\'.',
}


def unreadable(message: str) -> DescriptionRefused:
    """``coverage_table_unreadable`` with ``message``."""
    return DescriptionRefused(TABLE_UNREADABLE, message)


def _invalid(key: str, reason: str, fix: str) -> Exception:
    return entry_setting_invalid([InvalidSetting(key, reason, fix)])


def table_format(path: Path, given: object) -> str:
    """The format of ``path``: ``entry.format`` when given, else its extension (T2)."""
    if isinstance(given, str):
        return given
    suffix = path.suffix.lower()
    if suffix in FORMATS:
        return FORMATS[suffix]
    advice = " Save the sheet as CSV: MorphoCoverage reads no spreadsheet." * (
        suffix in SPREADSHEETS
    )
    raise unreadable(
        f"{path}: {suffix or 'no extension'} is not a feature table's format; MorphoCoverage "
        f"reads {', '.join(FORMATS)} (or the format named with entry.format: csv, tsv or "
        f"parquet), never another by guess.{advice}"
    )


def _read_file(path: Path, fmt: str, text: Sequence[str], what: str) -> tuple[pd.DataFrame, str]:
    """One file in its format and the SHA-256 of the very bytes parsed (T9: read once,
    ``snapshot``); the identity ``text`` columns of a CSV or TSV as text (#659), only an empty
    cell missing there (``IDENTITY_MISSING``). A file not there, that cannot be read, changed
    while read, or with a column name twice is ``coverage_table_unreadable``."""
    if not path.is_file():
        raise unreadable(f"{path}: the {what} is not there")
    try:
        with snapshot(path) as (digest, handle):
            return _parsed(handle, fmt, text, f"{path}: the {what}"), digest
    except ChangedWhileRead as error:
        raise unreadable(f"{error}; read it again once it is complete") from error
    except MalformedTable as error:  # the one reader's refusal names the table
        raise unreadable(str(error)) from error
    except ImportError as error:  # pyarrow installed but broken (it is a dependency)
        raise unreadable(
            f"{path}: the {what} is Parquet, and pyarrow cannot be imported ({error}): "
            f"{PYARROW_INSTALL} (or save the table as CSV)"
        ) from error
    except (OSError, ValueError) as error:  # ParserError, UnicodeDecodeError, ArrowInvalid
        raise unreadable(f"{path}: the {what} cannot be read as {fmt} ({error})") from error


def _parsed(handle: IO[bytes], fmt: str, text: Sequence[str], where: str) -> pd.DataFrame:
    """The table of ``handle``'s bytes; its header checked before pandas reads it (pandas
    would rename a name given twice), a CSV or TSV by the one reader of every route
    (``read_delimited``: its rows' widths checked too)."""
    if fmt == "parquet":
        import pyarrow.parquet as pq

        unique_header(pq.read_schema(handle).names, where)
        handle.seek(0)
        return pd.read_parquet(handle, engine="pyarrow")
    return read_delimited(handle, sep=SEPARATORS[fmt], text=text, where=where)


def _mapping(given: Mapping[str, object]) -> dict[str, str]:
    """``[entry.columns]`` as data-format name -> column; each value one column, mapped once."""
    columns = dict(given.get("entry.columns") or {})
    wrong = sorted(k for k, v in columns.items() if not isinstance(v, str) or not v)
    if wrong:
        reason = f"{wrong[0]!r} is not mapped to a column name"
        raise _invalid("entry.columns", reason, 'Write each line as name = "column".')
    sources = [s for name, s in columns.items() if (name, s) != _declared_groups(columns)]
    twice = sorted({s for s in sources if sources.count(s) > 1})
    if twice:
        reason = f"the column {twice[0]!r} is mapped to more than one name"
        fix = (
            "Map each column to one name (only the biological repeat's column may also be "
            f"declared as {REPEAT_GROUP_COLUMN})."
        )
        raise _invalid("entry.columns", reason, fix)
    return columns


def _declared_groups(columns: Mapping[str, object]) -> tuple[str, object] | None:
    """``("repeat_group", column)`` when ``[entry.columns]`` maps ``repeat_group`` to the very
    column that is ``biological_repeat`` (mapped to it too, or under that name in the file):
    the user's explicit declaration that the folder labels are the repeat groups (owner
    decision 68 of 8 December 2026). Never inferred: without that line the repeat groups stay
    unknown."""
    source = columns.get(REPEAT_GROUP_COLUMN)
    if source is not None and source == columns.get(REPEAT_COLUMN, REPEAT_COLUMN):
        return REPEAT_GROUP_COLUMN, source
    return None


def _selection(given: Mapping[str, object]) -> dict[str, str]:
    """``entry.select`` as column -> value, each value text or a whole number."""
    selected = dict(given.get("entry.select") or {})
    for column, value in selected.items():
        if isinstance(value, bool) or not isinstance(value, str | int):
            reason = f"{column} = {value!r} is not one value (text or a whole number)"
            raise _invalid("entry.select", reason, 'Write {column = "value"}.')
    return selected


def _text_columns(
    columns: Mapping[str, str], selected: Mapping[str, Any], group_cols: Sequence[str]
) -> list[str]:
    """The columns read as text: the identity columns (#659), the group and selected columns,
    each under its own name and, when mapped, under the name in the file."""
    names = [*text_identity({"group_cols": group_cols}), *selected]
    return list(dict.fromkeys([*names, *(columns[n] for n in names if n in columns)]))


def _renamed(
    tables: dict[str, pd.DataFrame | None], columns: Mapping[str, str], path: Path
) -> dict[str, pd.DataFrame | None]:
    """Each table with the mapped columns renamed (T4); a mapped column in neither table is
    ``coverage_table_unreadable``."""
    present = {c for t in tables.values() if t is not None for c in t.columns}
    missing = [f"{name} = {source!r}" for name, source in columns.items() if source not in present]
    if missing:
        raise unreadable(
            f"{path}: [entry.columns] maps a column that is not there: {', '.join(missing)}. "
            f"Its columns are {sorted(map(str, present))}"
        )
    declared = _declared_groups(columns)  # the folder labels declared as the repeat groups
    inverse = {source: name for name, source in columns.items() if (name, source) != declared}
    renamed = {k: None if t is None else t.rename(columns=inverse) for k, t in tables.items()}
    if declared is not None:
        renamed = {k: _with_declared_groups(t, k, declared[1]) for k, t in renamed.items()}
    for role, table in renamed.items():  # before any column is read by its name
        names = [] if table is None else list(map(str, table.columns))
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            what = "FOV table" if role == FOVS else "observation table"
            mapped = [f"{n} = {columns[n]!r}" for n in twice if n in columns]
            reason = (
                f"{', '.join(mapped)} gives the {what} a column {twice[0]!r} it already has; "
                "two columns of one name are never chosen between"
            )
            fix = f"Map another name, or remove or rename the {what}'s own {twice[0]!r} column."
            raise _invalid("entry.columns", reason, fix)
    return renamed


def _with_declared_groups(
    table: pd.DataFrame | None, role: str, source: object
) -> pd.DataFrame | None:
    """``table`` with ``repeat_group`` written from its ``biological_repeat`` column, as
    ``[entry.columns]`` declares (``_declared_groups``); a table that has a ``repeat_group``
    column of its own is refused, never written over."""
    if table is None or REPEAT_COLUMN not in table.columns:
        return table
    if REPEAT_GROUP_COLUMN in table.columns:
        what = "FOV table" if role == FOVS else "observation table"
        reason = (
            f"{REPEAT_GROUP_COLUMN} = {source!r} declares the folder labels as the repeat "
            f"groups, and the {what} has a {REPEAT_GROUP_COLUMN!r} column of its own; two "
            "columns of one name are never chosen between"
        )
        fix = f"Remove the line, or remove the {what}'s own {REPEAT_GROUP_COLUMN!r} column."
        raise _invalid("entry.columns", reason, fix)
    return table.assign(**{REPEAT_GROUP_COLUMN: table[REPEAT_COLUMN]})


def _rows_of(table: pd.DataFrame, column: str, value: object) -> pd.Series:
    """The rows whose ``column`` holds ``value``, compared as text."""
    return table[column].notna() & (table[column].astype(str) == str(value))


def _selected(
    tables: dict[str, pd.DataFrame | None], selected: Mapping[str, Any], path: Path
) -> dict[str, pd.DataFrame | None]:
    """The rows of each selected value (T6), in each table that has the column; the selected
    column removed unless it is a data-format column."""
    kept = {*TEXT_IDENTITY, *WITHIN_FOV_METADATA_COLUMNS}
    for column, value in selected.items():
        objects = tables[OBSERVATIONS]
        if column not in objects.columns:
            raise unreadable(f"{path}: entry.select names {column!r}, not a column of the table")
        if not _rows_of(objects, column, value).any():
            found = sorted({str(v) for v in objects[column].dropna()})[:10]
            reason = f"no row has {column} = {value!r}; its values are {found}"
            raise _invalid("entry.select", reason, "Give one of the values found.")
        for role, table in tables.items():
            if table is not None and column in table.columns:
                table = table.loc[_rows_of(table, column, value)]
                tables[role] = table if column in kept else table.drop(columns=column)
    return tables


def _fovs_path(path: Path, given: object, fovs: str | os.PathLike | None) -> Path | None:
    """The FOV table's path: ``fovs=`` or ``entry.fovs`` (from the table's folder), not both."""
    named = None if given is None else path.parent / str(given)
    if fovs is not None and named is not None and Path(fovs).resolve() != named.resolve():
        reason = f"fovs={str(fovs)!r} and entry.fovs = {given!r} name two FOV tables"
        raise _invalid("entry.fovs", reason, "Name the FOV table once.")
    return Path(fovs) if fovs is not None else named


def _features(given: Mapping[str, object]) -> tuple[str, ...]:
    """The named feature columns: ``entry.features``, then ``entry.readout``."""
    named = [*(given.get("entry.features") or ()), given.get("entry.readout")]
    return tuple(dict.fromkeys(str(c) for c in named if c is not None))


def _read(path: str | os.PathLike, settings: Any, fovs: str | os.PathLike | None) -> _Read:
    """Steps 1-5 of the module."""
    path = Path(path)
    given = given_checked(settings, TABLE_ABSENT)
    columns, selected = _mapping(given), _selection(given)
    text = _text_columns(columns, selected, list(given.get("entry.group_cols") or ()))
    table_format(path, given.get("entry.format"))  # the table's own format first
    files = {OBSERVATIONS: path}
    fovs_path = _fovs_path(path, given.get("entry.fovs"), fovs)
    if fovs_path is not None:
        files[FOVS] = fovs_path
    tables: dict[str, pd.DataFrame | None] = {FOVS: None}
    digests: dict[str, str] = {}
    for role, file in files.items():
        what = "FOV table" if role == FOVS else "observation table"
        fmt = table_format(file, given.get("entry.format"))
        tables[role], digests[role] = _read_file(file, fmt, text, what)
    tables = _selected(_renamed(tables, columns, path), selected, path)
    objects, named = tables[OBSERVATIONS], _features(given)
    dropped = tuple(c for c in named if c in objects.columns and not column_has_values(objects, c))
    objects = objects.drop(columns=list(dropped)).reset_index(drop=True)
    if tables[FOVS] is None and fov_column(objects, None) is None:
        objects = each_row(objects)  # no field named: each row is a sampling unit
        groups = given.get("entry.group_cols")
        objects = averaged_readings(objects, given.get("entry.observation_unit"), groups)
    return _Read(
        objects,
        None if tables[FOVS] is None else tables[FOVS].reset_index(drop=True),
        tuple(c for c in named if c not in dropped),
        given,
        digests,
        {role: str(file) for role, file in files.items()},
        dropped,
    )


def _group_cols(read: _Read) -> tuple[str, ...]:
    """``entry.group_cols``: the columns analysed apart beside the condition and repeats."""
    return tuple(read.given.get("entry.group_cols") or ())


def _check(read: _Read) -> DataCheck:
    """``check_tables`` on the tables read, with the settings' features, groups, unit and
    control; the fixes name the settings (``_FIXES``)."""
    check = check_tables(
        read.objects,
        read.fovs,
        feature_cols=list(read.features),
        group_cols=_check_groups(read),
        observation_unit=read.given.get("entry.observation_unit"),
        control=read.given.get("entry.control"),
    )
    return replace(
        check, problems=tuple(replace(p, fix=_FIXES.get(p.code, p.fix)) for p in check.problems)
    )


def _checked(read: _Read) -> DataCheck:
    """``_check``, without what it says of the fields when the table holds single values."""
    check = _check(read)
    if not _single(read):
        return check
    problems = tuple(p for p in check.problems if p.code != "no_fov_table")
    understood = tuple(u for u in check.understood if not u.startswith("A field is identified"))
    readings = readings_said(read.objects, read.given.get("entry.observation_unit"))
    understood += (readings,) if readings else ()
    return replace(check, problems=problems, understood=understood)


def _unused(read: _Read) -> tuple[str, ...]:
    """The columns of the observation table that no setting names and no step looks for."""
    named = {*_READ_BY_NAME, *read.features, *map(str, _values(read.given))}
    unit = read.given.get("entry.observation_unit")
    named |= {GEL_COLUMN} if reads_gels(read.objects, unit) else set()
    named |= {SATURATED_COLUMN} if saturated(read.objects, unit) is not None else set()
    return tuple(c for c in map(str, read.objects.columns) if c not in named)


def _values(given: object) -> Iterator[object]:
    """Every key and value of the settings ``given``, one by one."""
    if isinstance(given, Mapping):
        given = [*given.keys(), *given.values()]
    if isinstance(given, list | tuple):
        for value in given:
            yield from _values(value)
    else:
        yield given


def _single(read: _Read) -> bool:
    """``single_values`` of the tables read."""
    return single_values(read.objects, read.given.get("entry.observation_unit"), read.fovs)


def check_table(
    path: str | os.PathLike,
    settings: str | os.PathLike | Mapping | None = None,
    *,
    fovs: str | os.PathLike | None = None,
) -> DataCheck:
    """Check a feature table (see the module): every problem ``check_tables`` finds, with its
    fix, never raising for bad data.

    ``settings`` is a settings file (TOML, or JSON by suffix) or an ADR 0011 mapping; its
    ``[entry]`` section says how to read the table and names the features, the observation unit
    and the control. ``fovs`` is the FOV table (as ``entry.fovs``). Raises
    ``coverage_table_unreadable`` (``DescriptionRefused``) for a file that cannot be read and
    ``ENTRY_SETTING_INVALID`` for a setting of the wrong type.
    """
    read = _read(path, settings, fovs)
    check = _checked(read)
    if unused := _unused(read):
        said = f"Columns that are not used: {listing(unused, SHOWN_COLUMNS)}."
        check = replace(check, understood=(*check.understood, said))
    if not check.ok:
        return check
    control, unit = (read.given.get(f"entry.{key}") for key in ("control", "observation_unit"))
    lines = check_lines(read.objects, None, control, read.features, unit)
    return replace(check, understood=(*check.understood, *lines))


def _rebuilt_fovs(read: _Read) -> pd.DataFrame:
    """The FOV table ``fov_table_from_observations`` rebuilds on the validator's field key
    (it warns that fields without observations are missing, but single values miss none)."""
    with warnings.catch_warnings():
        # fallback: fov_table_from_observations, next, warns the same, once
        warnings.simplefilter("ignore", MissingFovTableWarning)
        validated = validate_input_tables(
            read.objects,
            feature_cols=list(read.features),
            group_cols=_check_groups(read),
            observation_unit=read.given.get("entry.observation_unit"),
        )
    with warnings.catch_warnings():
        if _single(read):
            # fallback: no field was recorded, so none without observations is missing
            warnings.simplefilter("ignore", MissingFovTableWarning)
        return fov_table_from_observations(read.objects, validated.fov_key)


def _check_groups(read: _Read) -> list[str] | None:
    """The group columns given to the validator: the found ones and ``entry.group_cols``, or
    None (the validator's own) without them."""
    extra = _group_cols(read)
    if not extra:
        return None
    return list(dict.fromkeys([*groups_with_values(read.objects, read.fovs), *extra]))


def load_table(
    path: str | os.PathLike,
    settings: str | os.PathLike | Mapping | None = None,
    *,
    fovs: str | os.PathLike | None = None,
) -> LoadedTable:
    """Load a feature table (see the module), or refuse it with every problem ``check_table``
    finds (``coverage_tables_refused``).

    Arguments as ``check_table``. Returns the ``LoadedTable``: the tables, the feature columns,
    the SHA-256 of each file read, and what was mapped, selected and dropped. Without a FOV
    table, the one rebuilt from the observations, with its warning.
    """
    read = _read(path, settings, fovs)
    check = _checked(read)
    if not check.ok:
        raise DescriptionRefused(TABLES_REFUSED, f"{path}: {check.summary(detail='full')}")
    rebuilt = read.fovs is None
    return LoadedTable(
        objects=read.objects,
        fovs=_rebuilt_fovs(read) if rebuilt else read.fovs,
        feature_columns=read.features,
        digests=read.digests,
        files=read.files,
        mapped=_mapping(read.given),
        selected=_selection(read.given),
        dropped=read.dropped,
        group_cols=_group_cols(read),
        fovs_from_observations=rebuilt,
        check=check,
        unused=_unused(read),
    )


__all__ = ["FORMATS", "LoadedTable", "check_table", "load_table", "table_format", "unreadable"]
