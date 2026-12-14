"""A lean table's field identity, attached before the repeats are paired (private).

A lean observation table may leave the condition, the repeats and the other group columns to
the FOV table: the validator attaches them through the field identifier
(``schema._attach_fov_metadata``), refusing a join that is not unambiguous. The pairing of the
repeats (``_repeat_groups.paired_tables``) runs before the validator in every analysis and
workflow, and relabels each table by its condition and folder: ``with_field_identity`` gives it
the same columns the validator will attach, by the validator's own steps, so the data check,
the report and the page pair one representation of the tables (ChatGPT review bx, B1). Nothing
is joined by a repeat label or an object label alone.

Shared-private: used by ``_repeat_groups``.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .metadata import MORPHOBRICKS_GROUP_COLUMNS, drop_empty_optional_columns, resolve_fov_col
from .schema import _attach_fov_metadata


def with_field_identity(
    table: pd.DataFrame,
    fovs: pd.DataFrame,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """``table`` with the group columns it lacks and the FOV table holds (the MorphoBricks
    ``condition``, ``biological_repeat`` and ``technical_repeat``, then ``group_cols``),
    attached through the field identifier as the validator attaches them (``fov_col``, else the
    first of ``position_id``, ``image_file`` and ``fov_id`` both tables hold, with the shared
    group columns when a field name restarts in each repeat). ``table`` as given when it lacks
    none, or when they cannot be attached without a guess (no field identifier, a field the
    FOV table does not list, an identifier reused across groups): the validator refuses those
    tables with the reason, and the pairing reads what the table itself holds."""
    declared = () if group_cols is None else tuple(group_cols)
    wanted = [*MORPHOBRICKS_GROUP_COLUMNS, *declared]
    lacking = [c for c in dict.fromkeys(wanted) if c in fovs.columns and c not in table.columns]
    if not lacking:
        return table
    explicit = [*declared, *([fov_col] if fov_col is not None else [])]
    try:
        lean, held = drop_empty_optional_columns(table, fovs, explicit)
        resolved = resolve_fov_col(lean, held, fov_col)
        attached = _attach_fov_metadata(lean, held, resolved, list(dict.fromkeys(wanted)))
    except (ValueError, TypeError, KeyError):  # fallback: the validator refuses, with the reason
        return table
    found = {c: attached[c] for c in lacking if c in attached.columns}
    return table.assign(**found) if found else table


__all__ = ["with_field_identity"]
