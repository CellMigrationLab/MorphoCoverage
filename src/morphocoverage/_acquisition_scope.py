"""What a FOV table's fields are, carried by every table that counts fields without observations
(Spec ADR 0007 T5; review bq B2; #688): every acquired field (a FOV table given,
``ACQUIRED_FIELDS``) or only the fields with observations (rebuilt from the observations,
``OBSERVED_FIELDS``). On the second, the fields acquired without observations are unknown:
``pd.NA``, never 0, so a CSV's blank cell is read beside its ``acquisition_scope``.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

ACQUIRED_FIELDS, OBSERVED_FIELDS = "acquired fields", "fields with observations"
PROVENANCE_COLUMNS = ("fovs_from_observations", "acquisition_scope")

# What every answer on a FOV table rebuilt from the observations is read with (Spec ADR 0007 T5).
REBUILT_LIMIT = (
    "The FOV table was rebuilt from the observations: fields acquired without observations "
    "are unknown, so the effort is undercounted and every sampling answer here is optimistic."
)


def acquisition_scope(fovs_from_observations: bool) -> str:
    """What the fields of a FOV table given (``False``) or rebuilt (``True``) are."""
    return OBSERVED_FIELDS if fovs_from_observations else ACQUIRED_FIELDS


def with_scope(frame: pd.DataFrame, fovs_from_observations: bool, empty: str) -> pd.DataFrame:
    """``frame`` with its provenance, ``fovs_from_observations`` and ``acquisition_scope``
    (added after its own columns, or set where they are); rebuilt from the observations, its
    ``empty`` count column (when present) unknown, a nullable ``Int64`` of ``pd.NA``. A count
    above 0 there contradicts ``fovs_from_observations=True`` and is refused (``ValueError``):
    a table holding fields without observations is an acquisition record, not a rebuilt one."""
    rebuilt = bool(fovs_from_observations)
    if rebuilt and empty in frame.columns and (n := int(frame[empty].fillna(0).sum())):
        raise ValueError(
            "fovs_from_observations=True says that the FOV table was rebuilt from the "
            f"observations, but {n} of its fields hold{'s' if n == 1 else ''} no observation: "
            "it is a table of the fields acquired, so leave the argument out, or, if observations "
            "were left out after it was rebuilt, rebuild it from the observations you give"
        )
    frame = frame.assign(
        fovs_from_observations=rebuilt, acquisition_scope=acquisition_scope(rebuilt)
    )
    if rebuilt and empty in frame.columns:
        frame[empty] = pd.array([pd.NA] * len(frame), dtype="Int64")
    return frame


def refuse_result_names(
    groups: Iterable[str], written: Iterable[str], table: str, argument: str = "group_cols"
) -> None:
    """Refuse (``ValueError``) group columns (named by ``argument``) named as a column
    ``table`` writes beside them:
    ``written`` (its counts) or the provenance every table counting fields carries
    (``PROVENANCE_COLUMNS``). The result would overwrite the declared labels, so distinct
    groups would read as one. The name is said with the remedy; no metadata name is reserved
    anywhere else."""
    names = {*written, *PROVENANCE_COLUMNS}
    clash = [str(c) for c in dict.fromkeys(groups) if c in names]
    if clash:
        raise ValueError(
            f"the group column{'s' if len(clash) > 1 else ''} {clash} "
            f"{'have' if len(clash) > 1 else 'has'} the name of a column the {table} writes "
            "beside its groups, which would overwrite their labels; rename "
            f"{'them' if len(clash) > 1 else 'it'} in the tables and in {argument}"
        )


__all__ = [
    "ACQUIRED_FIELDS",
    "OBSERVED_FIELDS",
    "PROVENANCE_COLUMNS",
    "REBUILT_LIMIT",
    "acquisition_scope",
    "refuse_result_names",
    "with_scope",
]
