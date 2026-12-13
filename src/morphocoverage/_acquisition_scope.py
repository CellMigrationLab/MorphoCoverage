"""What a FOV table's fields are, carried by every table that counts fields without observations
(Spec ADR 0007 T5; review bq B2; #688): every acquired field (a FOV table given,
``ACQUIRED_FIELDS``) or only the fields with observations (rebuilt from the observations,
``OBSERVED_FIELDS``). On the second, the fields acquired without observations are unknown:
``pd.NA``, never 0, so a CSV's blank cell is read beside its ``acquisition_scope``.
"""

from __future__ import annotations

import pandas as pd

ACQUIRED_FIELDS, OBSERVED_FIELDS = "acquired fields", "fields with observations"


def acquisition_scope(fovs_from_observations: bool) -> str:
    """What the fields of a FOV table given (``False``) or rebuilt (``True``) are."""
    return OBSERVED_FIELDS if fovs_from_observations else ACQUIRED_FIELDS


def with_scope(frame: pd.DataFrame, fovs_from_observations: bool, empty: str) -> pd.DataFrame:
    """``frame`` with its provenance, ``fovs_from_observations`` and ``acquisition_scope``
    (added after its own columns, or set where they are); rebuilt from the observations, its
    ``empty`` count column (when present) unknown, a nullable ``Int64`` of ``pd.NA``."""
    rebuilt = bool(fovs_from_observations)
    frame = frame.assign(
        fovs_from_observations=rebuilt, acquisition_scope=acquisition_scope(rebuilt)
    )
    if rebuilt and empty in frame.columns:
        frame[empty] = pd.array([pd.NA] * len(frame), dtype="Int64")
    return frame


__all__ = [
    "ACQUIRED_FIELDS",
    "OBSERVED_FIELDS",
    "acquisition_scope",
    "with_scope",
]
