"""The rows of a growing live table that were already read: refused when changed (private).

``LiveTables`` reads each row once, so an edit to a row whose field is in the session would
change nothing, silently (#465). ``ReadRows`` keeps a copy of the last rows read, at most
``CHECKED_VALUES`` values, and compares them on the next update: the cost of an update does
not grow with the length of the acquisition. An edit further back than that is not seen, and
a column the session does not read may change (a flag, values recomputed for display).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .._wording import listing
from ..metadata import MORPHOBRICKS_GROUP_COLUMNS
from ..online import OnlineSession

CHECKED_VALUES = 5_000_000  # 100,000 rows of 50 columns: about 40 MB


class ReadRows:
    """The last rows read of one growing table (``name``, as the message calls it)."""

    def __init__(self, name: str, session: OnlineSession) -> None:
        self.name = name
        self.session = session
        self._start = 0
        self._rows: pd.DataFrame | None = None

    def keep(self, table: pd.DataFrame) -> None:
        """Remember the last rows of ``table``, which was just read."""
        self._start = max(0, len(table) - CHECKED_VALUES // max(1, table.shape[1]))
        self._rows = table.iloc[self._start :].reset_index(drop=True).copy()

    def check(
        self, table: pd.DataFrame, n_read: int, key: Sequence[str] | None, waiting: Sequence[int]
    ) -> None:
        """Refuse ``table`` when one of its first ``n_read`` rows was removed, or was changed or
        lost a column read for it while its field is in the session (``waiting``: the rows whose
        field is not)."""
        if len(table) < n_read:
            raise ValueError("the tables only grow: rows already read were removed")
        if self._rows is None or n_read <= self._start:
            return
        old = self._rows.iloc[: n_read - self._start]
        new = table.iloc[self._start : n_read].reset_index(drop=True)
        judged = np.ones(len(old), dtype=bool)
        judged[[row - self._start for row in waiting if row >= self._start]] = False
        judging = {*(key or ()), *_columns_read(self.session)}
        gone = [c for c in old.columns if c in judging and c not in new.columns]
        if gone and judged.any():
            raise ValueError(
                f"the {self.name} table no longer has {listing(gone)}, read for the fields already "
                "judged. Put the column back, or start a new live_session and LiveTables"
            )
        for column in (c for c in old.columns if c in judging and c in new.columns):
            changed = np.flatnonzero(judged & _differ(old[column], new[column]))
            if len(changed):
                row = old.iloc[changed[0]]
                field = f" of field {tuple(row[c] for c in key)}" if key else ""
                raise ValueError(
                    f"{column!r} was changed in the {self.name} table, row "
                    f"{self._start + changed[0]}{field} ({row[column]!r} is now "
                    f"{new[column].iloc[changed[0]]!r}): that row was already read and its field "
                    "judged, so the change would be ignored. Put the value back, or start a new "
                    "live_session and LiveTables on the corrected tables"
                )


def _columns_read(session: OnlineSession) -> list[str]:
    """The columns a session's answers rest on: its features, groups, and the columns its rules
    (their ``..._col`` settings) and its order check name."""
    settings = [e.parameters for rule in session.strategies for e in rule.estimators]
    rules = [v for each in settings for k, v in each.items() if k.endswith("_col")]
    checked = [getattr(session, "acquisition_order_col", None)]
    checked += getattr(session, "stage_cols", None) or ()
    groups = (*MORPHOBRICKS_GROUP_COLUMNS, *(session._requested_group_cols or ()))
    return [*session.feature_cols, *groups, *rules, *checked]


def _differ(old: pd.Series, new: pd.Series) -> np.ndarray:
    """Where two columns hold different values, whatever type each is stored in (1 and 1.0 are
    equal, two missing values too)."""
    old, new = (c.astype(object) if c.dtype == "category" else c for c in (old, new))
    if old.dtype != new.dtype:  # one column may have become text, or gained missing values
        old, new = old.astype(object), new.astype(object)
    same = np.asarray((old == new).fillna(False), dtype=bool)
    return ~(same | (old.isna() & new.isna()).to_numpy(dtype=bool))
