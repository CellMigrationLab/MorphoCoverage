"""A live session fed from tables held in memory (private, split out of ``workflows.live``,
which describes both sources of fields).

Shared-private: re-exported by ``workflows.live``, where it is imported from.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import pandas as pd

from .._repeat_alias import refuse_repeat_alias
from ..metadata import (
    MORPHOBRICKS_GROUP_COLUMNS,
    drop_empty_optional_columns,
    resolve_fov_col,
    resolve_group_cols,
    resolve_identity_cols,
)
from ..online import OnlineSession
from ._live_order import _order_check
from ._live_update import LiveUpdate
from ._manifest import value_kind
from ._read_rows import ReadRows


class LiveTables:
    """Feed a session from an object table and a FOV table held in memory (see the module).

    Call ``update(objects, fovs)`` with the current tables whenever rows were
    appended; rows already read stay in place, and as they were once their field is added.
    ``key`` names the columns that tie an object row to its FOV row (default:
    the FOV identity, resolved with the validator's own resolvers
    (``metadata.resolve_fov_col``, ``resolve_group_cols``,
    ``resolve_identity_cols``, after ``drop_empty_optional_columns``): the
    session's analysis-group columns, then every MorphoBricks group column
    (condition, repeat and, when it holds values, technical_repeat), each when
    the object table has it too, then the FOV column; so a well ``B02`` of two
    repeats is two fields even when ``group_cols`` pool the repeats). The
    default key is resolved once the FOV table has a row, so objects appended
    before the first FOV row wait without fixing it. Objects of a field must
    be appended no later than its FOV row; an object row for a field already
    added raises, since it would change a field the rules have already judged.
    """

    def __init__(self, session: OnlineSession, *, key: Sequence[str] | None = None) -> None:
        if not isinstance(session, OnlineSession):
            raise TypeError("session must be an OnlineSession (see live_session)")
        if isinstance(key, str):
            raise TypeError("key must be a sequence of column names")
        refuse_repeat_alias(key=key)
        self.session = session
        self.key: tuple[str, ...] | None = None if key is None else tuple(key)
        self._n_objects = 0
        self._n_fovs = 0
        self._read = ReadRows("object", session), ReadRows("FOV", session)
        self._waiting: list[int] = []  # the object rows read whose field is not added yet
        self._added: set[tuple] = set()
        self.updates: list[LiveUpdate] = []

    def _resolve_key(self, objects: pd.DataFrame, fovs: pd.DataFrame) -> tuple[str, ...]:
        if self.key is None:
            self.key = self._default_key(objects, fovs)
        missing = [c for c in self.key if c not in objects.columns or c not in fovs.columns]
        if missing:
            raise ValueError(f"key columns {missing} must be in both the object and FOV tables")
        return self.key

    def _default_key(self, objects: pd.DataFrame, fovs: pd.DataFrame) -> tuple[str, ...]:
        """The FOV identity the validator resolves for these tables, as the key.

        Resolved on the FOV table's columns, where every field's metadata is:
        a group column only the FOV table holds is attached to the objects by
        the validator when the FOV identifier maps to one value, so it is left
        out of the key (a reused identifier then reads as a field appearing
        twice, which raises). An optional column empty in both tables is
        absent, as for the validator.
        """
        requested_fov = self.session.fov_col or self.session._requested_fov_col
        groups = self.session.group_cols
        if groups is None:
            groups = self.session._requested_group_cols
        explicit = [*(groups or ()), *([requested_fov] if requested_fov else [])]
        observed, table = drop_empty_optional_columns(objects, fovs, explicit)
        assert table is not None
        try:
            fov_col = resolve_fov_col(table, None, requested_fov)
        except ValueError as error:
            raise ValueError(
                f"could not find the FOV column; pass fov_col to the session ({error})"
            ) from None
        resolved = resolve_group_cols(table, None, groups)
        identity = resolve_identity_cols(table, None, resolved, fov_col)
        return (*(c for c in identity if c in observed.columns), fov_col)

    @staticmethod
    def _check_key_types(objects: pd.DataFrame, fovs: pd.DataFrame, key: tuple[str, ...]) -> None:
        # 1 and "1" never compare equal: the field would be counted as empty and its
        # objects would wait forever. Refuse numbers against text instead.
        for column in key:
            kinds = {value_kind(objects[column]), value_kind(fovs[column])}
            if kinds == {"number", "text"}:
                raise TypeError(
                    f"key column {column!r} holds numbers in one table and text in the other; "
                    "give it the same type in both (for example .astype(str))"
                )

    def _check_fov_keys(
        self, fovs: pd.DataFrame, new_fovs: pd.DataFrame, key: tuple[str, ...]
    ) -> None:
        """Refuse, before adding any field, a key that does not name one field.

        A group column of the FOV table that the key leaves out (the objects
        do not carry it) must hold one value per key, as the validator requires
        to attach it; and no key may appear twice in the FOV table.
        """
        requested = self.session.group_cols or self.session._requested_group_cols or ()
        groups = [
            c
            for c in dict.fromkeys((*requested, *MORPHOBRICKS_GROUP_COLUMNS))
            if c in fovs.columns and c not in key
        ]
        for column in groups:
            pairs = fovs.loc[:, [*key, column]].drop_duplicates()
            if pairs.duplicated(subset=list(key)).any():
                raise ValueError(
                    f"cannot attach {column!r} from the FOV table because the key {list(key)} "
                    "is reused across different metadata values; include the grouping column "
                    "in the object table (or pass it in key) or use a globally unique FOV "
                    "identifier. No field of this update was added."
                )
        seen = set(self._added)
        for fov_key in self._keys(new_fovs, key):
            if fov_key in seen:
                raise ValueError(
                    f"field {fov_key} appears twice in the FOV table; no field of this update "
                    "was added"
                )
            seen.add(fov_key)

    @staticmethod
    def _keys(table: pd.DataFrame, key: tuple[str, ...]) -> list[tuple]:
        return list(zip(*(table[c].tolist() for c in key), strict=True))

    def update(self, objects: pd.DataFrame, fovs: pd.DataFrame) -> list[LiveUpdate]:
        """Add every field whose FOV row was appended since the last call, in order.

        A ``repeat`` column (the former name of ``biological_repeat``) is refused,
        naming ``biological_repeat``.
        """
        if not isinstance(objects, pd.DataFrame) or not isinstance(fovs, pd.DataFrame):
            raise TypeError("objects and fovs must be pandas DataFrames")
        refuse_repeat_alias(objects=objects, fovs=fovs)
        self._read[0].check(objects, self._n_objects, self.key, self._waiting)
        self._read[1].check(fovs, self._n_fovs, self.key, ())
        new_objects = objects.iloc[self._n_objects :]
        new_fovs = fovs.iloc[self._n_fovs :]
        if new_fovs.empty and new_objects.empty:
            return []
        if fovs.empty:
            # No field yet: the objects wait, and the key is resolved with the first
            # FOV row (an empty FOV table would read every optional column as absent).
            self._take(objects)
            return []
        key = self._resolve_key(objects, fovs)
        self._check_key_types(new_objects if len(new_objects) else objects, fovs, key)
        # Before any field is added: a key that names two fields would pool their objects.
        self._check_fov_keys(fovs, new_fovs, key)
        waiting = [*self._waiting, *range(self._n_objects, len(objects))]
        self._check_late(objects.loc[:, list(key)].iloc[waiting], key)
        self._take(objects)
        self._read[1].keep(fovs)
        updates = []
        # Records keep each column's type; iterrows would turn integers into floats
        # when every other column is numeric.
        for metadata in new_fovs.to_dict("records"):
            updates.append(self._add_field(metadata, key, objects))
        return updates

    def _check_late(self, new_objects: pd.DataFrame, key: tuple[str, ...]) -> None:
        """Refuse objects appended for a field already added."""
        late = [k for k in self._keys(new_objects, key) if k in self._added]
        if late:
            raise ValueError(
                f"objects appended for field(s) already added {sorted(set(late))[:3]}; "
                "append a field's objects before its FOV row"
            )

    def _add_field(
        self, metadata: dict[str, Any], key: tuple[str, ...], objects: pd.DataFrame
    ) -> LiveUpdate:
        """Add the field of one FOV row with its buffered objects, and return its update."""
        started = time.perf_counter()
        fov_key = tuple(metadata[c] for c in key)
        named = self._keys(objects.loc[:, list(key)].iloc[self._waiting], key)
        mine = [row for row, k in zip(self._waiting, named, strict=True) if k == fov_key]
        selected = objects.iloc[mine]
        read = time.perf_counter() - started
        results = self.session.add_fov(selected.reset_index(drop=True), metadata)
        # Consume the row and its objects only once the session has the field: a field
        # that raises stays in place and is tried again on the next update.
        self._waiting = sorted(set(self._waiting).difference(mine))
        self._added.add(fov_key)
        self._n_fovs += 1
        update = LiveUpdate(
            metadata,
            len(selected),
            results,
            read,
            self.pending_objects,
            self.session.observation_unit,
            _order_check(self.session, results),
        )
        self.updates.append(update)
        return update

    def _take(self, objects: pd.DataFrame) -> None:
        """Count every row of ``objects`` as read; the new ones wait for their FOV row."""
        self._waiting.extend(range(self._n_objects, len(objects)))
        self._n_objects = len(objects)
        self._read[0].keep(objects)

    @property
    def pending_objects(self) -> int:
        """Object rows read whose FOV row has not arrived yet."""
        return len(self._waiting)


__all__ = ["LiveTables"]
