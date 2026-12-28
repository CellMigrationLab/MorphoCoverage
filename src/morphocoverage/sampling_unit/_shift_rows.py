"""How large a whole table's shift is in each repeat, and how far it moves with other fields
(private; ``whole_table``; owner, 27 December 2026: one measure for features and embeddings).

Each repeat's observations are projected on the direction in which the *other* repeats moved,
the direction the whole-table test projects its shifts on. The projection is one value per
observation, so it is read as any feature is: Cohen's d, its interval and its movement come from
``contrast_sampling.sampling_row``. Positive: the repeat moved the way the others did. With one
repeat there is no other, so no direction: its row has its fields and wells, and no d.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._identity import is_among
from .._seeds import group_rng
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..statistics import cohen_d
from .contrast_sampling import MIN_FIELDS, sampling_row


def _units(values: np.ndarray, meta: pd.DataFrame, wells: bool) -> list[list[np.ndarray]]:
    """The projected ``values`` of one side as wells of fields (one unit when no well is named)."""
    unit = meta["unit"].to_numpy() if wells else np.zeros(len(meta))
    held = pd.Series(values).groupby([unit, meta["field"].to_numpy()])
    units: dict[Any, list[np.ndarray]] = {}
    for (well, _), field in held:
        units.setdefault(well, []).append(field.to_numpy())
    return list(units.values())


def shift_rows(
    z: np.ndarray,
    meta: pd.DataFrame,
    both: Sequence[Any],
    deltas: np.ndarray,
    names: Mapping[str, Any],
    random_state: int,
    wells: bool,
) -> list[dict[str, Any]]:
    """One row per repeat of ``both`` with the columns of ``ConditionContrast.table`` that a
    result is read from: ``z``, a comparison's scaled observations; ``meta``, their condition,
    repeat, field and well; ``deltas``, each repeat's shift; ``names``, its ``table``,
    ``condition`` and ``control``; ``wells``: whether the ``unit`` of ``meta`` is a well."""
    rows: list[dict[str, Any]] = []
    labels = {key: names[key] for key in ("table", "condition", "control")}
    for repeat, own in zip(both, deltas, strict=True):
        others = deltas.sum(axis=0) - own
        length = float(np.linalg.norm(others))
        alone = len(both) < 2
        if not alone and not length > 0:
            continue
        sides = []
        for condition in (names["condition"], names["control"]):
            mine = is_among(meta[CONDITION_COLUMN].to_numpy(), [condition])
            here = mine & is_among(meta[REPEAT_COLUMN].to_numpy(), [repeat])
            sides.append(_units(z[here] @ (others / (length or 1.0)), meta[here], wells))
        pooled = (np.concatenate([f for unit in side for f in unit]) for side in sides)
        d = np.nan if alone else cohen_d(*pooled)
        rng = group_rng(random_state, {**labels, REPEAT_COLUMN: repeat, "question": "enough"})
        fields = [sum(len(unit) for unit in side) for side in sides]
        rows.append(
            {
                "table": names["table"],
                "condition": names["condition"],
                "control_condition": names["control"],
                REPEAT_COLUMN: repeat,
                "fields": fields[0],
                "control_fields": fields[1],
                "technical": len(sides[0]) * wells,
                "control_technical": len(sides[1]) * wells,
                "d_objects": d,
                **sampling_row(*sides, d, rng),
                **({"assessable": min(fields) >= MIN_FIELDS} if alone else {}),
            }
        )
    return rows


__all__ = ["shift_rows"]
