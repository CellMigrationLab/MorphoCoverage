"""The neighbour score's bookkeeping gives what its first, slower writing gave."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage._identity import _missing, display, identity_key, typed_labels
from morphocoverage.sampling_unit._trial_methods import _own_elsewhere
from morphocoverage.separation import _blocks

MIXED = {
    "text": ["a", "b", "a", ""],
    "numbers": [1, 2, 1, 3],
    "mixed": [1, "1", 1.0, "a"],
    "missing": ["a", None, float("nan"), "nan"],
}


def _labels_before(values: pd.Series) -> np.ndarray:
    raw = values.astype(object).tolist()
    keys = [None if _missing(v) else identity_key(v) for v in raw]
    shown = display(list(dict.fromkeys(k for k in keys if k is not None)))
    return np.array([str(v) if k is None else shown[k] for v, k in zip(raw, keys, strict=True)])


def _blocks_before(meta: pd.DataFrame, fields: np.ndarray) -> np.ndarray:
    field_ids = pd.Series(fields.astype(str), index=meta.index)
    group = ["condition", "biological_repeat"]
    labels = {c: _labels_before(meta[c]) for c in (*group, "technical_repeat")}
    keys = pd.DataFrame(labels, index=meta.index).agg("\x1f".join, axis=1)
    wells = keys.groupby([labels[c] for c in group]).transform("nunique")
    return np.where(wells.to_numpy() > 1, "well\x1f" + keys, "field\x1f" + field_ids)


@pytest.mark.parametrize("name", MIXED)
def test_typed_labels_are_unchanged(name: str) -> None:
    values = pd.Series(MIXED[name], dtype=object)
    found, before = typed_labels(values), _labels_before(values)
    assert found.dtype == before.dtype
    np.testing.assert_array_equal(found, before)


@pytest.mark.parametrize("seed", range(20))
def test_blocks_and_scored_observations_are_unchanged(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 60))
    fields = rng.integers(0, 8, n)
    wells = rng.choice(np.array([1, "1", "A"], dtype=object), n)
    meta = pd.DataFrame(
        {
            "condition": rng.choice(["ctrl", "drug"], n),
            "biological_repeat": rng.choice(["r1", "r2"], n),
            "technical_repeat": wells if seed % 2 else np.array(["w1"] * n, dtype=object),
        },
        index=rng.permutation(n) + 5,
    )
    blocks = _blocks(meta, fields)
    np.testing.assert_array_equal(blocks, _blocks_before(meta, fields))
    labels = meta["condition"].to_numpy()
    pairs = (blocks[:, None] != blocks[None, :]) & (labels[:, None] == labels[None, :])
    np.testing.assert_array_equal(_own_elsewhere(labels, blocks), pairs.any(axis=1))
