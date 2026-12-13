"""``_describe_many`` is ``statistics.describe``, vectorised over equally sized samples (#670).

Registered as a fast variant of ``describe`` in ``tools/gates_register.toml`` (ADR 0014 S2, G7):
the shared check runs both on random, constant, missing, tied and the other S2 inputs, and on a
single value and none, where every descriptor is NaN.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from fast_variants import check_fast_variant, edge_cases

from morphocoverage.statistics import PAPER_DESCRIPTORS, describe
from morphocoverage.strategies._descriptor_resamples import _describe_many


def _one_row(argument: Any) -> Any:
    """``_describe_many``'s input: one sample as the one row of a 2-D array."""
    return argument[np.newaxis, :] if isinstance(argument, np.ndarray) else argument


def _same_descriptors(expected: dict[str, float], actual: dict[str, np.ndarray]) -> list[str]:
    """The fast variant's one row against ``describe``: the same descriptors, each value equal
    (NaN equal to NaN), exactly. The variant returns one array element per sample where
    ``describe`` returns a float: that is the only difference allowed."""
    if list(expected) != list(actual):
        return [f"descriptors {list(actual)}, expected {list(expected)}"]
    problems = []
    for name, value in expected.items():
        row = np.asarray(actual[name])
        if row.shape != (1,) or not np.array_equal(row, [value], equal_nan=True):
            problems.append(f"{name}: {row!r}, expected {value!r}")
    return problems


def test_describe_many_is_describe() -> None:
    # Shapes 1 and 2: a single value (every descriptor NaN) and the smallest described sample.
    check_fast_variant(
        describe,
        _describe_many,
        make_args=lambda values: (values, PAPER_DESCRIPTORS),
        shapes=(64, 7, 2, 1),
        prepare=_one_row,
        compare=_same_descriptors,
    )


def test_each_row_is_described_as_describe_would() -> None:
    """Many samples at once: each row gives ``describe`` on that row."""
    for size in (1, 2, 9):
        for case, samples in edge_cases((5, size), seed=3).items():
            if not len(samples):
                continue
            found = _describe_many(samples, PAPER_DESCRIPTORS)
            for i, row in enumerate(samples):
                for name, value in describe(row, PAPER_DESCRIPTORS).items():
                    assert np.array_equal(found[name][i], value, equal_nan=True), (case, size, name)
