"""Condition labels shuffled within the biological repeats (private): what the whole-table
shuffle test (``whole_table.shuffle_test``) and the max-over-trials reference of a parameter
search (``trial_reference``) share, written once.

A *unit* (a field, or a whole well) carries one label. A shuffle gives each repeat's labels to
its units in another order, so every repeat keeps its number of units of each condition and a
batch between repeats stays where it was. ``assignments`` counts the distinct ways to do so;
``permuted_within`` draws some at random and ``every_assignment`` lists them all, each once.
Below ``MIN_ASSIGNMENTS`` of them there is no p. A shuffled statistic counts as at least the
observed one within ``count_at_least``'s tie allowance, ``1e-12 * max(observed, 1)``.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations, product
from math import comb, prod
from typing import Any

import numpy as np

# The distinct label assignments a shuffle needs before it gives a p. A two-sided statistic is the
# same with every label swapped, so its smallest p is at least 2 over their number: 0.05 at 40.
# Necessary, not sufficient: a statistic more assignments leave unchanged has a larger smallest p
# (one well a side in each of 6 repeats: 64 assignments, one score, p = 1).
MIN_ASSIGNMENTS = 40


def assignments(labels: np.ndarray, repeat: np.ndarray) -> int:
    """The distinct ways to give the units of each ``repeat`` its ``labels`` (two or more)."""
    total = 1
    for r in np.unique(repeat):
        counts = np.unique(labels[repeat == r], return_counts=True)[1].tolist()
        total *= prod(comb(sum(counts[i:]), count) for i, count in enumerate(counts))
    return total


def permuted_within(labels: np.ndarray, repeat: np.ndarray, n: int, rng: Any) -> np.ndarray:
    """``n + 1`` rows of ``labels`` (one column per unit): the observed ones first, then ``n``
    random orders within each ``repeat``."""
    rows = np.tile(labels, (n + 1, 1))
    for value in np.unique(repeat):
        mine = np.flatnonzero(repeat == value)
        rows[1:, mine] = rng.permuted(rows[1:, mine], axis=1)
    return rows


def _orders(labels: np.ndarray) -> Iterator[np.ndarray]:
    """Every distinct order of ``labels``, each once."""
    first = labels == labels.min()
    if first.all():
        yield labels.copy()
        return
    for chosen in combinations(range(len(labels)), int(first.sum())):
        inside = np.isin(np.arange(len(labels)), chosen)
        for rest in _orders(labels[~first]):
            order = np.empty_like(labels)
            order[inside], order[~inside] = labels.min(), rest
            yield order


def every_assignment(labels: np.ndarray, repeat: np.ndarray) -> Iterator[np.ndarray]:
    """Every distinct assignment of ``labels`` within each ``repeat``, each once, the observed
    one among them (``assignments`` of them)."""
    places = [np.flatnonzero(repeat == value) for value in np.unique(repeat)]
    for orders in product(*(list(_orders(labels[mine])) for mine in places)):
        row = labels.copy()
        for mine, order in zip(places, orders, strict=True):
            row[mine] = order
        yield row


def count_at_least(shuffled: np.ndarray, observed: float) -> int:
    """How many ``shuffled`` statistics are at least ``observed``, ties included."""
    return int((shuffled >= observed - 1e-12 * max(observed, 1.0)).sum())


__all__ = [
    "MIN_ASSIGNMENTS",
    "assignments",
    "count_at_least",
    "every_assignment",
    "permuted_within",
]
