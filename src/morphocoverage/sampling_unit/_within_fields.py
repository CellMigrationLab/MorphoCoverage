"""Two classes of cells compared inside each field (private; ``class_contrast``).

A field that is brighter or denser than another shifts both of its classes alike. So the
difference is taken inside each field that holds both classes, then averaged over the fields of a
biological repeat. A field with ``a`` cells of one class and ``b`` of the other weighs
``a * b / (a + b)``, the inverse of the variance of its difference: a field with a single cell of a
class counts, but little (the weights of Cochran and of Mantel and Haenszel).

Averaging the two classes' means with these same weights says the same, since the difference of the
two averages is the average difference (``field_means``). A fold change is the ratio of the
two averages; a mean of the fields' own ratios would lean to one side when a class has few
cells a field.

``field_test`` is the exploratory test on the cells: every biological repeat counts alike, and the
classes are shuffled inside each field only, so a difference between fields is in every
shuffle too and cannot make a small p. Its d divides the difference by the SD of the cells of one
class in one field.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from ..statistics import scaled_by_power_of_two, stable_mean
from ._null_counts import count_extreme, magnitude, separations

_CHUNK = 2_000_000  # random keys held at once


class Pairs(NamedTuple):
    """The cells of one repeat in the fields that hold both classes."""

    values: np.ndarray
    is_class: np.ndarray
    field: np.ndarray

    def fields(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each field's values of the class and of the reference."""
        return [
            (self.values[here & self.is_class], self.values[here & ~self.is_class])
            for here in (self.field == f for f in np.unique(self.field))
        ]


def _weight(of_class: np.ndarray, base: np.ndarray) -> float:
    return len(of_class) * len(base) / (len(of_class) + len(base))


def field_means(pairs: Pairs) -> tuple[float, float]:
    """The mean of the class and of the reference, each field weighing the same in both."""
    fields = pairs.fields()
    if not fields:
        return np.nan, np.nan
    weights = np.array([_weight(*sides) for sides in fields])
    weights /= weights.sum()
    means = np.array([[stable_mean(side) for side in sides] for sides in fields])
    return float(weights @ means[:, 0]), float(weights @ means[:, 1])


class _Field(NamedTuple):
    """One field: its values less their mean, the cells drawn as the class (the smaller side, so
    ``sign`` is -1 when that is the reference), and its shares in the test."""

    centred: np.ndarray
    drawn: int
    sign: int
    weight: float
    share: float


@dataclass(frozen=True)
class _Design:
    """The fields of every repeat and what d needs of them."""

    fields: list[_Field]
    squares: float
    freedom: int
    scale: float

    def d(self, sums: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """The difference and the variance left in the fields, from each field's sum of the
        centred values of the class: the weight times the difference is that sum."""
        difference = sum(f.share * s for f, s in zip(self.fields, sums, strict=True))
        between = sum(s * s / f.weight for f, s in zip(self.fields, sums, strict=True))
        return difference, (self.squares - between) / self.freedom

    def p_value(self, observed: float, count: int, rng: np.random.Generator) -> float:
        """p over ``count`` shuffles of the classes inside each field."""
        size = max(len(f.centred) for f in self.fields)
        step = max(1, _CHUNK // size)
        extreme = 0
        for start in range(0, count, step):
            rows = min(step, count - start)
            shuffled = self.d([_drawn_sums(f, rows, rng) for f in self.fields])
            extreme += count_extreme(separations(*shuffled, self.scale), observed)
        return (extreme + 1) / (count + 1)


def _drawn_sums(field: _Field, rows: int, rng: np.random.Generator) -> np.ndarray:
    """The class's sum in one field under ``rows`` shuffles of its classes."""
    keys = rng.random((rows, len(field.centred)))
    taken = np.argpartition(keys, field.drawn - 1, axis=1)[:, : field.drawn]
    return field.sign * field.centred[taken].sum(axis=1)


def _design(repeats: list[Pairs]) -> tuple[_Design, list[np.ndarray]]:
    """The design and the observed sums, on values brought to one power of two."""
    scaled = scaled_by_power_of_two(*(p.values for p in repeats))
    fields, sums = [], []
    squares, cells = 0.0, 0
    for pairs, values in zip(repeats, scaled, strict=True):
        held = pairs._replace(values=values).fields()
        total = sum(_weight(*sides) for sides in held) * len(repeats)
        for of_class, base in held:
            together = np.concatenate([of_class, base])
            centred = together - together.mean()
            drawn, sign = min((len(of_class), 1), (len(base), -1))
            fields.append(_Field(centred, drawn, sign, _weight(of_class, base), 1 / total))
            sums.append(np.array([centred[: len(of_class)].sum()]))
            squares += float(centred @ centred)
            cells += len(together)
    scale = magnitude(np.concatenate(scaled))
    return _Design(fields, squares, cells - 2 * len(fields), scale), sums


def field_test(
    repeats: Mapping[Any, Pairs], count: int, rng: np.random.Generator
) -> tuple[float, float, Callable[[int, np.random.Generator], float] | None]:
    """``(d, p, rerun)`` over ``count`` shuffles inside each field, every repeat counting alike;
    ``rerun(B, rng)`` is the p over ``B`` new shuffles. NaN when no field holds a spread: one cell
    of each class everywhere, or values that do not vary."""
    design, sums = _design(list(repeats.values()))
    if design.freedom < 1:
        return np.nan, np.nan, None
    difference, left = design.d(sums)
    observed = float(separations(difference, left, design.scale)[0])
    if np.isnan(observed):
        return np.nan, np.nan, None

    def rerun(shuffles: int, again: np.random.Generator) -> float:
        return design.p_value(observed, shuffles, again)

    return float(np.copysign(observed, difference[0])), rerun(count, rng), rerun


__all__ = ["Pairs", "field_means", "field_test"]
