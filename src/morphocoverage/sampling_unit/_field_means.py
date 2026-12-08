"""The field means of the field-level test (private; ``_units``): each field's mean, taken
exactly where its values cancel, and both sides scaled by one power of two, with the fields
replaced by their exact means where the values span more than a scale can hold (ChatGPT
review bv, B2)."""

from __future__ import annotations

import numpy as np

from .._binary_scale import exact_mean, scaled_exactly

# A field whose values cancel by more than this (the sum of their absolute values over the
# absolute value of their sum) has its mean taken exactly (``field_mean``).
CANCELLATION = 2.0**20


def field_mean(values: np.ndarray) -> float:
    """The mean of one field's values: ``values.mean()``, unless they cancel (a condition
    number ``sum |x| / |sum x|`` above ``CANCELLATION``, or a sum of 0 from values that are
    not), then in exact rational arithmetic, rounded once (``_binary_scale.exact_mean``): the
    mean of ``-1e20, 3, 1e20`` is 1, not 0 (ChatGPT review bv, B2)."""
    mean = values.mean()
    if not len(values) or not np.isfinite(mean):
        return mean
    total = np.abs(values).sum()
    if total == 0 or abs(mean) * len(values) * CANCELLATION >= total:
        return mean
    return exact_mean(values)


def field_means(units: list[list[np.ndarray]]) -> np.ndarray:
    """One mean per field with observations, over every unit (``field_mean``)."""
    return np.array([field_mean(f) for u in units for f in u if len(f)])


# Field means this far below their largest value, once scaled, are scaled again on their
# own (``_scaled_sides``): their squares would otherwise underflow.
_SMALL_MEANS = 2.0**-400


def _scaled_sides(
    t_units: list[list[np.ndarray]], c_units: list[list[np.ndarray]]
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], bool]:
    """Both sides multiplied by one common power of two (``_binary_scale.scaled_exactly``):
    exact, so every d and rule is unchanged, and no field mean or sum of squares overflows or
    underflows; and whether the field means are exact.

    The test reads the values only through their field means (``field_mean``, exact where
    a field's values cancel). Each field is replaced by its mean, in exact rational
    arithmetic, and those means scaled on their own, when the values span more than a power
    of two can scale exactly (``2**1020``, ``-2**1020`` and ``2**-1020`` in one field: the
    small value would become 0), or when the field means, scaled with the values, are so far
    below them that their squares would underflow (``-1e300, 3, 1e300``) (ChatGPT review bv,
    B2). The power of two is the largest that loses no digit (``scaled_exactly``): field
    means of ``1`` beside ``5e-324`` are not scaled at all, and their test is resolved (review
    of #685). When even the field means cannot be scaled exactly, the third value is False and
    the test is numerically unresolved, never a field without its small values."""
    values = np.concatenate([f for u in [*t_units, *c_units] for f in u] or [np.zeros(0)])
    if not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError("the field-level test needs finite values; drop missing values first")
    (scaled_values,), exact = scaled_exactly(values)
    if exact:
        t_scaled = _scaled(t_units, scaled_values[: _size(t_units)])
        c_scaled = _scaled(c_units, scaled_values[_size(t_units) :])
        means = np.concatenate([field_means(t_scaled), field_means(c_scaled)])
        top = float(np.abs(means).max(initial=0.0))
        if top == 0.0 or top >= _SMALL_MEANS:
            return t_scaled, c_scaled, True
        t_units, c_units = t_scaled, c_scaled  # exact multiples: their means scale exactly
    t_units = [[np.array([exact_mean(f)]) if len(f) else f for f in u] for u in t_units]
    c_units = [[np.array([exact_mean(f)]) if len(f) else f for f in u] for u in c_units]
    values = np.concatenate([f for u in [*t_units, *c_units] for f in u])
    (scaled_values,), exact = scaled_exactly(values)
    return (
        _scaled(t_units, scaled_values[: _size(t_units)]),
        _scaled(c_units, scaled_values[_size(t_units) :]),
        exact,
    )


def _size(units: list[list[np.ndarray]]) -> int:
    """The values ``units`` hold."""
    return sum(len(f) for u in units for f in u)


def _scaled(units: list[list[np.ndarray]], scaled: np.ndarray) -> list[list[np.ndarray]]:
    """``units`` with the values of ``scaled`` (their concatenation, scaled), in order."""
    out, start = [], 0
    for unit in units:
        fields = []
        for field in unit:
            fields.append(scaled[start : start + len(field)])
            start += len(field)
        out.append(fields)
    return out


__all__ = ["CANCELLATION", "field_mean", "field_means"]
