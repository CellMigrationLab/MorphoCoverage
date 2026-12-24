"""The field-level p by exact enumeration in rational arithmetic, without the package, and the
near-constant tables it is compared on (``test_null_counts``, ``test_numerical_resolution``).

Field means are exact rationals of the stored values and every assignment is enumerated. A |d|
counts when it is at least the observed one, ties exact (``p_exact``) or with the package's tie
allowance applied to the exact values (``p_allowance``, decided in rational arithmetic). p is
never below 2 / total for equal sides, else 1 / total.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from itertools import combinations
from math import comb
from typing import Any

import numpy as np
import pandas as pd

RELATIVE_TOLERANCE = Fraction(1e-12)
TIE_ABSOLUTE = Fraction(1e-12)
TIE_RELATIVE = Fraction(1e-12)


def exact_field_means(
    objects: pd.DataFrame, feature: str, condition: str, repeat: str
) -> list[Fraction]:
    """The exact mean of each field of ``condition`` in ``repeat``."""
    mine = objects[(objects["condition"] == condition) & (objects["biological_repeat"] == repeat)]
    fields = [field[feature] for _, field in mine.groupby("position_id", sort=True)]
    return [sum(Fraction(float(v)) for v in values) / len(values) for values in fields]


def _statistic(side: list, other: list, limit: Fraction) -> tuple[str, Any]:
    """``("finite", d squared)``, ``("inf", None)`` or ``("nan", None)`` of two sides of exact
    field means, by the package's rules (``limit``: the zero-spread SD, exact)."""
    m1, m2 = sum(side) / len(side), sum(other) / len(other)
    within = sum((x - m1) ** 2 for x in side) + sum((x - m2) ** 2 for x in other)
    pooled = within / (len(side) + len(other) - 2)
    if pooled <= limit**2:
        return ("nan", None) if abs(m1 - m2) <= limit else ("inf", None)
    return "finite", (m1 - m2) ** 2 / pooled


def at_least_within_allowance(value: Fraction, observed: Fraction) -> bool:
    """Whether a |d| counts against an observed |d| under the package's tie allowance, in exact
    rational arithmetic: ``sqrt(value) >= sqrt(observed) - (a + b sqrt(observed))``, ``value``
    and ``observed`` the squared |d|. Squared twice, each time only where both sides are
    non-negative, so the boundary itself is decided exactly."""
    a, c = TIE_ABSOLUTE, 1 - TIE_RELATIVE
    if c * c * observed <= a * a:  # the threshold is at most 0
        return True
    rest = c * c * observed + a * a - value
    return rest <= 0 or 4 * a * a * c * c * observed >= rest * rest


def exact_row(treated: list[Fraction], control: list[Fraction]) -> dict[str, Any] | None:
    """The exact enumeration of one test; None when the field means do not vary."""
    items, n = [*treated, *control], len(treated)
    limit = RELATIVE_TOLERANCE * sum(abs(x) for x in items) / len(items)
    kind, observed = _statistic(treated, control, limit)
    if kind == "nan":
        return None
    exact = allowance = 0
    for chosen in combinations(range(len(items)), n):
        side = [items[i] for i in chosen]
        other = [items[i] for i in range(len(items)) if i not in chosen]
        what, value = _statistic(side, other, limit)
        compared = kind == what == "finite"
        exact += value >= observed if compared else what == "inf"
        allowance += at_least_within_allowance(value, observed) if compared else what == "inf"
    total = comb(len(items), n)
    floor = Fraction(2 if n == len(control) else 1, total)
    return {
        "total": total,
        "extreme_exact": exact,
        "p_exact": float(max(Fraction(exact, total), floor)),
        "p_allowance": float(max(Fraction(allowance, total), floor)),
    }


Draw = Callable[[np.random.Generator, bool, str, int], np.ndarray]


def _table(seed: int, features: dict[str, Draw], cells: tuple[int, int, int]) -> pd.DataFrame:
    """Six fields per condition (ctrl, drug) and repeat (r1, r2, r3), ``cells`` cells a field in
    each repeat, each feature drawn by ``features[name](rng, treated, repeat, n)``."""
    rng = np.random.default_rng(seed)
    rows = []
    for repeat, n in zip(("r1", "r2", "r3"), cells, strict=True):
        for condition in ("ctrl", "drug"):
            for field in range(6):
                treated = condition == "drug"
                block = {name: draw(rng, treated, repeat, n) for name, draw in features.items()}
                names = {"condition": condition, "biological_repeat": repeat}
                position = f"{condition}-{repeat}-{field}"
                names |= {"repeat_group": repeat, "position_id": position}
                rows.append(pd.DataFrame(block).assign(**names))
                rng.random(n)
    return pd.concat(rows, ignore_index=True)


def _normal(level: float, effect: float) -> Draw:
    gain = {"r1": 1.0, "r2": 1.1, "r3": 0.95}
    return lambda rng, treated, repeat, n: (
        level + gain[repeat] * rng.normal(effect * treated, 1.0, n)
    )


def _near_constant(level: float, effect: float = 0.0) -> Draw:
    """``level`` with a spread of 3e-12 of it, the drug shifted ``effect`` spreads."""
    return lambda rng, treated, repeat, n: level * (1 + 3e-12 * rng.normal(effect * treated, 1, n))


def _rare(value: float, rare: float, share: float) -> Draw:
    """``value`` everywhere but about ``share`` of the drug's cells, which hold ``rare``."""
    return lambda rng, treated, repeat, n: (
        np.where(rng.random(n) < share, rare, value) if treated else np.full(n, value)
    )


def _outliers(rng: np.random.Generator, treated: bool, repeat: str, n: int) -> np.ndarray:
    """1 with a spread of 3e-12; about 2% of the drug's r3 replaced by 1001 or -999 in turn."""
    out = 1 + 3e-12 * rng.normal(size=n)
    if treated and repeat == "r3":
        where = np.flatnonzero(rng.random(n) < 0.02)
        out[where] = np.resize([1001.0, -999.0], len(where))
    return out


NEAR_CONSTANT_TABLES: dict[str, Callable[[], pd.DataFrame]] = {
    "offsets": lambda: _table(
        10,
        {
            "normal": _normal(3, 0.0),
            "counts": lambda rng, treated, repeat, n: rng.poisson(2.0, n).astype(float),
            "near_1e3": _near_constant(1e3),
            "near_1e6_effect": _near_constant(1e6, 1.0),
        },
        (8, 8, 8),
    ),
    "near_constant": lambda: _table(
        5,
        {
            "rare_counts": _rare(0.0, 3.0, 0.05),
            "constant": _rare(0.1, 0.1, 0.0),
            "near": _near_constant(1.0),
            "a": _normal(10, 0.4),
        },
        (8, 8, 8),
    ),
    "outliers": lambda: _table(9, {"near": _outliers, "a": _normal(10, 0.3)}, (4, 8, 20)),
}
