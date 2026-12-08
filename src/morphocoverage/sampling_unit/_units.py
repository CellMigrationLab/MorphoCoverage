"""Shared helpers of the condition contrast and the feature ranking (private).

Both compare each condition with the declared control per repeat, with a
unit that fields share as the shuffled unit (``resolve_unit``):

1. the technical repeat (the FOV table's ``technical_repeat`` column, or the
   column ``technical_col`` names), whatever ``group_cols`` says: an analysis
   group that pools several technical repeats is split by the column;
2. otherwise the analysis group, when ``group_cols`` hold columns beyond the
   condition and the repeat (a ``well`` or ``Metadata_Well`` column, say),
   nested within condition x repeat (a group is identified with its
   condition and repeat, as a technical repeat is), and split some condition
   of a repeat into more than one group;
3. otherwise no unit: the fields' wells or dishes are unknown, and there is
   no test unless the caller declares ``fields_independent=True``, when whole
   fields are shuffled.

Shuffling the fields of a few wells as if they were independent lets a
well-to-well shift pass for a condition effect (with three wells a side and
no condition effect, 42% of such tests gave p <= 0.05; with one dish a side,
57%). A side with a single unit gets no test (its fields cannot stand in for
technical repeats). The helpers here check the arguments, resolve the
columns and the unit, describe the analysis groups, gather each side's
fields by unit in a canonical order (groups by key, fields by FOV key,
values sorted), so the row order of the tables never changes a draw, and run
the randomization test over those units, exactly when the distinct
assignments are few enough to enumerate. The observed statistic is computed
by the same code as the shuffled ones, so a large constant offset on a
feature (an integrated intensity, a background level) cannot move the
p-value.

Shared-private: every public-looking name here is used by ``contrast`` and
``ranking`` (and ``FIELD`` by their summaries).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from itertools import combinations
from math import comb
from typing import Any

import numpy as np
import pandas as pd

from .._checks import as_count, check_seed
from .._identity import IdentityKey, identity_key
from .._seeds import group_key
from .._wording import column_word, listing
from ..metadata import REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN, empty_values
from ..schema import ValidatedInput, canonical_fields, fov_values
from ..statistics import cohen_d, exact_mean, mean_is_zero, scaled_exactly
from ._field_sums import (  # noqa: F401  (_separations, _direct_separations: tests read them)
    _direct_parts,
    _direct_separations,
    _scored,
    _separations,
)
from ._groups import (  # noqa: F401  (re-exported: the contrast and ranking import them here)
    Described,
    contrasts_of,
    control_label,
    describe_groups,
    reference_of,
    sides,
)
from ._null_counts import (
    UNRESOLVED,
    count_extreme,
    magnitude,
    monte_carlo_p,
    resolves,
    separations,
    undecided,
)
from ._reach import UNREACHABLE

FIELD = "field"
# Assignments enumerated exactly, whatever n_permutations asks for: below this many the
# exact p-value costs less than a few thousand random shuffles would.
ENUMERATION_BUDGET = 20000
_CHUNK = 4096  # assignments scored at once


# Why a contrast without a unit that fields share gets no test (``untested_reason``).
NOT_INDEPENDENT = (
    "fields of one dish or well are not independent draws: no technical-repeat column and "
    "no group column nested within condition x repeat says which fields share a well, so "
    "shuffling fields would let a well-to-well shift pass for a condition effect"
)
# What to do about it, said once by the contrast and the ranking alike.
UNKNOWN_WELLS_ADVICE = (
    "No test where the fields' wells or dishes are unknown (fields of one dish or well are not "
    "independent draws): record the technical_repeat column (or name the well column in "
    "group_cols) to test over wells, or pass fields_independent=True (Setup.fields_independent) "
    "if the fields are independent draws of the condition."
)


def check_arguments(
    control: object,
    condition_col: str,
    n_permutations: object,
    random_state: object,
    fields_independent: object = False,
    comparisons: object = None,
) -> tuple[int, int]:
    """The checks ``condition_contrast`` and ``feature_ranking`` share; the counts as ``int``.
    With ``comparisons`` (checked by ``_control.check_comparisons``) ``control`` may be
    ``None``."""
    if comparisons is None or control is not None:
        if not isinstance(control, Mapping) or not control:
            raise ValueError("control must be a non-empty mapping of FOV-table column to value")
        if condition_col not in control:
            raise ValueError(f"control must name the condition column {condition_col!r}")
    if not isinstance(fields_independent, (bool, np.bool_)):
        raise TypeError("fields_independent must be True or False")
    return as_count(n_permutations, "n_permutations", 1), check_seed(random_state)


def resolve_columns(
    data: ValidatedInput,
    condition_col: str,
    repeat_col: str | None,
    technical_col: str | None,
    control: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    """The repeat and technical-repeat columns to use, after checking every named column.

    Only a default may be absent: without the ``biological_repeat`` column the whole
    table is one implicit repeat, and without a ``technical_repeat`` column
    ``resolve_unit`` looks for another unit. A column named explicitly that the FOV table
    does not hold (a misspelling, say) raises, since dropping it would pool
    the repeats or compare fields where technical repeats were meant. The
    technical-repeat column need not be an analysis-group column: groups that
    pool technical repeats are split by it. A field without a technical-repeat
    value raises, since its unit is unknown.
    """
    columns = data.fovs.columns
    if condition_col not in columns:
        raise ValueError(f"condition_col {condition_col!r} is not a column of the FOV table")
    missing = [c for c in control or {} if c not in columns]
    if missing:
        raise ValueError(
            f"control names columns absent from the FOV table: {missing}; name the control "
            f"by FOV-table columns, such as {{{condition_col!r}: ...}}"
        )
    if repeat_col is not None and repeat_col not in columns:
        if repeat_col != REPEAT_COLUMN:
            raise ValueError(
                f"repeat_col {repeat_col!r} is not a column of the FOV table; name the "
                "biological-repeat column, or pass repeat_col=None to compare within the "
                "whole table"
            )
        repeat_col = None  # the default is absent: one implicit repeat
    if technical_col is not None and technical_col not in columns:
        if technical_col != TECHNICAL_REPEAT_COLUMN:
            raise ValueError(
                f"technical_col {technical_col!r} is not a column of the FOV table; name the "
                "technical-repeat column, or pass technical_col=None to go without one"
            )
        technical_col = None  # the default is absent: resolve_unit looks for another unit
    if technical_col is not None:
        unplaced = int(empty_values(data.fovs[technical_col]).sum())
        if unplaced:
            raise ValueError(
                f"{unplaced} of the {len(data.fovs)} fields have no {technical_col!r} value, "
                "so their technical repeat is unknown; fill it in, or pass technical_col=None "
                "to go without one"
            )
    return repeat_col, technical_col


def resolve_unit(
    data: ValidatedInput,
    described: list[dict[str, Any]],
    condition_col: str,
    repeat_col: str | None,
    technical_col: str | None,
) -> tuple[str | None, str | None]:
    """The unit the test shuffles, and why a group column was not used (else ``None``).

    The technical-repeat column when there is one. Otherwise the analysis
    group, named by its columns beyond the condition and the repeat (for
    example ``well``): nested within condition x repeat, since a group is
    identified with its condition and repeat as a technical repeat is (wells
    named ``w1``, ``w2`` in every condition are distinct wells), when some
    condition of a repeat holds more than one such group. Otherwise ``None``:
    the fields are the only units, and they are shuffled only when the caller
    declares them independent.
    """
    if technical_col is not None:
        return technical_col, None
    extras = [c for c in data.group_cols if c not in (condition_col, repeat_col)]
    if not extras:
        return None, None
    name = "/".join(extras)
    per_side: dict[tuple[IdentityKey, IdentityKey], int] = {}
    for d in described:
        side = (identity_key(d["repeat"]), identity_key(d["condition"]))
        per_side[side] = per_side.get(side, 0) + 1
    if max(per_side.values()) < 2:
        return None, (
            f"the group column {name} holds one value per condition and repeat, so it "
            "cannot serve as a unit to shuffle"
        )
    return name, None


def side_units(
    all_groups: list[tuple[dict[str, Any], ValidatedInput]],
    feature: str,
    chosen: list[dict[str, Any]],
    technical_col: str | None,
) -> tuple[list[list[np.ndarray]], int]:
    """The fields (arrays of the feature, NaN dropped) of each unit of a side, and the field count.

    One inner list per unit: per analysis group, one per technical repeat
    when there is a technical-repeat column (a technical repeat is identified
    within its analysis group, so well ``A1`` of two groups is two units),
    else one per group. The order is canonical, never the tables' row order:
    groups by key, technical repeats by label, fields by FOV key
    (``canonical_fields``) and each field's values sorted, so every draw made
    from these arrays is the same for the same data.
    """
    by_key = {group_key(g): d for g, d in all_groups}
    units, acquired = [], 0
    for key in sorted(group_key(group) for group in chosen):
        data = by_key[key]
        order = canonical_fields(data)
        values = fov_values(data, data.feature_values(feature))
        per_field = [np.sort(values[i]) for i in order]
        acquired += len(data.fovs)
        if technical_col is None:
            units.append(per_field)
            continue
        labels = data.fovs[technical_col].to_numpy()[order]
        for label in sorted(dict.fromkeys(labels.tolist()), key=repr):
            units.append([per_field[i] for i in np.flatnonzero(labels == label)])
    return units, acquired


def unit_means(units: list[list[np.ndarray]]) -> np.ndarray:
    """One mean per unit with observations."""
    pooled = [np.concatenate(u) for u in units if sum(len(f) for f in u)]
    return np.array([p.mean() for p in pooled])


# A field whose values cancel by more than this (the sum of their absolute values over the
# absolute value of their sum) has its mean taken exactly (``field_mean``).
CANCELLATION = 2.0**20


def field_mean(values: np.ndarray) -> float:
    """The mean of one field's values: ``values.mean()``, unless they cancel (a condition
    number ``sum |x| / |sum x|`` above ``CANCELLATION``, or a sum of 0 from values that are
    not), then in exact rational arithmetic, rounded once (``statistics.exact_mean``): the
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


def separation_d(first: np.ndarray, second: np.ndarray) -> float:
    """Cohen's d, with a perfect separation as an infinite d instead of undefined.

    When each side holds at least two values, none varies and the means
    differ, the pooled variance is zero and ``cohen_d`` is NaN, yet the sides
    are as separated as they can be; this returns ``+inf`` or ``-inf`` then.
    Equal means with no variation stay NaN, and so does a difference of means
    that is rounding noise (a constant feature such as 0.1 leaves field means
    that differ by about 1e-17): a constant feature is never "separated".
    """
    d = cohen_d(first, second)
    if np.isnan(d) and len(first) >= 2 and len(second) >= 2:
        difference = float(first.mean() - second.mean())
        if not mean_is_zero(difference, np.concatenate([first, second])):
            return float(np.copysign(np.inf, difference))
    return d


def opposite_signs(
    passing: pd.DataFrame,
    by: list[str],
    repeat_col: str | None,
    what: Callable[[tuple[Any, ...]], str],
) -> list[str]:
    """A caveat per ``by`` key whose ``passing`` contrasts have opposite signs of ``d_fields``.

    Passing contrasts of one condition that differ from the control in
    opposite directions in different repeats read as a shift between repeats,
    wells or dishes, not as a consistent effect; ``what`` words the key. Each
    caveat is one sentence, for ``_caveats.caveat_lines``.
    """
    lines = []
    signed = passing[~passing["d_fields"].isna()]
    for key, block in signed.groupby(by, sort=True):
        if not {-1.0, 1.0} <= set(np.sign(block["d_fields"].to_numpy(dtype=float)).tolist()):
            continue
        records = block.to_dict("records")
        listed = listing(
            [
                f"{column_word(repeat_col)} {r[REPEAT_COLUMN]} (d {r['d_fields']:.2f})"
                for r in records
            ]
        )
        lines.append(
            f"{what(key if isinstance(key, tuple) else (key,))} in opposite "
            f"directions in {listed}: that reads as a shift between repeats, wells or dishes, "
            "not as a consistent effect of the condition."
        )
    return lines


def technical_counts(
    t_units: list[list[np.ndarray]], c_units: list[list[np.ndarray]], unit: str | None
) -> tuple[int, int]:
    """Units (technical repeats) with observations on each side; ``(0, 0)`` without a unit."""
    if not unit:
        return 0, 0
    return len(unit_means(t_units)), len(unit_means(c_units))


def untested_reason(
    n_fields: tuple[int, int],
    n_technical: tuple[int, int],
    unit: str | None,
    fields_independent: bool = False,
) -> str | None:
    """Why a contrast gets no randomization test, or ``None`` when it gets one.

    With a unit (``resolve_unit``), a side holding a single one gets no test:
    shuffling that side's fields would treat them as independent wells, and a
    well-to-well shift then passes for a condition effect (in a check with no
    condition effect, 60% of such tests gave p <= 0.05). One well cannot be
    compared with another condition's wells. Without a unit the fields are
    shuffled only when the caller declared them independent draws
    (``fields_independent``); otherwise there is no test (``NOT_INDEPENDENT``).
    """
    if min(n_fields) < 2:
        return "fewer than 2 fields with observations on one side"
    if unit and min(n_technical) == 1:
        named = "" if unit == "technical_repeat" else f" ({unit})"
        return (
            f"only one technical repeat{named} (well) with observations on one side, no "
            "within-repeat technical replication: the fields of one well are not "
            "independent replicates, so there is no test"
        )
    if not unit and not fields_independent:
        return NOT_INDEPENDENT
    return None


def smallest_p(n_treated: int, n_control: int) -> float:
    """The smallest p-value the randomization test can give with these unit counts.

    Each of the ``comb(n, n_treated)`` assignments is equally likely, and the
    observed one is among those at least as extreme; with equal sides its
    mirror (the sides swapped) gives the same |d|, so the floor is twice as high.
    """
    total = comb(n_treated + n_control, n_treated)
    return (2 if n_treated == n_control else 1) / total


def is_exact(total: int, n_permutations: int) -> bool:
    """Whether ``total`` assignments are enumerated: at most ``n_permutations`` or the budget."""
    return total <= max(n_permutations, ENUMERATION_BUDGET)


def _assignments(chosen: Iterator[tuple[int, ...]] | np.ndarray, n: int) -> Iterator[np.ndarray]:
    """Boolean ``(rows, n)`` blocks of treated units, from rows of chosen unit indices."""
    block: list[Any] = []
    for row in chosen:
        block.append(row)
        if len(block) == _CHUNK:
            yield _membership(block, n)
            block = []
    if block:
        yield _membership(block, n)


def _membership(rows: list[Any], n: int) -> np.ndarray:
    inside = np.zeros((len(rows), n), dtype=bool)
    index = np.asarray(rows, dtype=int).reshape(len(rows), -1)
    np.put_along_axis(inside, index, True, axis=1)
    return inside


def _shuffled_items(
    t_units: list[list[np.ndarray]],
    c_units: list[list[np.ndarray]],
    by_unit: bool,
    centre: float = 0.0,
) -> tuple[list[np.ndarray], int]:
    """The shuffled items (their field means, of the values less ``centre``) and how many are
    treated."""
    if centre:
        t_units = [[f - centre for f in u] for u in t_units]
        c_units = [[f - centre for f in u] for u in c_units]
    if by_unit:
        filled_t = [u for u in t_units if sum(len(f) for f in u)]
        filled_c = [u for u in c_units if sum(len(f) for f in u)]
        items = [field_means([u]) for u in [*filled_t, *filled_c]]
        return items, len(filled_t)
    treated, control = field_means(t_units), field_means(c_units)
    return [np.array([m]) for m in np.concatenate([treated, control])], len(treated)


def _centre(t_units: list[list[np.ndarray]], c_units: list[list[np.ndarray]]) -> float:
    """The mean of every observation of both sides: subtracted before the field means are
    taken, so they keep the digits of their departure from the level (``permutation_p``)."""
    values = np.concatenate([f for u in [*t_units, *c_units] for f in u])
    return float(values.mean()) if len(values) else 0.0


def permutation_p(
    t_units: list[list[np.ndarray]],
    c_units: list[list[np.ndarray]],
    by_unit: bool,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    """The randomization p-value of the absolute Cohen's d on field means; NaN when the test
    is numerically unresolved (``_null_counts.UNRESOLVED``).

    The statistic is ``separation_d``, so a shuffle that separates the sides
    perfectly counts as at least as extreme as a perfectly separated
    observation. The field means are taken of the values less their common mean
    (``_centre``), so a large constant offset on a feature does not round them, while zero
    spread is judged on the field means as given (``separation_d``'s rule); every value is
    first multiplied by one power of two, which changes none of these results and keeps the
    sums of squares from overflowing or underflowing (``statistics.scaled_by_power_of_two``);
    values spanning more than that can scale exactly are first averaged per field in exact
    arithmetic, and field means that still cannot be scaled exactly give NaN (unresolved;
    ``_scaled_sides``, ChatGPT review bv, B2).
    The observed |d| is the observed assignment's, computed directly (two passes); ties are
    judged within ``_null_counts.count_extreme``'s allowance in d units. Each assignment is
    scored by the fast sums (``_fast_parts``) where their error bound certifies its decision,
    else directly (``_null_counts.scored``). A flat feature (``separation_d`` undefined)
    gives 1; an observed |d| whose kind is not certain within its error bound, or disagrees
    with ``separation_d`` on whether the sides have spread, or an assignment undecided even
    directly, gives NaN (unresolved), never 1.

    ``by_unit`` shuffles whole technical repeats (each keeps its fields; those
    without observations carry no label that matters and are left out);
    otherwise the fields themselves are shuffled between the sides. When the
    distinct assignments are no more than ``n_permutations`` or
    ``ENUMERATION_BUDGET``, every one is enumerated and the p-value is exact:
    the share of assignments at least as extreme as the observed one, which
    is among them. Otherwise it is ``(extreme + 1) / (n + 1)`` over
    ``n_permutations`` random shuffles, as in Plot&Stats, drawn whether or not the test is
    resolved. Either is never below the smallest p-value the exact test can give
    (``smallest_p``). Values must be finite (``ValueError`` otherwise; missing values are
    dropped before the test).
    """
    t_units, c_units, exact = _scaled_sides(t_units, c_units)
    if not exact:
        return np.nan  # the field means span more than float64 can scale exactly
    canonical = separation_d(field_means(t_units), field_means(c_units))
    if np.isnan(canonical):
        return 1.0  # the observed sides do not separate at all (a flat feature)
    items, n_treated = _shuffled_items(t_units, c_units, by_unit, _centre(t_units, c_units))
    scale = magnitude(np.concatenate([field_means(t_units), field_means(c_units)]))
    n = len(items)
    total = comb(n, n_treated)
    floor = smallest_p(n_treated, n - n_treated)
    exact = is_exact(total, n_permutations)
    draws = None if exact else [rng.permutation(n)[:n_treated] for _ in range(n_permutations)]
    first = _direct_parts(items, _membership([list(range(n_treated))], n))
    observed = float(separations(first.difference, first.pooled, scale)[0])
    if bool(undecided(first, scale)[0]) or not resolves(observed, canonical):
        return np.nan
    chosen = combinations(range(n), n_treated) if draws is None else np.array(draws)
    extreme = 0
    for inside in _assignments(chosen, n):
        null, unsure = _scored(items, inside, scale, observed)
        if unsure:
            return np.nan
        extreme += count_extreme(null, observed)
    p = extreme / total if draws is None else monte_carlo_p(extreme, n_permutations)
    return max(p, floor)


# Field means this far below their largest value, once scaled, are scaled again on their
# own (``_scaled_sides``): their squares would otherwise underflow.
_SMALL_MEANS = 2.0**-400


def _scaled_sides(
    t_units: list[list[np.ndarray]], c_units: list[list[np.ndarray]]
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], bool]:
    """Both sides multiplied by one common power of two (``statistics.scaled_exactly``):
    exact, so every d and rule is unchanged, and no field mean or sum of squares overflows or
    underflows; and whether the field means are exact.

    The test reads the values only through their field means (``field_mean``, exact where
    a field's values cancel). Each field is replaced by its mean, in exact rational
    arithmetic, and those means scaled on their own, when the values span more than a power
    of two can scale exactly (``2**1020``, ``-2**1020`` and ``2**-1020`` in one field: the
    small value would become 0), or when the field means, scaled with the values, are so far
    below them that their squares would underflow (``-1e300, 3, 1e300``) (ChatGPT review bv,
    B2). When even the field means cannot be scaled exactly, the third value is False and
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


def relabellings(
    t_units: list[list[np.ndarray]], c_units: list[list[np.ndarray]], by_unit: bool
) -> int:
    """The distinct assignments of the condition labels ``permutation_p`` draws from."""
    items, n_treated = _shuffled_items(t_units, c_units, by_unit)
    return comb(len(items), n_treated)


def randomization_test(
    t_units: list[list[np.ndarray]],
    c_units: list[list[np.ndarray]],
    unit: str | None,
    n_permutations: int,
    rng: np.random.Generator,
    fields_independent: bool = False,
    reach: float | None = None,
) -> dict[str, Any]:
    """The field-level d and the randomization test of one contrast, as table columns.

    ``unit`` is what ``resolve_unit`` returned. ``technical``/
    ``control_technical`` count the units (technical repeats) with
    observations, ``d_fields`` is ``separation_d`` on field means, and the
    test shuffles whole units when each side holds at least two
    (``permutation_unit`` is then the unit, with its
    ``distinct_assignments``), else, without a unit and with
    ``fields_independent``, whole fields. ``p_floor`` is the smallest
    p-value the test can give with these units (``smallest_p``); ``status``
    is ``"ok"`` or why there is no test (``p_value`` NaN). ``reach``: a test whose floor is
    above it cannot reach the gate and is not run (``_reach.UNREACHABLE``), decided from the
    floor before the test, so never after an unresolved one (``feature_ranking``).
    """
    n_technical = technical_counts(t_units, c_units, unit)
    by_unit = min(n_technical) >= 2
    # The field means of the values scaled as permutation_p scales them: the same d, with no
    # mean overflowing to a false perfect separation near the float64 limit (review of #681).
    t_scaled, c_scaled, exact = _scaled_sides(t_units, c_units)
    t_means, c_means = field_means(t_scaled), field_means(c_scaled)
    row: dict[str, Any] = {
        "technical": n_technical[0],
        "control_technical": n_technical[1],
        # The measure feature_ranking scores: a perfect separation is an infinite d.
        # No d from field means a power of two cannot scale exactly (review bv, B2).
        "d_fields": separation_d(t_means, c_means) if exact else np.nan,
        "permutation_unit": unit if by_unit else FIELD,
        "distinct_assignments": comb(sum(n_technical), n_technical[0]) if by_unit else np.nan,
        "p_value": np.nan,
        "p_exact": False,
        "p_floor": np.nan,
        "status": "ok",
    }
    reason = untested_reason((len(t_means), len(c_means)), n_technical, unit, fields_independent)
    if reason is not None:
        row["status"] = reason
        return row
    if exact and np.isnan(row["d_fields"]):
        # Every field mean equal on both sides (up to rounding): nothing to test.
        row["status"] = "the field means do not vary, so there is nothing to test"
        return row
    shuffled = n_technical if by_unit else (len(t_means), len(c_means))
    row["p_floor"] = smallest_p(*shuffled)
    if reach is not None and row["p_floor"] > reach:
        row["status"] = UNREACHABLE
        return row
    if not exact:
        row["status"] = UNRESOLVED  # no d and no p, never "no variation" (review bv, B2)
        return row
    row["p_exact"] = is_exact(relabellings(t_units, c_units, by_unit), n_permutations)
    row["p_value"] = permutation_p(t_units, c_units, by_unit, n_permutations, rng)
    if np.isnan(row["p_value"]):
        row["status"] = UNRESOLVED  # a d, no p: the arithmetic cannot order the shuffles
    return row
