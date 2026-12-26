"""Did I sample enough to resolve the difference from the control? (question 2, with a control).

When a control is declared, the question a microscopist asks of "enough" is
whether the fields acquired pin down the difference the experiment was built
to see, not whether each group's mean reached a fixed precision. Per repeat
and condition, ``sampling_row`` resamples what was acquired, as it was
acquired: technical repeats with replacement, then each one's fields with
replacement (with one technical repeat a side, its fields alone), fields
without observations included (a draw of one adds a field and no cell, #289),
both sides independently, ``n_boot`` times, and takes Cohen's d on the
observations of each draw. From the draws:

- **the interval**: the central ``level`` share of the draws' d (a percentile interval), each
  end moved away from d for the number of fields (``widened``): the percentiles alone are too
  narrow with few fields, and called a difference "shown" in 10-12% of comparisons without
  one with 5 fields a side, 7-8% with 10 (ChatGPT km, 26 December 2026). The factor is
  ``statistics.small_sample_widening``, with the degrees of freedom of both sides' fields;
- **resolved**: the interval excludes 0, so the fields acquired give the
  difference's sign, whatever field-to-field variation they carry;
- **the sampling error of the repeat's value**: the draws' standard deviation of the
  difference of means and of the log of their ratio, the values the paired t-test across
  repeats compares (``repeat_plan`` plans on them);
- **the part between wells** (``between_share``, owner 2026-10-05, #96): the share of the
  draws' variance of d that more fields per well do not reduce, from a nested bootstrap
  (the wells resampled with their fields as acquired, less the fields resampled within
  the wells as acquired); 0 with one well a side, whose interval holds no variation
  between wells;
- **fields to resolve it**: when not resolved, the fields per side at which
  the interval's half-width would fall to |d|, its part within wells shrinking
  as ``1 / fields`` in variance and its part between wells staying (a projection
  from these fields, not a promise), counted as acquired, fields without
  observations included. Sides of unequal size count as the equal sides that compare as
  precisely (``_cell_chance.equal_sides``; owner, 26 December 2026: projected from the
  smaller side, the number came out too low). When the part between wells alone is as wide as |d|
  (``between_wells``), the wells differ too much to tell: more wells in the same
  repeat would help (more biological repeats answer another question). Beyond
  ``PRACTICAL`` times the fields acquired (``beyond``), no number is given.

**The answer comes from the interval** (owner, 26 December 2026). It excludes 0: the
difference is shown. It lies inside ``-SMALL_D`` to ``SMALL_D`` (``small``): enough too, since
any difference in these wells is small. Anything else is not settled, however small the d
seen: a wide interval around 0 leaves room for a large difference.

**Two numbers of fields** (owner, 25 December 2026). At the fields to resolve it, an
experiment with a true difference as large as the one seen shows it in 1 case of 2 only: d
comes out below its true value as often as above. ``projected_fields`` therefore also gives
the fields for ``POWER`` (4 of 5), where the interval's half-width leaves room for d to come
out lower (normal approximation; about twice as many with one well a side).

**More draws close to a limit** (owner, 25 December 2026). The interval comes from random
draws, so the answer and the fields projected have a scatter of their own. ``_scatter``
measures it by resampling the draws themselves: when more than ``1 - level`` of the resamples
give another answer (shown, small, more fields, beyond reach, more wells), the comparison is
close to a limit, and the draws are continued to ``N_CLOSE``. The fields are given as the range
the resamples with the same answer span (``fields_low`` to ``fields_high``, and
``power_fields_low`` to ``power_fields_high`` for 4 of 5), never below one more than
acquired, and without an upper end when more than half of ``1 - level`` of the resamples say
beyond reach or more wells; ``draws`` says how many draws were taken. An exact interval has no
scatter.

**Fewer than ``MIN_FIELDS`` fields a side: not assessable** (audit 10, owner,
2026-10-06). A percentile bootstrap of 3 fields a side called a difference "shown" in 22%
of null comparisons, 11-15% from 5 vs 4 to 10 vs 3 (audit 10B). Below ``MIN_FIELDS`` fields
with observations on either side the row is ``assessable`` False and never ``resolved``;
its interval and sampling errors are kept for the plan of the next experiment
(``repeat_plan``), not for a verdict. **One observation per field and no wells**: no
field or well holds several observations, and the interval of d is the exact one, from the
noncentral t distribution of ``d sqrt(n1 n2 / (n1 + n2))`` (``noncentral_d_interval``),
instead of the bootstrap's; it takes the fields as sampled independently of each other. The
bootstrap still gives the sampling errors.

This is a sampling answer about these wells and repeats: whether the
difference between conditions generalizes is question 9, across biological
repeats. The draws are seeded from each contrast's labels.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .._binary_scale import RELATIVE_TOLERANCE, exponent_of, largest, mean_and_var
from .._wording import NEEDS_PAIRED_DESIGN, folder_unit, technical_words, unpaired_code
from ..bounds import normal_quantile
from ..statistics import POWER, d_of_sides, resample_indices, small_sample_widening
from ._cell_chance import equal_sides

# The share of the bootstrap draws the interval covers.
LEVEL = 0.95
# Draws per contrast, and those of a contrast whose answer is close to a limit (owner, 25
# December 2026).
N_BOOT = 400
N_CLOSE = 4000
# Beyond this many times the fields acquired, the fields to resolve a difference are not given.
PRACTICAL = 4
# A difference below this |d| is small (Cohen's convention): an interval that lies inside
# ``-SMALL_D`` to ``SMALL_D`` answers the question, any wider one that holds 0 does not (owner,
# 26 December 2026).
SMALL_D = 0.2
# Why more fields will not resolve a difference, and what would (owner, 25 December 2026): wells
# of the same repeat, since repeats answer another question (``REPEATS_ANSWER``).
WELLS_DIFFER = "the wells differ too much to tell"
MORE_WELLS = "more wells in the same repeat"
MORE_WELLS_HERE = "more wells in this repeat"
# The wells resampled show too little of the variation between wells: of the experiments said to
# show a difference, in fact fewer do.
LESS_OFTEN = "less often if the wells differ"
REPEATS_ANSWER = "More biological repeats answer another question: is it reproducible?"
# The same on an unpaired table, whose units above the field are its repeat folders (the
# exploratory screen, owner decision 68): there is no well to add, only repeats.
MORE_FOLDERS = "more repeat folders (biological repeats)"
# The same under a declared unpaired design.
MORE_REPEATS = "more biological repeats"


def units_said(text: str, contrast: object) -> str:
    """``text`` with what a difference needs said for the unit of ``contrast``: on an
    unpaired table, more repeat folders (``MORE_FOLDERS``) or biological
    repeats, never more wells; over a whole table, more wells of no repeat in particular."""
    settings = getattr(contrast, "settings", None) or {}
    if not folder_unit(settings.get("unit")):
        if settings.get("repeat_col", "") is None:
            return text.replace(MORE_WELLS, "more wells").replace(MORE_WELLS_HERE, "more wells")
        return text
    # Under the declared design n counts individuals: two folders of one are no more repeats.
    declared = unpaired_code(settings) == NEEDS_PAIRED_DESIGN
    more = MORE_REPEATS if declared else MORE_FOLDERS
    text = text.replace(f" {REPEATS_ANSWER}", "")
    for words in (WELLS_DIFFER, LESS_OFTEN):
        text = text.replace(words, words.replace("wells", technical_words(settings["unit"])[1]))
    return text.replace(MORE_WELLS, more).replace(MORE_WELLS_HERE, more)


# Below this many fields with observations on a side, "shown" is not assessable (audit 10,
# owner, 2026-10-06).
MIN_FIELDS = 5
SAMPLING_COLUMNS = [
    "d_low",
    "d_high",
    "assessable",
    "interval",
    "widened",
    "resolved",
    "fields_to_resolve",
    "fields_low",
    "fields_high",
    "power_fields_low",
    "power_fields_high",
    "draws",
    "small",
    "beyond",
    "between_wells",
    "between_share",
    "difference_se",
    "log_ratio_se",
]
# A contrast with no interval: its sampling columns.
NOT_SAMPLED: dict[str, Any] = {
    "d_low": np.nan,
    "d_high": np.nan,
    "assessable": False,
    "interval": "",
    "widened": np.nan,
    "resolved": False,
    "fields_to_resolve": np.nan,
    "fields_low": np.nan,
    "fields_high": np.nan,
    "power_fields_low": np.nan,
    "power_fields_high": np.nan,
    "draws": 0,
    "small": False,
    "beyond": False,
    "between_wells": False,
    "between_share": np.nan,
    "difference_se": np.nan,
    "log_ratio_se": np.nan,
}


def _draw(bounds: Any, rng: np.random.Generator) -> np.ndarray:
    """One number below each of ``bounds``, in their order: the numbers one call a unit
    (``rng.integers(n, size=n)``) would give."""
    return rng.integers(bounds)


class _Side:
    """One side's units (each its fields' values), resampled. A side of few wells and fields
    gives the same resample many times: what each one's d reads is worked out once."""

    def __init__(self, units: list[list[np.ndarray]]) -> None:
        self.count = len(units)
        self.units = [unit for unit in units if unit]
        self._last: tuple[tuple, np.ndarray] = ((), np.empty(0))
        self._read: dict[tuple, tuple[int, float, float]] = {}
        self._scaled: dict[tuple, tuple[float, float]] = {}

    def bounds(self, by_unit: bool, by_field: bool) -> list[int] | None:
        """What one resample draws, as each number's upper bound, in order: the unit of each
        place, then its fields; ``None`` when the fields to draw depend on the units drawn."""
        sizes = [len(unit) for unit in self.units]
        if by_unit and by_field and len(set(sizes)) > 1:
            return None
        fields = [size for size in sizes for _ in range(size)] if by_field else []
        return [len(sizes)] * len(sizes) * by_unit + fields

    def drawn(self, numbers: list[int], by_unit: bool, by_field: bool) -> tuple:
        """One resample from its ``numbers`` (``bounds``), as the fields taken of each unit
        taken (``None``: as acquired)."""
        n = len(self.units)
        picks = numbers[:n] if by_unit else range(n)
        if not by_field:
            return tuple((i, None) for i in picks)
        taken, start = [], n if by_unit else 0
        for i in picks:
            stop = start + len(self.units[i])
            taken.append((i, tuple(numbers[start:stop])))
            start = stop
        return tuple(taken)

    def draw(self, rng: np.random.Generator) -> tuple:
        """One resample of units and fields, drawn one unit after the other (``drawn``)."""
        n = len(self.units)
        numbers = _draw([n] * n, rng).tolist()
        for i in numbers[:n]:
            size = len(self.units[i])
            numbers += _draw([size] * size, rng).tolist()
        return self.drawn(numbers, True, True)

    def values(self, drawn: tuple) -> np.ndarray:
        """The observations of one resample (``draw``)."""
        if drawn != self._last[0]:
            taken: list[np.ndarray] = []
            for i, fields in drawn:
                unit = self.units[i]
                taken += unit if fields is None else [unit[j] for j in fields]
            self._last = drawn, np.concatenate(taken)
        return self._last[1]

    def read(self, drawn: tuple) -> tuple[int, float, float]:
        """One resample's number of observations, mean (NaN without any) and ``largest``."""
        if drawn not in self._read:
            values = self.values(drawn)
            n = len(values)
            mean = np.add.reduce(values) / n if n else np.nan
            self._read[drawn] = n, mean, largest(values)
        return self._read[drawn]

    def scaled(self, drawn: tuple, exponent: int) -> tuple[float, float]:
        """One resample's mean and variance, its values times ``2**exponent``."""
        key = (drawn, exponent)
        if key not in self._scaled:
            self._scaled[key] = mean_and_var(np.ldexp(self.values(drawn), exponent))
        return self._scaled[key]


def _resamples(
    treated: _Side,
    control: _Side,
    rng: np.random.Generator,
    n_boot: int,
    by_unit: bool,
    by_field: bool,
) -> list[tuple[tuple, tuple]]:
    """``n_boot`` resamples of both sides (``_Side.drawn``): units with replacement, then their
    fields with replacement, fields without observations included (#289). ``by_unit=False``
    keeps the units as acquired, ``by_field=False`` each unit's fields as acquired. One call
    draws every number where their bounds are known, the same numbers as one call a unit."""
    first, second = (side.bounds(by_unit, by_field) for side in (treated, control))
    if first is None or second is None:
        return [(treated.draw(rng), control.draw(rng)) for _ in range(n_boot)]
    numbers = _draw(np.tile([*first, *second], (n_boot, 1)), rng).tolist()
    return [
        (
            treated.drawn(row[: len(first)], by_unit, by_field),
            control.drawn(row[len(first) :], by_unit, by_field),
        )
        for row in numbers
    ]


def _draws(
    treated: _Side,
    control: _Side,
    rng: np.random.Generator,
    n_boot: int,
    by_unit: bool = True,
    by_field: bool = True,
) -> np.ndarray:
    """``n_boot`` resamples of both sides: d (``statistics.cohen_d``) and each side's mean (NaN
    when a side drew fewer than two observations, which can happen once empty fields are
    drawn). A draw with one same value everywhere, on both sides, shows no difference: its d is 0,
    not missing. Left out, a count that is 0 in all but one field of one side was "shown", since
    only the draws holding that field were left (ChatGPT km, 26 December 2026)."""
    sampled = []
    for first, second in _resamples(treated, control, rng, n_boot, by_unit, by_field):
        n1, mean1, top1 = treated.read(first)
        n2, mean2, top2 = control.read(second)
        if n1 < 2 or n2 < 2:
            sampled.append((np.nan, np.nan, np.nan))
            continue
        scale = exponent_of(max(top1, top2))
        d = d_of_sides(
            (n1, *treated.scaled(first, scale)),
            (n2, *control.scaled(second, scale)),
            lambda t=first, c=second, k=scale: np.ldexp(
                np.concatenate([treated.values(t), control.values(c)]), k
            ),
        )
        if np.isnan(d) and abs(mean1 - mean2) <= RELATIVE_TOLERANCE * max(top1, top2):
            d = 0.0
        sampled.append((d, mean1, mean2))
    return np.array(sampled, dtype=float)


def noncentral_d_interval(d: float, n1: int, n2: int, level: float = LEVEL) -> tuple[float, float]:
    """The exact ``level`` interval of Cohen's d of two independent normal samples of ``n1``
    and ``n2`` values (Hedges and Olkin 1985; Steiger and Fouladi 1997): ``t = d sqrt(n1 n2 /
    (n1 + n2))`` follows the noncentral t with ``n1 + n2 - 2`` degrees of freedom, and the
    interval inverts it for its noncentrality, scaled back to d. NaN without a d or below
    two values a side."""
    if not np.isfinite(d) or n1 < 2 or n2 < 2:
        return np.nan, np.nan
    scale = np.sqrt(n1 * n2 / (n1 + n2))
    t, df, tail = d * scale, n1 + n2 - 2, (1 - level) / 2

    def gap(ncp: float, target: float) -> float:
        # The cdf as the upper tail of the mirrored t: scipy's noncentral t cdf returns NaN
        # far in its tail (scipy 1.17), its sf stays exact there (as in repeat_plan).
        value = float(stats.nct.sf(-t, df, -ncp))
        return (value if np.isfinite(value) else float(stats.nct.cdf(t, df, ncp))) - target

    def bound(target: float) -> float:
        # The cdf at t falls as the noncentrality grows: widen a bracket around t to the root.
        width = 2.0
        while gap(t - width, target) * gap(t + width, target) > 0 and width < 1e3:
            width *= 2
        return float(optimize.brentq(gap, t - width, t + width, args=(target,)))

    return float(bound(1 - tail) / scale), float(bound(tail) / scale)


def _one_per_field(units: list[list[np.ndarray]]) -> bool:
    """Whether a side is one unit (no wells) whose fields hold at most one observation each:
    nothing groups its observations."""
    units = [u for u in units if u]
    return len(units) == 1 and all(len(field) <= 1 for field in units[0])


def _variance(d: np.ndarray) -> np.ndarray:
    """The variance of draws of d, over the last axis (NaN without two)."""
    if d.shape[-1] < 2:
        return np.full(d.shape[:-1], np.nan)
    return np.var(d, axis=-1, ddof=1)


class _Draws(NamedTuple):
    """The draws of one contrast: d and the means of every finite draw of the interval
    (``values``) and, with two wells or more on a side, the d of the wells resampled with their
    fields as acquired (``wells``) and of the fields resampled within the wells (``fields``)."""

    values: np.ndarray
    wells: np.ndarray
    fields: np.ndarray


def _sample(
    treated: _Side,
    control: _Side,
    rng: np.random.Generator,
    n_boot: int,
) -> _Draws:
    """``n_boot`` draws of each kind (``_Draws``), those without a d left out."""
    values = _draws(treated, control, rng, n_boot)
    values = values[np.isfinite(values[:, 0])]
    if max(treated.count, control.count) < 2:
        return _Draws(values, np.empty(0), np.empty(0))
    wells = _draws(treated, control, rng, n_boot, by_field=False)[:, 0]
    fields = _draws(treated, control, rng, n_boot, by_unit=False)[:, 0]
    return _Draws(values, wells[np.isfinite(wells)], fields[np.isfinite(fields)])


def _widened(first: int, second: int, level: float) -> float:
    """How many times as far from d the ends of the bootstrap's interval belong with ``first``
    and ``second`` fields a side: the widening every bootstrap over few fields gets, with
    Welch's degrees of freedom (``2 (n - 1)`` with equal sides, near the smaller side's when it
    is much smaller)."""
    df = (1 / first + 1 / second) ** 2 / sum(1 / (n**2 * (n - 1)) for n in (first, second))
    return small_sample_widening(equal_sides(first, second), level, df)


def _bounds(d: np.ndarray, level: float, seen: float, widened: float) -> np.ndarray:
    """The central ``level`` share of draws of d, over the last axis: its low and high ends,
    each ``widened`` times as far from the d ``seen``."""
    tail = (1 - level) / 2
    return seen + (np.quantile(d, [tail, 1 - tail], axis=-1) - seen) * widened


def _between_share(total: Any, wells: np.ndarray, fields: np.ndarray) -> Any:
    """The share of the variance of d (``total``) that is between wells, which more fields per
    well do not reduce (#96): the wells resampled with their fields as acquired carry the
    variation between wells and their field error once, the fields resampled within wells held
    as acquired carry the field error alone, and the difference is the part between wells
    (a nested bootstrap, as a one-way analysis of variance splits the variance of well
    means). 0 with one well a side: the interval then holds no variation between wells."""
    between = np.nan_to_num(np.maximum(_variance(wells) - _variance(fields), 0.0))
    total = np.asarray(total)
    # Draws of d without variation: nothing is between wells.
    share = np.divide(between, total, out=np.zeros(np.shape(total)), where=total > 0)
    return np.minimum(share, 1.0)


def projected_fields(
    fields: float,
    d: float,
    low: float,
    high: float,
    between_share: float = 0.0,
    power: float = 0.5,
    level: float = LEVEL,
) -> tuple[float, bool]:
    """The fields a side at which the interval's half-width would fall to |d|, projected from
    its field part only (``between_share`` of its variance does not shrink with more fields,
    the rest as ``1 / fields``), and whether the part between wells alone is already as wide
    as |d|: then more fields will not resolve it (``inf``, ``True``). There, a true difference
    of |d| is shown in half of the experiments; for another ``power`` the half-width must leave
    room for a d that comes out lower, ``(z + z_power) / z`` times narrower."""
    half = (high - low) / 2 * (1 + normal_quantile(power) / normal_quantile((1 + level) / 2))
    share = float(between_share) if np.isfinite(between_share) else 0.0
    if not d:
        return np.inf, False
    between, within = half**2 * share, half**2 * (1 - share)
    if between >= d**2:
        return np.inf, True
    return fields * within / (d**2 - between), False


# The answers of an assessable comparison.
_SHOWN, _SMALL, _MORE_FIELDS = "shown", "small", "more fields"
_BEYOND, _MORE_WELLS = "beyond reach", "more wells"
# The answers with no number of fields within reach.
_NO_FIELDS = (_BEYOND, _MORE_WELLS)


def _answer(
    acquired: float, d: float, low: float, high: float, share: float, level: float
) -> tuple[str, float]:
    """The answer of one assessable comparison and, where more fields would resolve it, how
    many a side (``projected_fields``)."""
    if low > 0 or high < 0:
        return _SHOWN, np.nan
    if -SMALL_D < low and high < SMALL_D:
        return _SMALL, np.nan
    needed, between = projected_fields(acquired, d, low, high, share, level=level)
    if between:
        return _MORE_WELLS, np.nan
    return (_BEYOND if needed > PRACTICAL * acquired else _MORE_FIELDS), needed


def _scatter(
    draws: _Draws,
    acquired: float,
    d: float,
    level: float,
    rng: np.random.Generator,
    widened: float,
) -> pd.DataFrame:
    """The answer, the fields it takes and the fields for ``POWER`` over resamples of the
    draws themselves: how far another set of as many draws could have moved them."""

    def again(d_draws: np.ndarray) -> np.ndarray:
        return d_draws[resample_indices(len(d_draws), N_BOOT, rng)]

    sampled = again(draws.values[:, 0])
    lows, highs = _bounds(sampled, level, d, widened)
    shares = np.zeros(N_BOOT)
    if len(draws.wells) and len(draws.fields):
        shares = _between_share(_variance(sampled), again(draws.wells), again(draws.fields))
    rows = []
    for low, high, share in zip(lows, highs, shares, strict=True):
        answer, needed = _answer(acquired, d, low, high, share, level)
        most, _ = projected_fields(acquired, d, low, high, share, POWER, level)
        rows.append((answer, needed, most))
    return pd.DataFrame(rows, columns=["answer", "fields", "power_fields"])


def _range(fields: pd.Series, acquired: float, level: float) -> tuple[float, float]:
    """The central ``level`` share of the projected ``fields``, whole and beyond those
    acquired, which do not show the difference (``inf`` where no number would)."""
    tail = (1 - level) / 2
    ends = np.quantile(fields.to_numpy(float), [tail, 1 - tail], method="inverted_cdf")
    low, high = np.maximum(np.ceil(ends), np.floor(acquired) + 1)
    return float(low), float(high)


def _projection(
    acquired: float,
    d: float,
    bounds: tuple[float, float],
    share: float,
    level: float,
    scatter: pd.DataFrame | None,
) -> dict[str, Any]:
    """The columns of a comparison not shown: why, and the fields that would show it, with
    their ``scatter`` (``None``: an exact interval, or none asked)."""
    answer, needed = _answer(acquired, d, *bounds, share, level)
    if answer == _SMALL:
        return {"small": True}
    if answer == _MORE_WELLS:
        return {"between_wells": True}
    row = {
        "fields_to_resolve": float(np.ceil(needed)) if np.isfinite(needed) else np.inf,
        "beyond": answer == _BEYOND,
    }
    if answer == _BEYOND:
        return row
    most, _ = projected_fields(acquired, d, *bounds, share, POWER, level)
    same = pd.DataFrame({"fields": [needed], "power_fields": [most]})
    if scatter is not None and scatter["answer"].eq(answer).any():
        same = scatter[scatter["answer"] == answer]
    for column in ("fields", "power_fields"):
        row[f"{column}_low"], row[f"{column}_high"] = _range(same[column], acquired, level)
    # Close to an answer no number of fields within reach gives: the range has no upper end.
    if scatter is not None and scatter["answer"].isin(_NO_FIELDS).mean() > (1 - level) / 2:
        row["fields_high"] = row["power_fields_high"] = np.inf
    return row


def sampling_row(
    t_units: list[list[np.ndarray]],
    c_units: list[list[np.ndarray]],
    d: float,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
    min_fields: int = MIN_FIELDS,
    n_close: int = N_CLOSE,
) -> dict[str, Any]:
    """Whether the fields acquired resolve the difference ``d`` (see the module); below
    ``min_fields`` fields a side, not ``assessable``. ``n_close``: the draws of a comparison
    close to a limit; at most ``n_boot``, the scatter is not looked at."""
    empty = dict(NOT_SAMPLED)
    filled = [sum(1 for u in units for f in u if len(f)) for units in (t_units, c_units)]
    n_fields = min(filled)
    if not np.isfinite(d) or n_fields < 2:
        return empty
    treated, control = _Side(t_units), _Side(c_units)
    draws = _sample(treated, control, rng, n_boot)
    if len(draws.values) < n_boot / 2:
        return empty
    # In fields acquired, empty ones included: the draws hold them too (#289).
    acquired = equal_sides(sum(len(u) for u in t_units), sum(len(u) for u in c_units))
    assessable = n_fields >= min_fields
    exact = _one_per_field(t_units) and _one_per_field(c_units)
    widened = _widened(*filled, level)
    scatter = None
    if assessable and not exact and n_close > n_boot:
        scatter = _scatter(draws, acquired, d, level, rng, widened)
        if scatter["answer"].value_counts(normalize=True).iloc[0] < level:
            more = _sample(treated, control, rng, n_close - n_boot)
            draws = _Draws(*map(np.concatenate, zip(draws, more, strict=True)))
            scatter, n_boot = _scatter(draws, acquired, d, level, rng, widened), n_close
    values = draws.values
    bounds, interval = _bounds(values[:, 0], level, d, widened), "bootstrap"
    if exact:
        # Independent observations: the exact interval (see the module).
        counts = [sum(len(f) for u in units for f in u) for units in (t_units, c_units)]
        bounds, interval = noncentral_d_interval(d, *counts, level), "noncentral t"
        widened = 1.0
    low, high = map(float, bounds)
    row = {
        **empty,
        "d_low": low,
        "d_high": high,
        "assessable": assessable,
        "interval": interval,
        "widened": widened,
        "resolved": bool(assessable and (low > 0 or high < 0)),
        "draws": n_boot,
        "difference_se": float(np.std(values[:, 1] - values[:, 2], ddof=1)),
    }
    # The log ratio from the draws whose means are both positive (a draw of only the lowest
    # fields can reach 0), when most are: the test takes the log ratios when the acquired
    # means are positive, whatever a few draws give.
    positive = (values[:, 1] > 0) & (values[:, 2] > 0)
    if positive.sum() >= n_boot / 2:
        ratios = np.log(values[positive, 1] / values[positive, 2])
        row["log_ratio_se"] = float(np.std(ratios, ddof=1))
    share = float(_between_share(_variance(values[:, 0]), draws.wells, draws.fields))
    row["between_share"] = share
    if assessable and not row["resolved"]:
        row.update(_projection(acquired, d, (low, high), share, level, scatter))
    return row


__all__ = [
    "LEVEL",
    "MIN_FIELDS",
    "MORE_FOLDERS",
    "MORE_WELLS",
    "NOT_SAMPLED",
    "N_BOOT",
    "N_CLOSE",
    "PRACTICAL",
    "SAMPLING_COLUMNS",
    "SMALL_D",
    "noncentral_d_interval",
    "projected_fields",
    "sampling_row",
    "units_said",
]
