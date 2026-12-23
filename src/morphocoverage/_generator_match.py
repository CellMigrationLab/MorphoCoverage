"""Does a feature column equal the output of a random number generator? (private)

Placeholder or simulated values left in a table by mistake are the draws of a common
generator, shifted and scaled. ``match_columns`` compares each column with the draws of
``SOURCES`` for the ``SEEDS``, and reports exact matches only, at the precision the table
keeps. It does not ask whether values "look random", and it finds nothing once the rows were
sorted, filtered or regrouped.

**The match.** Draws ``s`` and values ``x`` match when ``x = a + b * s`` within the rounding of
``x``. Any four values in a row keep their order (reversed when ``b < 0``) and the relative
place of the second smallest between the smallest and the largest, whatever ``a`` and ``b``: an
index sorted on both gives the few places of the streams to try. There, the smallest and the
largest value fix ``a`` and ``b``, and **every** other value must agree.

**The chance of a false match.** Take any column that does not come from a generator, with
rounding error at most ``h`` and range ``R``. Once two values fix ``a`` and ``b``, each other
draw must fall in an interval of width ``4 h R_s / R`` (``R_s``, the range of the draws), which
has probability at most ``q = 20 h / R``: the density of the draws times ``R_s`` is at most 1
for uniform draws and 5 for normal draws within 6 SD. ``MIN_STEPS`` rounding steps (``2 h``)
over the range make ``q <= 0.1``, so ``n`` values match one place with probability at most
``0.1 ** (n - 2)``. The places tried (at most 4.1 million, 3 ways to count rows) times 500
columns and 11 groups of rows are 7e10: with ``MIN_VALUES`` = 25, the chance is below 1e-12 for a
whole table, at the coarsest rounding accepted. (``docs/common/data_format.md`` says it in words.)

The idea (standard draws, compared up to a shift and a scale) is that of the tools
``verifymeasured`` (MIT) and ``rngdetect`` (Apache-2.0); no code of theirs is used.

Shared-private: ``match_columns``, ``Match``, ``MAX_COLUMNS`` and ``MAX_CONDITIONS``, used by ``_feature_rules``.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

# The seeds people type.
SEEDS = (
    *range(14),
    *(21, 42, 69, 99, 100, 101, 111, 123, 321, 333, 666, 777, 999, 1000, 1024, 1234, 1337),
    *(2020, 2021, 2022, 2023, 2024, 2025, 2026),
    *(3407, 4321, 9999, 12345, 31415, 54321, 123456),
)
MIN_VALUES = 25  # the fewest values compared (see the module for the derivation)
MIN_STEPS = 100  # the fewest rounding steps between the smallest and the largest value
MAX_COLUMNS = 2_000  # the columns compared at most; the check says when it applies
MAX_CONDITIONS = 10  # the conditions whose rows are also compared apart
FIRST_DRAWS = 5_000  # a match may start at any of the first draws of a stream
LONGEST = 5_000_000  # the draws of one stream compared at most
MAX_STEP = 500  # the widest table drawn row by row that is looked for
_HEAD = 32  # the values that sort out the places to try; the rest then confirm
_FIRST_ROWS = 1_000  # the rows read first
_MATRIX_ROWS = 8  # the first rows of a table drawn row by row where a match may start
_FOLLOWED = 3  # the streams already matched that are searched further, for the other columns


class Match(NamedTuple):
    """Values equal to draws ``first``, ``first + step``, ... of a seeded generator."""

    column: Any
    condition: Any  # None: the whole column
    source: str  # with its seed
    first: int  # counted from 1
    step: int
    compared: int
    values: int  # the values of the column (or condition); more than ``compared`` past LONGEST


def _python_uniform(seed: int, n: int) -> np.ndarray:
    """``random.Random(seed).random()``, ``n`` times, drawn by NumPy from the same state."""
    state = random.Random(seed).getstate()[1]
    generator = np.random.RandomState()
    generator.set_state(("MT19937", np.array(state[:-1], dtype=np.uint32), state[-1]))
    return generator.random_sample(n)


def _numpy_normal(seed: int, n: int, skip: int) -> np.ndarray:
    """``np.random.seed(seed)`` then ``n`` normal draws, after ``skip`` uniform draws."""
    generator = np.random.RandomState(seed)
    generator.random_sample(skip)
    return generator.standard_normal(n)


def _python_gauss(seed: int, n: int, skip: int) -> np.ndarray:
    """``random.gauss(0, 1)``, ``n`` times (Box-Muller, two draws from two uniforms)."""
    u = _python_uniform(seed, skip + n + n % 2)[skip:]
    radius, angle = np.sqrt(-2.0 * np.log(1.0 - u[1::2])), 2.0 * np.pi * u[::2]
    return np.column_stack([np.cos(angle) * radius, np.sin(angle) * radius]).ravel()[:n]


def _python_normalvariate(seed: int, n: int, skip: int) -> np.ndarray:
    """``random.normalvariate(0, 1)``, ``n`` times (Kinderman-Monahan, 73% of pairs kept)."""
    u = _python_uniform(seed, skip + 2 * (int(1.5 * n) + 200))[skip:]
    u = u[: len(u) // 2 * 2]
    second = 1.0 - u[1::2]
    z = random.NV_MAGICCONST * (u[::2] - 0.5) / second
    return z[z * z / 4.0 <= -np.log(second)][:n]


_NUMPY, _RNG, _PYTHON = "np.random.seed({})", "np.random.default_rng({})", "random.seed({})"
# The streams: how a user would have drawn them, and their standard draws. Generators that use
# uniform draws in pairs have two normal streams: after an even or an odd number of them.
SOURCES: dict[tuple[str, int], Callable[[int, int], np.ndarray]] = {
    (f"{_NUMPY}, normal", 0): lambda seed, n: _numpy_normal(seed, n, 0),
    (f"{_NUMPY}, normal", 1): lambda seed, n: _numpy_normal(seed, n, 1),
    (f"{_NUMPY}, uniform", 0): lambda seed, n: np.random.RandomState(seed).random_sample(n),
    (f"{_RNG}, normal", 0): lambda seed, n: np.random.default_rng(seed).standard_normal(n),
    (f"{_RNG}, uniform", 0): lambda seed, n: np.random.default_rng(seed).random(n),
    (f"{_PYTHON}, uniform", 0): _python_uniform,
    (f"{_PYTHON}, gauss", 0): lambda seed, n: _python_gauss(seed, n, 0),
    (f"{_PYTHON}, gauss", 1): lambda seed, n: _python_gauss(seed, n, 1),
    (f"{_PYTHON}, normalvariate", 0): lambda seed, n: _python_normalvariate(seed, n, 0),
    (f"{_PYTHON}, normalvariate", 1): lambda seed, n: _python_normalvariate(seed, n, 1),
}
_Stream = tuple[tuple[str, int], int]  # a source and a seed
Read = Callable[[Any, slice | np.ndarray], np.ndarray]  # the values of a column at some rows


def _order_and_place(four: Sequence[np.ndarray]) -> np.ndarray:
    """Four values in a row as one number: twice the code of their order, plus the place of
    the second smallest between the smallest and the largest (0 to 1)."""
    code = np.zeros(np.shape(four[0]))
    for bit, (i, j) in enumerate(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))):
        code += (four[i] < four[j]) * float(2 << bit)
    low, high = np.minimum(four[0], four[1]), np.maximum(four[0], four[1])
    low2, high2 = np.minimum(four[2], four[3]), np.maximum(four[2], four[3])
    smallest, largest = np.minimum(low, low2), np.maximum(high, high2)
    second = np.minimum(np.maximum(low, low2), np.minimum(high, high2))
    return code + (second - smallest) / (largest - smallest)


class _Index:
    """The places of some streams, sorted by ``_order_and_place`` of the four draws there."""

    def __init__(self, streams: Sequence[_Stream], starts: int, step: int) -> None:
        """Index the first ``starts`` places, the draws of one column being ``step`` apart."""
        self.streams, self.starts, self.step = streams, starts, step
        length = starts + _HEAD * step
        self.draws = np.empty((len(streams), length))
        keys = np.empty((len(streams), starts))
        for row, (source, seed) in enumerate(streams):
            self.draws[row] = SOURCES[source](seed, length)
            four = [self.draws[row, k * step : k * step + starts] for k in range(4)]
            keys[row] = _order_and_place(four)
        flat = keys.ravel()
        self.order = np.argsort(flat).astype(np.int32)
        self.keys = flat[self.order]

    def places(self, four: np.ndarray, error: float) -> tuple[np.ndarray, np.ndarray]:
        """The streams (rows of ``draws``) and first draws that four values could come from."""
        width = 4.0 * error / np.ptp(four) + 1e-12
        found = []
        for signed in (four, -four):
            key = float(_order_and_place(signed))
            low, high = np.searchsorted(self.keys, [key - width, key + width])
            found.append(self.order[low:high])
        return np.divmod(np.concatenate(found), self.starts)


def _every_stream() -> list[_Stream]:
    """Every source with every seed."""
    return [(source, seed) for source in SOURCES for seed in SEEDS]


@lru_cache(maxsize=1)
def _first_draws() -> _Index:
    """The index of the first draws of every stream, kept for the next table."""
    return _Index(_every_stream(), FIRST_DRAWS, 1)


class _Rounding(NamedTuple):
    """How a column was rounded, read from its first values."""

    decimals: int
    digits: int  # significant
    single: bool  # float32

    def error(self, values: np.ndarray) -> np.ndarray:
        """The largest error of each value: half a step of fixed decimals or significant
        digits, a step of float32 (7 to 9 digits may be float32 written as text), and a few
        steps of float64 for the arithmetic."""
        size = np.abs(values)
        magnitude = np.floor(np.log10(np.maximum(size, 1e-300)))
        error = np.maximum(0.5 * 10.0**-self.decimals, 0.5 * 10.0 ** (magnitude + 1 - self.digits))
        if self.single or 7 <= self.digits <= 9:
            error = np.maximum(error, np.spacing(size.astype(np.float32)).astype(float))
        return error + 8.0 * np.spacing(size.max())


def _rounding(values: np.ndarray) -> _Rounding:
    """The most decimals and significant digits that ``values`` are written with."""
    decimals = digits = 0
    for value in values.tolist():
        mantissa, _, exponent = repr(abs(value)).partition("e")
        whole, _, fraction = mantissa.partition(".")
        fraction = fraction.rstrip("0")
        decimals = max(decimals, len(fraction) - int(exponent or 0))
        digits = max(digits, len((whole + fraction).strip("0")))
    return _Rounding(decimals, digits, bool((values.astype(np.float32) == values).all()))


class _Part(NamedTuple):
    """The first present values of a column, or of the rows of one condition."""

    column: Any
    condition: Any
    rows: np.ndarray | None  # None: every row
    values: np.ndarray
    counts: list[np.ndarray]  # see ``_counts``
    rounding: _Rounding


def _counts(present: np.ndarray, rows: np.ndarray | None) -> list[np.ndarray]:
    """The ways to number the draws of the ``present`` values from 0: a missing value used one,
    or used none, or (within a condition) every row of the table used one."""
    ways = [present, np.arange(len(present))]
    if rows is not None:
        ways.append(rows[present])
    return [way - way[0] for way in ways]


def _part(read: Read, column: Any, condition: Any, rows: np.ndarray | None) -> _Part | None:
    """What to compare first, or ``None``: too few values, whole numbers, or strongly rounded."""
    held = read(column, slice(0, _FIRST_ROWS) if rows is None else rows[:_FIRST_ROWS])
    present = np.flatnonzero(np.isfinite(held))
    if len(present) < _HEAD:  # few values, or mostly missing at the start
        held = read(column, slice(None) if rows is None else rows)
        present = np.flatnonzero(np.isfinite(held))
        if len(present) < MIN_VALUES:
            return None
    present = present[:_HEAD]
    values = held[present]
    rounding = _rounding(values)
    if rounding.decimals <= 0 or np.ptp(values) < 2 * MIN_STEPS * rounding.error(values).max():
        return None
    return _Part(column, condition, rows, values, _counts(present, rows), rounding)


def _agree(values: np.ndarray, error: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Whether ``values`` equal each row of ``draws`` shifted and scaled, within ``error``: the
    smallest and the largest value fix the shift and the scale, the others must follow."""
    low, high = int(np.argmin(values)), int(np.argmax(values))
    # fallback: two equal draws give no scale; the comparison with NaN or infinity is False
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (values[high] - values[low]) / (draws[:, high] - draws[:, low])
        follow = values[low] + scale[:, None] * (draws - draws[:, [low]])
        allowed = 1.02 * (error + max(error[low], error[high]))
        return (np.abs(values - follow) <= allowed).all(axis=1)


class _Search:
    """The search of one table's columns, keeping the stream drawn last."""

    def __init__(self, read: Read) -> None:
        """Start with no stream drawn beyond the index."""
        self.read = read
        self.stream: _Stream | None = None
        self.drawn = np.empty(0)

    def draws(self, stream: _Stream, length: int) -> np.ndarray:
        """The first ``length`` draws of a stream or more, drawn again only when longer."""
        if stream != self.stream or len(self.drawn) < length:
            source, seed = stream
            self.drawn = SOURCES[source](seed, max(length, min(2 * length, LONGEST)))
            self.stream = stream
        return self.drawn

    def find(self, part: _Part, index: _Index) -> tuple[_Stream, Match] | None:
        """The stream that the values of ``part`` equal, and the match."""
        error = part.rounding.error(part.values)
        for k, count in enumerate(part.counts):
            if any(np.array_equal(count, other) for other in part.counts[:k]):
                continue
            start = _clearest(part.values, count, error.max(), index)
            if start is None:
                continue
            row, place = index.places(part.values[start : start + 4], error.max())
            first = place - count[start] * index.step
            row, first = row[first >= 0], first[first >= 0]
            near = np.flatnonzero(count <= count[start] + _HEAD - 1)
            at = first[:, None] + count[near] * index.step
            agree = _agree(part.values[near], error[near], index.draws[row[:, None], at])
            for r, draw in zip(row[agree].tolist(), first[agree].tolist(), strict=True):
                match = self._confirm(part, count, index.streams[r], draw, index.step)
                if match is not None:
                    return index.streams[r], match
        return None

    def _confirm(
        self, part: _Part, count: np.ndarray, stream: _Stream, first: int, step: int
    ) -> Match | None:
        """The match when every value agrees, not the first ones alone (up to ``LONGEST``
        draws), the draws numbered in a way that starts like ``count``."""
        held = self.read(part.column, slice(None) if part.rows is None else part.rows)
        present = np.flatnonzero(np.isfinite(held))
        for way in _counts(present, part.rows):
            if not np.array_equal(way[: len(count)], count):
                continue
            at = first + way * step
            at = at[at < LONGEST]
            if len(at) < MIN_VALUES:
                continue
            values = held[present[: len(at)]]
            draws = self.draws(stream, int(at[-1]) + 1)[at]
            if _agree(values, part.rounding.error(values), draws[None, :])[0]:
                name = stream[0][0].format(stream[1])
                return Match(
                    part.column, part.condition, name, first + 1, step, len(at), len(present)
                )
        return None


def _clearest(values: np.ndarray, count: np.ndarray, error: float, index: _Index) -> int | None:
    """Where the four values in a row start whose order the rounding changes least, or ``None``
    when it could change every order. No draw between them may be missing."""
    if len(values) < 4:
        return None
    four = np.sort(np.lib.stride_tricks.sliding_window_view(values, 4), axis=1)
    gap = np.diff(four, axis=1).min(axis=1)
    usable = (count[3:] - count[:-3] == 3) & (gap > 4.0 * error)
    usable &= count[:-3] * index.step < index.starts
    if not usable.any():
        return None
    spread = np.where(usable, gap / np.maximum(four[:, 3] - four[:, 0], 1e-300), -1.0)
    return int(np.argmax(spread))


def match_columns(
    names: Sequence[Any],
    read: Read,
    n_rows: int,
    conditions: Sequence[tuple[Any, np.ndarray]] = (),
) -> tuple[int, list[Match]]:
    """How many of the columns ``names`` could be compared, and the matches.

    ``read(name, rows)`` gives the values of a column at some rows; whole columns are read one
    at a time and never kept. Each column is compared whole, then the rows of each of the
    ``conditions`` (a label and its row numbers; ``MAX_CONDITIONS`` at most) apart: values
    drawn with an average per condition. The columns may have been drawn one after another, or
    row by row as one matrix.
    """
    apart = list(conditions[:MAX_CONDITIONS]) if len(conditions) > 1 else []
    parts = [
        part
        for name in names
        for condition, rows in [(None, None), *apart]
        if (part := _part(read, name, condition, rows)) is not None
    ]
    compared = len({part.column for part in parts})
    if not parts:
        return 0, []
    search = _Search(read)
    matches: dict[Any, list[Match]] = {name: [] for name in names}

    def look(index: _Index) -> list[_Stream]:
        """Compare what is not matched yet with ``index``; the streams that matched."""
        streams = []
        for part in parts:
            known = matches[part.column]
            if any(m.condition is None or m.condition == part.condition for m in known):
                continue
            found = search.find(part, index)
            if found is not None:
                streams.append(found[0])
                known.append(found[1])
        return list(dict.fromkeys(streams))

    followed = look(_first_draws())[:_FOLLOWED]
    if 1 < len(names) <= MAX_STEP:
        look(_Index(_every_stream(), _MATRIX_ROWS * len(names), len(names)))
    total = min(n_rows * len(names), LONGEST)
    if total > FIRST_DRAWS:
        for stream in followed:
            look(_Index([stream], total, 1))
    return compared, [match for name in names for match in matches[name]]
