"""Whole fields drawn with replacement until the mean-precision rule's objects, and the limit
beyond which they are not drawn (``object_rules``).

The draws cost time in proportion to the objects the rule asks for: one draw of 25 million
objects from fields of 2 takes about 12 million picks, 4,000 times (issue 646, a field
100 above a control mean of 0.25). Beyond ``RULE_DRAW_LIMIT`` times the objects acquired the
rule is said to ask for more than the acquisition could show, and nothing is drawn.
"""

from __future__ import annotations

import math

import numpy as np

from .._wording import number
from ._text_bank import section

TEXT = section("sampling").draws

# The rule's objects, as a multiple of the objects acquired, beyond which whole fields are not
# drawn (issue 646; set by the owner, 2026-11-28). At the limit itself the draws still run.
RULE_DRAW_LIMIT = 100


def beyond_draw_limit(n: int, acquired: int, words: str) -> str | None:
    """Why the rule's ``n`` objects are not drawn from ``acquired`` ones, or ``None`` when
    ``n`` is at most ``RULE_DRAW_LIMIT`` times ``acquired``."""
    if n <= RULE_DRAW_LIMIT * acquired:
        return None
    times = number(math.ceil(n / acquired * 10) / 10)  # rounded up: never reads as the limit
    return TEXT["not assessable"].format(
        n=number(n),
        words=words,
        times=times,
        acquired=number(acquired),
        rule_draw_limit=RULE_DRAW_LIMIT,
    )


def fovs_until(
    sizes: np.ndarray, sums: np.ndarray, n: int, draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, objects and FOVs of whole FOVs drawn with replacement until ``n`` objects."""
    means, obtained, used = np.empty(draws), np.empty(draws), np.empty(draws)
    # enough FOVs per batch for most draws to reach n in one go
    batch = max(4, 2 * math.ceil(n / max(sizes.mean(), 1e-12)) + 4)
    counts = sizes.astype(np.int64)  # whole objects per field: exact integer prefix sums
    for d in range(draws):
        count, total, k = 0, 0.0, 0
        while count < n:
            # The same random draws as before (one batch per pass, its unused tail
            # discarded), but the prefix reaching n is found chunk by chunk, so the tail is
            # never gathered or summed (issue 646).
            picks = rng.integers(0, len(sizes), size=batch)
            stop, count = _prefix_reaching(counts, picks, n, count)
            total += float(sums[picks[:stop]].sum())  # one sum: the same rounding as before
            k += stop
        means[d], obtained[d], used[d] = total / count, count, k
    return means, obtained, used


_PREFIX_CHUNK = 1 << 14


def _prefix_reaching(counts: np.ndarray, picks: np.ndarray, n: int, count: int) -> tuple[int, int]:
    """The length of the shortest prefix of ``picks`` whose objects bring ``count`` to ``n``
    (all of ``picks`` when none does), and the count after it."""
    for start in range(0, len(picks), _PREFIX_CHUNK):
        cum = np.cumsum(counts[picks[start : start + _PREFIX_CHUNK]])
        hit = int(np.searchsorted(cum, n - count))  # first reaching n
        if hit < len(cum):
            return start + hit + 1, count + int(cum[hit])
        count += int(cum[-1])
    return len(picks), count
