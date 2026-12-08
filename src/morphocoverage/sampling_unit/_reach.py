"""Whether a test can help (private): run a test only when the design lets it reach 0.05."""

from __future__ import annotations

import pandas as pd

from ..statistics import ALPHA

# Why a test is not run when the design cannot make it informative.
UNREACHABLE = (
    "too few technical repeats on a side for the randomization test to reach p ≤ 0.05 after "
    "the Bonferroni correction, so it is not run"
)


def with_test(table: pd.DataFrame) -> pd.Series:
    """The rows of a randomization table whose test is run, resolved or numerically
    unresolved: their smallest possible p (``p_floor``) is set from the design before the
    test runs, so whether a test can reach the gate is decided from it alone, before any p
    is read, and the same way for a resolved and an unresolved test (ChatGPT review bs)."""
    return table["p_floor"].notna()


def reachable(floors: pd.Series, alpha: float = ALPHA) -> pd.Series:
    """Which tests can reach ``alpha`` once corrected over the tests kept: their smallest
    possible p times the number kept is at most ``alpha``, so a test can pass however the
    others fall, under Bonferroni and Benjamini-Hochberg alike (dropping a test lowers the
    factor, so this is repeated until it holds for every test kept)."""
    keep = floors.notna()
    while keep.any():
        kept = keep & (floors * int(keep.sum()) <= alpha)
        if kept.equals(keep):
            break
        keep = kept
    return keep


__all__ = ["UNREACHABLE", "reachable", "with_test"]
