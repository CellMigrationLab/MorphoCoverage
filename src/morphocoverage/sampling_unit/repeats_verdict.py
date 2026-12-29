"""Whether a difference is reproducible across the biological repeats: the one rule, and the
table of every feature and condition with its verdict (private; the readings, the answers of the
report, the page's table and the figure legends).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._identity import identity_key
from .._too_few import not_run
from ..statistics import ALPHA
from ._few_observations import few_by_condition
from ._reading_cells import _cell_version, trusted_d
from .contrast_repeats import MIN_REPEATS, TREND_REPEATS, untested_reason

CONFIRMED = "reproducible across repeats"
CONSISTENT = "same direction in every repeat, not significant"
NOT_SIGNIFICANT = "not significant across repeats"
NOT_TESTED = "not tested across repeats"
# Enough repeats, but the paired test gives no p: every repeat's change is the same, so it has
# no variance to test with (#90). Not assessed, never "not significant".
NOT_ASSESSED = "not assessed across repeats"
MIXED = "no consistent direction"
# Significant on the repeats, but the randomization test makes the feature no candidate.
NO_CANDIDATE = "p ≤ 0.05, but not a candidate"
NO_CANDIDATE_WHY = (
    "the change is consistent across the repeats, but the screen does not tell it from the "
    "spread between the {units}"
)


def repeats_verdict(
    p: float, lower: int, higher: int, n: int, confirmed: bool | None = None
) -> str:
    """The verdict of one feature and condition over ``n`` repeats, ``lower`` and ``higher`` in so
    many of them: a direction that changes between repeats first, then reproducible (``confirmed``:
    both tests pass, from the discovery or ``reproducible``; ``p`` <= 0.05 alone without it).
    Enough repeats and no p is not assessed, never "not significant" (#90)."""
    if n not in (lower, higher):
        return MIXED
    if n < MIN_REPEATS:
        return NOT_TESTED
    if pd.isna(p):
        return NOT_ASSESSED
    if confirmed if confirmed is not None else p <= ALPHA:
        return CONFIRMED
    if p <= ALPHA:
        return NO_CANDIDATE
    return CONSISTENT if n >= TREND_REPEATS else NOT_SIGNIFICANT


def candidate(cells: Any, condition: Any) -> bool | None:
    """Whether the cell-level test makes one feature a candidate for ``condition``: p <= 0.05 in
    the version the readings trust most (``cells``: the contrast's table). ``None`` where it was
    not run, without a table or for too few values: the paired test then decides alone (#788). A
    test run without a p makes no candidate, as in the discovery (``_discovery_gate``)."""
    if cells is None or not len(cells) or condition in not_run(cells):
        return None
    mine = cells[cells["condition"] == condition]
    if mine.empty:
        return None
    _, d, p, *_ = _cell_version(mine.iloc[0])
    return bool(pd.notna(d) and p <= ALPHA)


def reproducible(p: float, cells: Any, condition: Any) -> bool:
    """``confirmed`` of one feature read from its contrast: both tests give p <= 0.05 (owner,
    28 December 2026), as ``feature_discovery`` decides it with several features."""
    return bool(p <= ALPHA) and candidate(cells, condition) is not False


def verdict_said(
    p: float, lower: int, higher: int, n: int, confirmed: bool | None = None, one: str = "cell"
) -> str:
    """``repeats_verdict`` in a table: with what a test needs, or why there is none, and the
    screen named for the observations, ``one`` (``patch-level``)."""
    if n < MIN_REPEATS:
        return f"not tested (needs {MIN_REPEATS} repeats)"
    verdict = repeats_verdict(p, lower, higher, n, confirmed)
    if verdict == NOT_ASSESSED:
        return f"{NOT_ASSESSED}: {untested_reason(n, np.nan)}"
    return f"{NO_CANDIDATE} of the {one}-level screen" if verdict == NO_CANDIDATE else verdict


def medians_differ(change: pd.Series, median_change: pd.Series) -> bool:
    """Whether the change of the median says more than the change: not with one value in each
    repeat (a blot), whose median is its mean."""
    same = np.isclose(change.astype(float), median_change.astype(float), equal_nan=True)
    return not same.all()


def _order(tests: pd.DataFrame, discovery: Any) -> pd.DataFrame:
    """Best-ranked features first, then the conditions in their order."""
    rank = {f: i for i, f in enumerate(discovery.ranking["feature"])} if discovery else {}
    conditions = {c: i for i, c in enumerate(dict.fromkeys(tests["condition"]))}
    keyed = tests.assign(
        _f=tests["feature"].map(rank).fillna(len(rank)), _c=tests["condition"].map(conditions)
    )
    return keyed.sort_values(["_f", "_c"], kind="stable").drop(columns=["_f", "_c"])


def across_frame(discovery: Any, contrast: Any, readout: str, one: str = "cell") -> pd.DataFrame:
    """The table across repeats, one row per feature and condition of the ``discovery`` (without
    one, the ``readout``'s conditions, from its ``contrast``), ``one`` naming an observation:
    the direction in the repeats, the change, the mean and range of the per-repeat d, p,
    normalised and raw, the verdict; empty without a test across repeats. The figure legends
    read their numbers from it."""
    if discovery is not None and len(discovery.tests):
        frame = _tests_frame(discovery)
    elif contrast is not None and len(contrast.repeats):
        frame = _repeats_frame(contrast, readout)
    else:
        return pd.DataFrame()
    frame["verdict"] = [
        verdict_said(r.p, r.lower, r.higher, r.repeats, getattr(r, "confirmed", None), one)
        for r in frame.itertuples()
    ]
    return frame


def _tests_frame(discovery: Any) -> pd.DataFrame:
    """The table's rows from the feature discovery: every feature and condition."""
    tests = _order(discovery.tests, discovery)
    return pd.DataFrame(
        {
            "feature": tests["feature"],
            **({"table": tests["table"]} if "table" in tests else {}),  # owner, 2026-10-06
            "condition": tests["condition"],
            "control": tests["control_condition"],
            "repeats": tests["repeats"],
            "lower": tests["lower"],
            "higher": tests["higher"],
            "values": tests["paired_values"],
            "change": tests["change"],
            "median_change": tests["median_change"],
            "p": tests["p_paired"],
            "p_raw": tests["p_paired_raw"],
            "confirmed": tests["confirmed"].fillna(False).astype(bool),
            "d": tests["d"],
            "few_repeats": tests["few_repeats"],
            "d_per_repeat_mean": tests["d_repeat_mean"],
            "d_per_repeat_min": tests["d_repeat_min"],
            "d_per_repeat_max": tests["d_repeat_max"],
            "repeat_observations_min": tests["repeat_observations_min"],
            "repeat_observations_max": tests["repeat_observations_max"],
            "repeat_contrasts": tests["repeat_contrasts"],
            "ci_low": tests["ci_low"],
            "ci_high": tests["ci_high"],
        }
    )


def _repeats_frame(contrast: Any, readout: str) -> pd.DataFrame:
    """The table's rows of the readout alone (one feature), from its contrast."""
    rep = contrast.repeats
    size = trusted_d(contrast)
    few = few_by_condition(contrast)
    # One mask for the values, the change and p: normalised on the feature's log scale.
    normalised = rep["fold_change"].notna()
    p = rep["p_paired_t_normalised"].where(normalised, rep["p_paired_t"])
    both, cells = zip(p, rep["condition"], strict=True), getattr(contrast, "cells", None)
    return pd.DataFrame(
        {
            "feature": readout,
            "condition": rep["condition"],
            "control": rep["control_condition"],
            "repeats": rep["repeats"],
            "lower": rep["lower"],
            "higher": rep["higher"],
            "values": np.where(normalised, "normalised", "raw"),
            "change": rep["fold_change"].where(normalised, rep["mean_difference"]),
            "p": p,
            "p_raw": rep["p_paired_t"],
            "d": rep["condition"].map(size),
            "few_repeats": [few.get(identity_key(c), "") for c in rep["condition"]],
            "confirmed": [reproducible(value, cells, name) for value, name in both],
            "d_per_repeat_mean": rep["d_mean"],
            "d_per_repeat_min": rep["d_min"],
            "d_per_repeat_max": rep["d_max"],
            "repeat_contrasts": rep["repeat_contrasts"],
            "ci_low": rep["ci_low"],
            "ci_high": rep["ci_high"],
        }
    )
