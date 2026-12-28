"""The ranking of the features the conditions separate (private; ``discovery``).

The features reproducible across repeats come first (owner, 23 December 2026), so they are never
off the page: by |d|, then those without a d, where too few values left the screen not run, by
the p of the test across biological repeats (#788). Then the other candidates of the
cell-level screen, by |d|.

A row names one comparison and all its numbers are that comparison's: of a feature reproducible
in some condition, the strongest one that is, never a stronger difference of another condition
that was not reproducible. ``score``, its place, stays its largest |d| as a candidate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._statistics_roles import P_UNPAIRED
from .._too_few import TOO_FEW
from ._null_counts import counted_tests
from .ranking import EFFECT_CAP

RANKING_COLUMNS = [
    "feature",
    "score",
    "d",
    "condition",
    "p_cells",
    "p_paired",
    "change",
    "median_change",
    "ci_low",
    "ci_high",
    "repeat_contrasts",
    "repeats",
    "paired_values",
    "confirmed",
    "direction",
    "passing",
    "tests",
]


def ranked(ranking: pd.DataFrame) -> pd.Series:
    """The features a ranking ranks: those with a score (a candidate) and those reproducible
    without the cell-level test, not run for too few values."""
    return ranking["score"].notna() | ranking["confirmed"].astype(bool)


def none_screened(tests: pd.DataFrame) -> bool:
    """Whether too few values left the cell-level screen run for none of the ``tests``; those
    that could not be tested anyway (one value everywhere) do not count as run."""
    few = (tests["status"] == TOO_FEW).any()
    return bool(few) and not counted_tests(tests, "p_cells").any()


def _direction(best: pd.Series) -> str:
    """``3 of 4 lower``: the repeats on the side of d, or without one of most repeats."""
    lower = best["d"] < 0 if pd.notna(best["d"]) else best["lower"] > best["higher"]
    same = int(best["lower"] if lower else best["higher"])
    return f"{same} of {int(best['repeats'])} {'lower' if lower else 'higher'}"


def _best(passing: pd.DataFrame, alone: pd.DataFrame, across: str) -> pd.Series | None:
    """The comparison a feature's row names (the module): of the reproducible ones (``alone``)
    when there are any, else of the candidates (``passing``), the largest |d|; without the
    cell-level test, the smallest p across repeats. None without either."""
    shown = passing[passing["confirmed"]] if len(alone) else passing
    if len(shown):
        return shown.loc[shown["d"].abs().idxmax()]
    if len(alone):
        return alone.sort_values(across, kind="stable").iloc[0]
    return None


def rank_features(tests: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per feature, best first: the features reproducible across repeats, by the score
    of their largest passing contrast (the module), then, without the cell-level
    test, by the p of the test across repeats (Welch's under a declared unpaired
    design); then the other candidates, by their score, then the other features, by their
    largest |d|."""
    across = P_UNPAIRED if P_UNPAIRED in tests else "p_paired"
    rows = []
    for order, feature in enumerate(features):
        mine = tests[tests["feature"] == feature]
        passing = mine[mine["passes"]]
        row = {
            "feature": feature,
            "score": np.nan,
            "d": np.nan,
            "condition": None,
            "p_cells": np.nan,
            "p_paired": np.nan,
            "change": np.nan,
            "median_change": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "repeat_contrasts": "",
            "repeats": 0,
            "paired_values": "",
            "confirmed": False,
            "direction": "",
            "passing": len(passing),
            "tests": int(counted_tests(mine, "p_cells").sum()),
            "order": order,
            "p": np.nan,
            "size": mine["d"].abs().max(),
        }
        alone = mine[mine["confirmed"]]  # without a candidate: the paired test alone (#788)
        best = _best(passing, alone, across)
        if best is not None:
            if len(passing):
                row["score"] = min(float(passing["d"].abs().max()), EFFECT_CAP)
            else:
                row.update(p=float(best[across]))
            row.update(
                d=float(best["d"]),
                condition=best["condition"],
                p_cells=float(best["p_cells"]),
                p_paired=float(best["p_paired"]),
                change=float(best["change"]),
                median_change=float(best["median_change"]),
                ci_low=float(best["ci_low"]),
                ci_high=float(best["ci_high"]),
                repeat_contrasts=best["repeat_contrasts"],
                repeats=int(best["repeats"]),
                paired_values=best["paired_values"],
                confirmed=bool(len(alone)),
                direction=_direction(best),
            )
        rows.append(row)
    ranking = pd.DataFrame(rows, columns=[*RANKING_COLUMNS, "p", "size", "order"])
    ranking = ranking.sort_values(
        ["confirmed", "score", "p", "size", "order"],
        ascending=[False, False, True, False, True],
        na_position="last",
    )
    return ranking.drop(columns=["p", "size", "order"]).reset_index(drop=True)
