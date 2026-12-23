"""The cell-level gate of ``feature_discovery`` (module ``discovery``) corrected: the tests at
p <= alpha rerun with the shuffles their family needs (``contrast_cells.refined``), then
Benjamini-Hochberg within each sub-experiment (``_experiments``), the candidates and the
confirmed features, near-identical features and the screen-wide q.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .._seeds import group_rng
from .._statistics_roles import (
    EVIDENCE_COLUMN,
    EVIDENCE_NOTE_COLUMN,
    evidence_level,
    evidence_note,
)
from .._too_few import TOO_FEW
from ._discovery_tests import near_identical
from ._experiments import corrected, declared, experiments, screen_wide
from ._null_counts import UNRESOLVED, for_correction
from ._refine import Retest, refined
from .contrast_repeats import MIN_REPEATS


def _gated(
    tests: pd.DataFrame,
    held: Mapping[Any, Any],
    retests: Mapping[Any, Retest],
    families: Mapping[Any, Any] | None,
    random_state: int,
    alpha: float,
    workers: int,
) -> pd.DataFrame:
    """``tests`` (one row per feature and condition) with each condition's sub-experiment,
    the gate's p refined and every q, ``passes``, ``confirmed``, ``near_identical`` and
    ``family_sd``; ``held``: the repeats each condition is compared in."""
    tests["experiment"] = tests["condition"].map(declared(experiments(held), families))
    # An unresolved test stays in its family as one that rejects nothing, without a q: one
    # family mask for the shuffles the others are rerun with and for the correction.
    status = tests["status"] if "status" in tests else pd.Series("", index=tests.index)
    unresolved = (status == UNRESOLVED).to_numpy(dtype=bool, copy=True)  # refined writes it
    # The tests at p <= alpha rerun with the shuffles their family needs (contrast_cells).
    before = unresolved.copy()
    tests["p_cells"], tests["permutations"] = refined(
        tests["p_cells"],
        tests["experiment"],
        tests["permutations"],
        retests,
        lambda index: group_rng(
            random_state,
            {
                "feature": tests.at[index, "feature"],
                "condition": tests.at[index, "condition"],
                "test": "refined",
            },
        ),
        alpha,
        n_jobs=workers,
        unresolved=unresolved,
    )
    # A test the rerun left unresolved (refined sets its flag) is marked so before the
    # correction (review of #681).
    tests.loc[unresolved & ~before, "status"] = UNRESOLVED
    # Corrected over every feature and condition of a sub-experiment (_experiments).
    q_cells = corrected(
        pd.Series(for_correction(tests["p_cells"], unresolved), index=tests.index),
        tests["experiment"],
    )
    tests["q_cells"] = np.where(unresolved, np.nan, q_cells)
    tests["q_paired"] = corrected(tests["p_paired"], tests["experiment"])
    tests["q_paired_raw"] = corrected(tests["p_paired_raw"], tests["experiment"])
    tests["passes"] = (tests["q_cells"] <= alpha).fillna(False) & tests["d"].notna()
    # A test not run for too few values holds no feature back: the paired one decides (#788).
    not_run = status == TOO_FEW
    reproducible = (tests["q_paired"] <= alpha).fillna(False)
    tests["confirmed"] = (tests["passes"] | not_run) & reproducible
    tests[EVIDENCE_COLUMN] = evidence_level(
        tests["passes"], tests["confirmed"], not_run, tests["repeats"] >= MIN_REPEATS
    )
    tests["near_identical"], tests["family_sd"] = near_identical(tests)
    tests[EVIDENCE_NOTE_COLUMN] = evidence_note(tests, MIN_REPEATS, not_run)
    tests["q_screen"] = screen_wide(
        tests["p_paired"], tests["control_condition"], tests["experiment"]
    )
    return tests
