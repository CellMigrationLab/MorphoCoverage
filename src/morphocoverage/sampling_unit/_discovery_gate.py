"""The cell-level gate of ``feature_discovery`` (module ``discovery``): the candidates, the
confirmed features and the near-identical ones.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from .._statistics_roles import (
    EVIDENCE_COLUMN,
    EVIDENCE_NOTE_COLUMN,
    evidence_level,
    evidence_note,
)
from .._too_few import TOO_FEW
from ._discovery_tests import near_identical
from ._experiments import experiments
from .contrast_repeats import MIN_REPEATS


def _gated(tests: pd.DataFrame, held: Mapping[Any, Any], alpha: float) -> pd.DataFrame:
    """``tests`` (one row per feature and condition) with each condition's sub-experiment,
    ``passes``, ``confirmed``, and ``near_identical``; ``held``: the repeats each condition is
    compared in."""
    tests["experiment"] = tests["condition"].map(experiments(held))
    status = tests["status"] if "status" in tests else pd.Series("", index=tests.index)
    tests["passes"] = (tests["p_cells"] <= alpha).fillna(False) & tests["d"].notna()
    # A test not run for too few values holds no feature back: the paired one decides (#788).
    not_run = status == TOO_FEW
    reproducible = (tests["p_paired"] <= alpha).fillna(False)
    tests["confirmed"] = (tests["passes"] | not_run) & reproducible
    tests[EVIDENCE_COLUMN] = evidence_level(
        tests["passes"], tests["confirmed"], not_run, tests["repeats"] >= MIN_REPEATS
    )
    tests["near_identical"] = near_identical(tests)
    tests[EVIDENCE_NOTE_COLUMN] = evidence_note(tests, MIN_REPEATS, not_run)
    return tests
