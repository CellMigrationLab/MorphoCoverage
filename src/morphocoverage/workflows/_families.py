"""One set of numbers for the whole of "Do the conditions differ?" (private; owner, 2026-10-02,
after an audit of the tests behind the reading).

``feature_discovery`` and the readout's ``condition_contrast`` run the same comparison: the
same p for the paired t-test, but a cell-level p from other shuffles. ``shared_family`` gives
the readout's contrast the discovery's numbers for the tests they share, so a page never gives
two p-values to one comparison:

- across the biological repeats, the paired t-test on the repeat means, normalised (or raw
  when the discovery could not normalise) and raw: p;
- the cell-level screen, in the version both trust (``trusted_test``: balanced and
  normalised, balanced, normalised or as provided): d, p.

The other versions of the cell-level screen keep the contrast's own numbers
(``settings["family_features"]`` records the discovery's features).

The figures show the same numbers (``reported``).

With several controls the secondary rows of the contrast table run for every feature
(``shared_across``, owner 2026-10-05), in ``settings["across_features"]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from .._control import comparison_pairs
from .._identity import identity_key
from .._too_few import TOO_FEW
from ..plots_pairwise import NO_SPREAD
from ..sampling_unit._few_observations import few_by_condition
from ..sampling_unit._null_counts import UNRESOLVED
from ..sampling_unit._reading_cells import _cell_version
from ..sampling_unit.contrast_across import across_features
from ..sampling_unit.discovery import FeatureDiscovery

# The cell-level columns of condition_contrast, by (normalised, balanced).
_CELL_VERSIONS = {
    (True, True): "balanced_normalised",
    (False, True): "balanced",
    (True, False): "cells_normalised",
    (False, False): "cells",
}


def shared_family(contrast: Any, discovery: Any, readout: str) -> Any:
    """``contrast`` with the discovery's p (and the screen's d) for the readout (see the
    module); unchanged without a discovery test of the readout."""
    tests = getattr(discovery, "tests", None)
    if tests is None or not len(tests) or readout not in set(tests["feature"]):
        return contrast
    mine = tests[tests["feature"] == readout].set_index("condition")
    repeats = _shared_repeats(contrast.repeats.copy(), mine)
    cells = contrast.cells.copy() if contrast.cells is not None else None
    if cells is not None and len(cells):
        _shared_cells(cells, mine)
    features = int(tests["feature"].nunique())
    # A labelled state's share is tested with the features and counted apart (audit 8).
    share = discovery.settings.get("share")
    share = share if share in set(tests["feature"]) else None
    settings = {**contrast.settings, "family_features": features, "family_share": share}
    return replace(contrast, repeats=repeats, cells=cells, settings=settings)


def _shared_repeats(repeats: pd.DataFrame, mine: pd.DataFrame) -> pd.DataFrame:
    """The contrast's repeat rows (a copy, set in place) with the discovery's paired p
    of their condition."""
    for index, row in repeats.iterrows():
        if row["condition"] not in mine.index:
            continue
        test = mine.loc[row["condition"]]
        if pd.notna(test["p_paired"]):
            target = "_normalised" if test["paired_values"] == "normalised" else ""
            repeats.loc[index, f"p_paired_t{target}"] = test["p_paired"]
        if pd.notna(test.get("p_paired_raw")):
            repeats.loc[index, "p_paired_t"] = test["p_paired_raw"]
    return repeats


def _shared_cells(cells: pd.DataFrame, mine: pd.DataFrame) -> None:
    """The contrast's cell-level rows (a copy, set in place) with the discovery's d, p
    of their condition, in the columns of the version it tested."""
    for index, row in cells.iterrows():
        if row["condition"] not in mine.index:
            continue
        test = mine.loc[row["condition"]]
        unresolved = test.get("status") == UNRESOLVED
        if pd.isna(test["p_cells"]) and not unresolved:
            continue
        version = _CELL_VERSIONS[(bool(test["normalised"]), bool(test["balanced"]))]
        d, p = f"d_{version}", f"p_{version}"
        if p not in cells:
            continue
        cells.loc[index, [d, p]] = [test["d"], test["p_cells"]]
        if unresolved:
            # Unresolved in the discovery: no p here either, never the contrast's own (#681).
            cells.loc[index, p] = np.nan
        if "unresolved" in cells:
            # The shared test's status replaces the contrast's own for this version, in both
            # directions: flagged when unresolved, never flagged beside the shared finite p
            # (ChatGPT review bv, B1); the other versions' flags are left as they are.
            others = [c for c in cells.at[index, "unresolved"] if c != p]
            cells.at[index, "unresolved"] = [*others, p] if unresolved else others


def reported(
    ranking: Any, feature: str, control: Any = None
) -> dict[tuple[Any, Any], dict[str, Any]]:
    """The report's cell-level row of ``feature`` for each ``(condition, control)``, which the
    pairs under its figure show (``plots_pairwise``): the discovery's or, with one feature, the
    readout's ``contrast``; empty without either (the ranking over technical repeats has no
    cell-level test). ``control``: the one control as the table holds it (a dose 0, which the
    rows name ``"0"``)."""
    if isinstance(ranking, FeatureDiscovery):
        rows = ranking.tests[ranking.tests["feature"] == feature]
    elif getattr(ranking, "cells", None) is not None and ranking.settings["feature"] == feature:
        rows = readout_cells(ranking)
    else:
        return {}
    pairs = comparison_pairs(ranking.settings.get("comparisons") or [])
    return {
        pairs.get(
            row["condition"],
            (row["condition"], row["control_condition"] if control is None else control),
        ): {
            **row,
            "p": row["p_cells"],
        }
        for row in rows.to_dict("records")
    }


def _status(row: Mapping[str, Any], d: float, p: float) -> str:
    """The state of one readout's test, in the discovery's words."""
    if row["too_few_values"]:
        return TOO_FEW
    if pd.notna(p):
        return "ok"
    return UNRESOLVED if pd.notna(d) else NO_SPREAD


def readout_cells(contrast: Any) -> pd.DataFrame:
    """The cell-level rows of the readout alone (one feature), each in the version the readings
    trust, in the discovery's columns."""
    rows, few = [], few_by_condition(contrast)
    for row in contrast.cells.to_dict("records"):
        label, d, p, _, _ = _cell_version(row)
        balanced = label.startswith("balanced")
        # The balanced test draws as many from each repeat: its own counts.
        repeats = row["balanced_repeats"]
        sizes = {
            "observations": row["balanced_cells"] * repeats,
            "control_observations": row["balanced_control_cells"] * repeats,
        }
        rows.append(
            {
                "condition": row["condition"],
                "control_condition": row["control_condition"],
                **(sizes if balanced else {name: row[name] for name in sizes}),
                "d": d,
                "p_cells": p,
                "normalised": label.endswith("normalised"),
                "balanced": balanced,
                "few_repeats": few.get(identity_key(row["condition"]), ""),
                "status": _status(row, d, p),
            }
        )
    return pd.DataFrame(rows)


def shared_across(
    contrast: Any, objects: pd.DataFrame, fovs: pd.DataFrame, features: list[str], setup: Any
) -> Any:
    """``contrast`` with its secondary rows tested for every feature (see the module);
    unchanged without them."""
    table = contrast.settings.get("contrasts")
    if table is None or not len(contrast.across):
        return contrast
    every = across_features(
        objects,
        fovs,
        features=features,
        rows=table,
        random_state=setup.random_state,
        scales=setup.scales,
        **setup.common,
    )
    if every.empty:
        return contrast
    mine = every[every["feature"] == setup.readout].drop(columns="feature")
    across = mine.reset_index(drop=True) if len(mine) else contrast.across
    across.attrs = contrast.across.attrs
    settings = {**contrast.settings, "across_features": every.reset_index(drop=True)}
    return replace(contrast, across=across, settings=settings)
