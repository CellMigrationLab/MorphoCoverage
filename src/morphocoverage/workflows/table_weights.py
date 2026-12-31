"""Other weights of the feature tables in "Combined": the best ones for these data (owner, 31
December 2026).

``try_table_weights`` takes the tables as ``report`` does and scores a grid of shares for them (a
table's share of the combined space, ``_table_weights``), the present rule and each table alone
always among them. The score is ``both`` of ``score_parameter_trial`` (is each condition like
itself, and are the conditions different from each other), its mean over every two conditions, on
all the repeats and on the values as measured: for the present weights, the score of "Combined" in
the report. The highest is the best, and of equal ones the closest to the present rule. A
description of these data: nothing is tested, and the report's weights never change.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise
from math import comb
from typing import Any

import numpy as np
import pandas as pd

from .._checks import is_number
from .._field_identity import with_field_identity
from .._frozen import owned
from .._single_levels import single_levels
from .._wording import count, listing, percent
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit._text_bank import section
from ..sampling_unit._trial_methods import ALL, MIN_FIELDS
from ..sampling_unit.trial_score import (
    SCORED,
    TrialScore,
    TrialScoreOptions,
    score_parameter_trial,
)
from ._feature_space import attached, space, space_weights
from ._method_scores import SHARED_REPEATS, same_fields, shared_pairs
from ._missing_features import read_together
from ._pairing import paired_inputs
from ._sampling_unit import with_sampling_unit
from ._shared import check_workflow_inputs
from .setup import Setup

TEXT = section("states").weights

PRESENT, ALONE = "present", "{} alone"
# The grid: the finest equal steps (at most tenths) with no more than this many sets of shares.
MOST_TRIED, FINEST = 21, 10
FIRST = 5  # the sets of shares that ``summary()`` names
Shares = dict[str, float]


@owned("table", "shares", "present", "settings")
@dataclass(frozen=True)
class TableWeights:
    """``table``: every set of shares tried, the best first: ``weights`` (``present``, a table
    ``alone``, else empty), the share of each table, the two parts of the score (``itself``, each
    condition like itself; ``apart``, the conditions different from each other) and the ``score``;
    ``shares``: the best (empty when nothing can be scored); ``present``: the report's own;
    ``settings``."""

    table: pd.DataFrame
    shares: Shares
    present: Shares
    settings: dict[str, Any]

    def summary(self) -> str:
        """What was found, in plain sentences."""
        return self.settings["said"]


def _normed(shares: Mapping[str, float], names: Sequence[str]) -> Shares:
    """The shares of every table, summing to 1; refused when they are not shares of these tables."""
    if unknown := [name for name in shares if name not in names]:
        raise ValueError(f"shares name tables that were not given: {listing(unknown)}")
    bad = [n for n, s in shares.items() if not (is_number(s) and np.isfinite(s) and s >= 0)]
    if bad or not (total := sum(shares.values())) > 0:
        raise ValueError("shares must be finite numbers of at least 0, one of them above 0")
    return {name: float(shares.get(name, 0.0)) / total for name in names}


def _grid(names: Sequence[str]) -> list[Shares]:
    """Every way to divide the space between the tables in equal steps (``MOST_TRIED``)."""
    n = len(names)
    fine = [s for s in range(1, FINEST + 1) if comb(s + n - 1, n - 1) <= MOST_TRIED]
    steps = max(fine, default=1)
    found = []
    for bars in combinations(range(steps + n - 1), n - 1):
        edges = (-1, *bars, steps + n - 1)
        parts = [b - a - 1 for a, b in pairwise(edges)]
        found.append({name: part / steps for name, part in zip(names, parts, strict=True)})
    return found


def _tried(present: Shares, shares: Sequence[Mapping[str, float]] | None) -> list[Shares]:
    """The sets of shares to score, each once, the closest to the present ones first."""
    names = list(present)
    others = _grid(names) if shares is None else [_normed(s, names) for s in shares]
    others += [_normed({name: 1.0}, names) for name in names]
    once = {tuple(np.round(list(s.values()), 9)): s for s in (*others, present)}
    return sorted(once.values(), key=lambda s: sum((s[n] - present[n]) ** 2 for n in names))


def _row(shares: Shares, present: Shares, found: TrialScore) -> dict[str, Any]:
    """The row of ``TableWeights.table`` of one set of shares: each part of the score as the report
    reads it, the median of a condition's (or a pair's) repeats, then the mean."""
    alone = [ALONE.format(name) for name, share in shares.items() if share == 1]
    name = PRESENT if shares == present else "".join(alone)
    medians = found.repeats.groupby(["condition", "reference"])["value"].median()
    own = medians.index.get_level_values("reference") == ALL
    parts = {"itself": medians[own].mean(), "apart": medians[~own].mean()}
    return {"weights": name, **shares, **parts, "score": found.score}


def _said_shares(shares: Mapping[str, float]) -> str:
    return listing([f"{name} {percent(share)}" for name, share in shares.items()], len(shares))


def _said(table: pd.DataFrame, present: Shares, unpaired: list, lost: int) -> str:
    """The result in plain sentences."""
    names = list(present)
    said = [_said_shares(row) for row in table[names].to_dict("records")]
    score = [
        "without a score" if np.isnan(value) else f"{round(value, 2) + 0.0:.2f}"
        for value in table["score"]
    ]
    at = {name: i for i, name in enumerate(table["weights"]) if name}
    alone = [f"{name} {score[at[ALONE.format(name)]]}" for name in names]
    unused = [name for name in names if table[name].iloc[0] == 0]
    first = [f"{shares} ({value})" for shares, value in zip(said[:FIRST], score, strict=False)]
    now = at[PRESENT]
    lines = [TEXT["best"].format(shares=said[0], score=score[0])]
    if unused:
        lines.append(TEXT["unused"].format(tables=listing(unused, len(unused))))
    lines += [
        TEXT["present"].format(shares=said[now], score=score[now]) if now else TEXT["same"],
        TEXT["alone"].format(scores=listing(alone, len(alone))),
        TEXT["first"].format(n=len(first), sets="; ".join(first)),
    ]
    if lost:
        lines.append(TEXT["fields left out"].format(fields=count(lost, "field")))
    if unpaired:
        pairs = listing([f"{a} and {b}" for a, b in unpaired])
        lines.append(TEXT["unpaired"].format(repeats=SHARED_REPEATS, pairs=pairs))
    return "\n".join([*lines, TEXT["kept"]])


def try_table_weights(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    setup: Setup,
    *,
    feature_tables: Mapping[str, Any] | None = None,
    shares: Sequence[Mapping[str, float]] | None = None,
) -> TableWeights:
    """The weights of the feature tables in "Combined" with the highest score on these data, beside
    every other set tried (see the module). The tables and ``feature_tables`` are those of
    ``report``; ``shares`` gives the sets of shares to try, each ``{table: share}``, in the place of
    the grid. Needs two feature tables (``ValueError``) and two conditions that share 2 repeats;
    without them ``summary()`` says so. The report's own weights never change."""
    objects, fovs, *_ = with_sampling_unit(objects, fovs, setup)
    objects, fovs, given, setup, *_ = paired_inputs(
        objects, fovs, setup, feature_tables, strict=True
    )
    check_workflow_inputs(objects, fovs, setup, tables_given=feature_tables, check=False)
    objects, setup, _ = attached(objects, fovs, setup, given)
    objects, fovs, _ = single_levels(objects, fovs, setup)
    setup = read_together(setup)
    columns, blocks = space(setup)
    # Without named features their table is empty: it has no share.
    blocks = blocks and blocks.placed({c: c for c in columns})
    if blocks is None or len(blocks) < 2:
        raise ValueError("there is one feature table: weights are of two or more (feature_tables=)")
    objects = with_field_identity(objects, fovs, setup.fov_col, setup.group_cols)
    present = _normed({name: 1.0 / n for name, n in blocks.sharing().items()}, list(blocks))
    tried = _tried(present, shares)
    settings = {"score": "both", "tried": len(tried)}

    def nothing(said: str) -> TableWeights:
        empty = pd.DataFrame(columns=["weights", *present, "itself", "apart", "score"])
        return TableWeights(empty, {}, present, {**settings, "said": said})

    few = TEXT["too few"].format(repeats=SHARED_REPEATS, fields=MIN_FIELDS)
    if not {CONDITION_COLUMN, REPEAT_COLUMN} <= set(fovs):
        return nothing(few)
    kept, fields = same_fields(objects, fovs, setup, {"": (columns, blocks)})
    pairs, lost = shared_pairs(fields, SHARED_REPEATS), len(fovs) - len(fields)
    settings |= {"fields_left_out": lost, "pairs": pairs}
    if not pairs:
        return nothing(few)
    options = TrialScoreOptions(aggregate="mean", random_state=setup.random_state, **setup.common)
    same = {"features": columns, "method": "both", "pairs": pairs, "options": options}
    rows = []
    for one in tried:
        weights = space_weights(kept, fields, setup, columns, blocks.weighted(one))
        found = score_parameter_trial(kept, fields, weights=weights, **same)
        if one == present and found.status != SCORED:
            return nothing(TEXT["no score"].format(reason=found.reason))
        rows.append(_row(one, present, found))
    table = pd.DataFrame(rows).sort_values(
        "score", ascending=False, kind="stable", key=lambda s: s.round(12), ignore_index=True
    )
    every = combinations(pd.unique(fields[CONDITION_COLUMN]), 2)
    settings["said"] = _said(table, present, [pair for pair in every if pair not in pairs], lost)
    best = {name: float(table[name].iloc[0]) for name in present}
    return TableWeights(table, best, present, settings)


__all__ = ["TableWeights", "try_table_weights"]
