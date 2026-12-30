"""Other weights of the feature tables in "Combined", tried and judged (owner, 30 December 2026).

``try_table_weights`` takes the tables as ``report`` does and tries a grid of shares for them (a
table's share of the combined space, ``_table_weights``), the present rule always among them. The
score is ``both`` of ``score_parameter_trial`` (is each condition like itself, and are the
conditions different from each other), its mean over every two conditions, on the values as
measured.

- **Chosen** on all the repeats but one: the tables without that repeat are weighted and scored,
  and the shares with the highest score are kept (equal scores: those closest to the present rule).
- **Judged** on the repeat left out: the neighbours searched in it, and the distance between its
  fields along the direction that the other repeats show. Its conditions never enter a choice; its
  values do enter the scale of the columns, as in the report.
- Each repeat is left out in turn, beside the present rule and each table alone.

The score of the chosen shares on the repeats that chose them is the best of many, so too high: it
is not in the result. The shares chosen on all the repeats are given without a score, and the
report's weights never change. A description: nothing is tested.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise
from math import comb
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._checks import is_number
from .._field_identity import with_field_identity
from .._frozen import owned
from .._single_levels import single_levels
from .._table_weights import Tables, mfa_weights
from .._wording import count, listing, percent
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit._text_bank import section
from ..sampling_unit._trial_methods import ALL, MIN_FIELDS, both_together
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.trial_score import (
    SCORED,
    Scoring,
    TrialScore,
    TrialScoreOptions,
    compared_trial,
    scored_trial,
)
from ._feature_space import attached, complete_z, space
from ._method_scores import held_repeats, same_fields, shared_pairs
from ._missing_features import read_together
from ._pairing import paired_inputs
from ._sampling_unit import with_sampling_unit
from ._shared import check_workflow_inputs
from .setup import Setup

TEXT = section("states").weights

CHOSEN, PRESENT, ALONE = "chosen", "present", "{} alone"
ALL_REPEATS = "none"  # the row of ``chosen`` with no repeat left out
# The grid: the finest equal steps (at most tenths) with no more than this many sets of shares.
MOST_TRIED, FINEST = 21, 10
Shares = dict[str, float]


@owned("table", "chosen", "shares", "present", "settings")
@dataclass(frozen=True)
class TableWeights:
    """``table``: the score on the repeats left out, their mean (``score``) then one column per
    repeat, for the ``chosen`` weights, the ``present`` ones and each table alone; ``chosen``: the
    shares chosen without each repeat, then with all of them (``left_out`` is ``none``); ``shares``:
    those of all the repeats (empty when nothing can be judged); ``present``: the report's own;
    ``settings``."""

    table: pd.DataFrame
    chosen: pd.DataFrame
    shares: Shares
    present: Shares
    settings: dict[str, Any]

    def summary(self) -> str:
        """What was found, in plain sentences."""
        return self.settings["said"]


class _Read(NamedTuple):
    """What every set of shares is scored on: the tables, the ``Setup``, the space's ``columns`` and
    ``blocks``, the ``pairs`` of conditions, and each field's and each observation's repeat."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    setup: Setup
    columns: list[str]
    blocks: Tables
    pairs: list[tuple[Any, Any]]

    def without(self, repeat: Any) -> _Read:
        """The same without one repeat."""
        objects, fovs = (t[t[REPEAT_COLUMN].ne(repeat)] for t in (self.objects, self.fovs))
        return self._replace(objects=objects, fovs=fovs)

    def scores(self, tried: Sequence[Shares]) -> list[TrialScore]:
        """The score ``both`` of the space with each of these shares; the tables are checked and
        put in order once."""
        z = complete_z(self.objects, self.fovs, self.setup, self.columns)
        options = TrialScoreOptions(
            aggregate="mean", random_state=self.setup.random_state, **self.setup.common
        )
        scoring = Scoring(self.columns, "both", pairs=self.pairs, options=options)
        found = compared_trial(self.objects, self.fovs, scoring)
        if isinstance(found, TrialScore):  # no score, with its reason
            return [found] * len(tried)
        weights = (mfa_weights(z, self.columns, self.blocks.weighted(s)) for s in tried)
        return [
            scored_trial(found._replace(trial=found.trial._replace(weights=w))) for w in weights
        ]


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
    """The sets of shares to choose from: the present ones first, then the closest to them, so a tie
    keeps the closest."""
    names = list(present)
    others = _grid(names) if shares is None else [_normed(s, names) for s in shares]

    def far(other: Shares) -> float:
        return sum((other[n] - present[n]) ** 2 for n in names)

    others = sorted(
        (o for o in others if not np.allclose(list(o.values()), list(present.values()))), key=far
    )
    return [present, *others]


def _best(scored: Sequence[TrialScore]) -> int:
    """The place of the highest score, the first of equal ones."""
    return int(np.nanargmax(np.round([found.score for found in scored], 12)))


def _in_repeat(found: TrialScore, repeat: Any) -> float:
    """The score ``both`` read in one repeat: from the two parts' values in it."""
    if found.status != SCORED:
        return np.nan
    values = found.repeats[found.repeats["repeat"].eq(repeat)].rename(columns={"value": "score"})
    own = values["reference"].eq(ALL)
    return float(both_together(values[own], values[~own])["score"].mean())


def _said_shares(shares: Mapping[str, float]) -> str:
    return listing([f"{name} {percent(share)}" for name, share in shares.items()], len(shares))


def _said(
    table: pd.DataFrame, chosen: pd.DataFrame, present: Shares, unpaired: list, lost: int
) -> str:
    """The result in plain sentences."""
    rows = table.set_index("weights")
    repeats = rows.drop(columns="score")
    higher = int((repeats.loc[CHOSEN].round(12) > repeats.loc[PRESENT].round(12)).sum())
    score = {name: f"{round(value, 2) + 0.0:.2f}" for name, value in rows["score"].items()}
    alone = [f"{name} {score[ALONE.format(name)]}" for name in present]
    folds, final = chosen.iloc[:-1][list(present)], chosen.iloc[-1][list(present)]
    moved = [n for n in present if folds[n].min() < folds[n].max()]
    ends = [f"{n} {percent(folds[n].min())} to {percent(folds[n].max())}" for n in moved]
    ranges = listing(ends, len(ends))
    lines = [
        TEXT["judged"].format(
            chosen=score[CHOSEN],
            present=score[PRESENT],
            repeats=repeats.shape[1],
            higher=higher,
        ),
        TEXT["alone"].format(scores=listing(alone, len(alone))),
        TEXT["suggested"].format(shares=_said_shares(final)),
        TEXT["differs"].format(ranges=ranges) if ranges else TEXT["same"],
    ]
    if lost:
        lines.append(TEXT["fields left out"].format(fields=count(lost, "field")))
    if unpaired:
        lines.append(TEXT["unpaired"].format(pairs=listing([f"{a} and {b}" for a, b in unpaired])))
    return " ".join([*lines, TEXT["kept"].format(shares=_said_shares(present))])


def _judged(
    read: _Read, repeats: list[Any], tried: list[Shares], whole: list[TrialScore]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``TableWeights.table`` and ``TableWeights.chosen``, from the scores of ``tried`` on every
    repeat (``whole``) and on every repeat but one."""
    names = list(tried[0])
    alone = [_normed({name: 1.0}, names) for name in names]
    # A table alone is most often in the grid: it is not scored twice.
    scored = whole if all(s in tried for s in alone) else read.scores(alone)
    of = tried if scored is whole else alone
    single = {ALONE.format(n): scored[of.index(s)] for n, s in zip(names, alone, strict=True)}
    kept = []
    for repeat in repeats:
        kept.append(_best(read.without(repeat).scores(tried)))
    kept.append(_best(whole))
    rows = {CHOSEN: [whole[i] for i in kept[:-1]], PRESENT: [whole[0]] * len(repeats)}
    rows |= {name: [found] * len(repeats) for name, found in single.items()}
    scores = pd.DataFrame(
        [[_in_repeat(f, r) for f, r in zip(held, repeats, strict=True)] for held in rows.values()],
        columns=repeats,
    )
    table = pd.concat(
        [pd.DataFrame({"weights": list(rows), "score": scores.mean(axis=1)}), scores], axis=1
    )
    chosen = pd.DataFrame([tried[i] for i in kept])
    chosen.insert(0, "left_out", [*repeats, ALL_REPEATS])
    return table, chosen


def try_table_weights(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    setup: Setup,
    *,
    feature_tables: Mapping[str, Any] | None = None,
    shares: Sequence[Mapping[str, float]] | None = None,
) -> TableWeights:
    """Other weights of the feature tables in "Combined", chosen on some biological repeats and
    judged on another (see the module). The tables and ``feature_tables`` are those of ``report``;
    ``shares`` gives the sets of shares to try, each ``{table: share}``, in the place of the grid.
    Needs two feature tables (``ValueError``); with fewer than 3 repeats to compare, nothing is
    judged and ``summary()`` says so. The report's own weights never change."""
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
        empty = pd.DataFrame(columns=["weights", "score"]), pd.DataFrame(columns=["left_out"])
        return TableWeights(*empty, {}, present, {**settings, "said": said})

    if not {CONDITION_COLUMN, REPEAT_COLUMN} <= set(fovs):
        return nothing(TEXT["too few"].format(held=0, fields=MIN_FIELDS))
    kept, fields = same_fields(objects, fovs, setup, {"": (columns, blocks)})
    held, pairs = held_repeats(fields), shared_pairs(fields, MIN_REPEATS)
    lost = len(fovs) - len(fields)
    settings |= {"fields_left_out": lost, "pairs": pairs}
    if not pairs:
        most = max((len(held[a] & held[b]) for a, b in combinations(held, 2)), default=0)
        return nothing(TEXT["too few"].format(held=most, fields=MIN_FIELDS))
    read = _Read(kept, fields, setup, columns, blocks, pairs)
    whole = read.scores(tried)
    if whole[0].status != SCORED:
        return nothing(TEXT["no score"].format(reason=whole[0].reason))
    shared = set().union(*(held[a] & held[b] for a, b in pairs))
    repeats = [r for r in pd.unique(fields[REPEAT_COLUMN]) if r in shared]
    table, chosen = _judged(read, repeats, tried, whole)
    unpaired = [pair for pair in combinations(held, 2) if pair not in pairs]
    settings["said"] = _said(table, chosen, present, unpaired, lost)
    final = {name: float(chosen[name].iloc[-1]) for name in present}
    return TableWeights(table, chosen, final, present, settings)


__all__ = ["TableWeights", "try_table_weights"]
