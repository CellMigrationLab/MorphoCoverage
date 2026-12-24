"""Were the imaged fields a fair choice of the positions that could have been imaged?

Question P9 of ``docs/advanced/optimise/optimise.md``. The FOV table lists the fields that were
imaged; nothing in it says what was left out. ``sampling_frame`` reads a second table, one row
per **candidate** position (from an overview or a plan of the stage), and compares the two.

Four states are kept apart: a *candidate* (a row), an *eligible* one (``eligible`` true: it could
have been imaged), a *selected* one (``selected`` true: it was meant to be) and an *acquired* one
(its key is in the FOV table). A technical exclusion (``eligible``, with its
``exclusion_reason``) is not a preference: only a choice among the eligible positions is.

How the positions were chosen is declared (``selection``), never guessed:

- ``"random"``: at random among the eligible positions; ``"systematic"``: a grid or a spread-out
  order fixed before looking at the cells, and not in step with a pattern of the sample;
  ``"probability"``: at random with the chances in ``selection_chance``; ``"ranked"``: by a score,
  density or appearance; ``"by_eye"``.

Per analysis group the ``verdict`` is ``"supported"`` (every eligible position was imaged, or the
declared choice does not look at the cells), ``"preferential"`` (ranked, by eye, or with unequal
chances: means and shares of the imaged fields describe the choice as well as the sample) or
``"unknown"``: no choice declared, nothing eligible or nothing imaged, a field imaged that was not
eligible, or a position excluded without a reason. Without the column ``eligible`` nothing says
that the table lists more than the fields imaged, so imaging every listed position is not enough.
It is not a score of quality, and no result is corrected.

Beside it, two descriptions, with the same of ``N_RANDOM`` random choices of as many eligible
positions: how far a position is from the nearest imaged field (``stage_cols``), and for each of
``score_cols`` how often an imaged field scores above one that was not imaged (50% on average when
the score played no part). They are numbers to read, not tests: no cut-off is applied, and they
never change the verdict. Only the positions and the scores of the candidate table are read; what
the fields left out would have shown cannot be known from it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .._acquisition import ACQUISITION, fields_identity
from .._checks import check_seed
from .._frozen import owned
from .._identity import identity_key, row_keys
from .._seeds import group_rng
from .._stage_coordinates import stage_matrix, stage_names
from ..distances import random_choices, share_above
from ..metadata import (
    column_names,
    drop_empty_optional_columns,
    resolve_fov_col,
    resolve_group_cols,
    resolve_identity_cols,
)
from ..statistics import monte_carlo_p
from .sampling_frame_text import frame_summary

FAIR = ("random", "systematic", "probability")
PREFERENTIAL = ("ranked", "by_eye")
SELECTIONS = (*FAIR, *PREFERENTIAL)
ELIGIBLE, REASON, SELECTED = "eligible", "exclusion_reason", "selected"
CHANCE = "selection_chance"
N_RANDOM = 999


@owned("table", "scores", "settings")
@dataclass(frozen=True)
class SamplingFrame:
    """What was imaged beside what could have been (``sampling_frame``).

    ``table`` has a row per analysis group: ``candidates``, ``eligible``, ``selected`` (``None``
    when the column is absent), ``acquired``, ``acquired_not_eligible``, ``selected_not_acquired``,
    ``excluded_without_reason``, ``verdict``, ``why``, and with stage columns ``distance`` (the
    median distance from an eligible position to the nearest imaged field), ``random_distance``
    (the median of the same over random choices) and ``as_far`` (the share of random choices
    that leave positions at least as far). ``scores`` has a row per group and score:
    ``imaged_higher`` (how often an imaged field scores above one left out) and ``as_uneven``
    (the share of random choices at least as far from one half); a score ``empty`` at some eligible
    positions of a group has their number, and is not compared there. ``settings`` holds the
    declared selection, the columns and ``missing``: what the candidate table does not say.
    """

    table: pd.DataFrame
    scores: pd.DataFrame
    group_cols: tuple[str, ...]
    settings: dict[str, Any] = field(default_factory=dict)

    def summary(self, detail: str = "short") -> str:
        """The answer in sentences, the groups together (``"short"``) or in a table
        (``"full"``); see ``sampling_frame_text``."""
        return frame_summary(self, detail)


def _flags(table: pd.DataFrame, column: str, absent: bool | None) -> np.ndarray | None:
    """A yes/no column as booleans (0 and 1 accepted); ``absent`` for each row without it."""
    if column not in table.columns:
        return None if absent is None else np.full(len(table), absent)
    values = table[column]
    if values.isna().any():
        raise ValueError(f"column {column!r} of the candidate table is empty in some rows")
    if not values.isin([True, False]).all():
        raise ValueError(f"column {column!r} of the candidate table must hold true or false")
    return values.astype(bool).to_numpy()


def _keyed(
    candidates: pd.DataFrame, fovs: pd.DataFrame, fov_col: str | None, group_cols: Any
) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
    """The group columns, the key of a position, and which candidates were acquired."""
    fov_col = resolve_fov_col(fovs, None, fov_col)
    groups = resolve_group_cols(fovs, None, group_cols)
    key = (*resolve_identity_cols(fovs, None, groups, fov_col), fov_col)
    for name, table in (("candidate table", candidates), ("FOV table", fovs)):
        absent = [c for c in key if c not in table.columns]
        if absent:
            raise ValueError(f"the {name} has no column {absent[0]!r}, which identifies a position")
        if table[list(key)].isna().any(axis=None):
            raise ValueError(f"the {name} has a position without a value in {list(key)}")
        if table.duplicated(list(key)).any():
            raise ValueError(f"the {name} lists a position twice (columns {list(key)})")
    acquired, offered = set(row_keys(fovs, key)), row_keys(candidates, key)
    strangers = len(acquired.difference(offered))
    if strangers:
        raise ValueError(
            f"{strangers} of {len(acquired)} imaged fields are not in the candidate table: list "
            f"every position that could have been imaged, with the same names in {list(key)}"
        )
    return groups, key, np.array([k in acquired for k in offered])


def _probabilities(table: pd.DataFrame, eligible: np.ndarray) -> np.ndarray:
    """The chance of each eligible position; refused when one is absent or impossible."""
    if CHANCE not in table.columns:
        raise ValueError(f'selection="probability" needs a column {CHANCE!r}')
    values = pd.to_numeric(table[CHANCE], errors="coerce").to_numpy(dtype=float)
    if not ((values[eligible] > 0) & (values[eligible] <= 1)).all():
        raise ValueError(f"{CHANCE!r} must be above 0 and at most 1 for eligible positions")
    return values


@dataclass(frozen=True)
class _Positions:
    """The candidate positions, read and checked: one entry per row in every array."""

    keys: list
    eligible: np.ndarray
    acquired: np.ndarray
    selected: np.ndarray | None
    unexplained: np.ndarray
    chances: np.ndarray | None
    xy: np.ndarray | None
    scores: dict[str, np.ndarray]


def _verdict(
    selection: str | None, found: _Positions, at: np.ndarray, eligible_known: bool
) -> tuple[str, str]:
    """The verdict of the group at the rows ``at``, and its reason (see the module)."""
    eligible, acquired = found.eligible[at], found.acquired[at]
    if not eligible.any():
        return "unknown", "no position was eligible"
    if not acquired.any():
        return "unknown", "no field was imaged"
    complete = bool(acquired[eligible].all())
    if selection in PREFERENTIAL and not complete:
        how = "by a ranking" if selection == "ranked" else "by eye"
        return "preferential", f"the positions were chosen {how}"
    if found.chances is not None and not complete and np.ptp(found.chances[at][eligible]) > 1e-9:
        return "preferential", "the positions had unequal chances to be chosen"
    if (acquired & ~eligible).any():
        return "unknown", "fields that were not eligible were imaged"
    if found.unexplained[at].any():
        return "unknown", "some positions were excluded without a reason"
    if complete:
        if eligible_known:
            return "supported", "every eligible position was imaged"
        return "unknown", "all listed positions were imaged, and nothing says they are all"
    if selection not in FAIR:
        return "unknown", "how the positions were chosen is not declared"
    return "supported", {
        "random": "the positions were chosen at random",
        "systematic": "the positions were fixed before looking at the cells, which is fair when "
        "they are not in step with a pattern of the sample",
        "probability": "every eligible position had the same chance",
    }[selection]


def _against_random(
    xy: np.ndarray | None, scores: dict[str, np.ndarray], imaged: np.ndarray, rng: Any
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """The distances and the scores of the ``imaged`` among the eligible positions, each beside
    the same of random choices of as many."""
    n, k = len(imaged), int(imaged.sum())
    if not 0 < k < n:
        return {}, []
    draws = random_choices(n, k, N_RANDOM, rng)
    found, rows = {}, []
    if xy is not None:
        apart = cdist(xy, xy)
        far = np.array([np.median(apart[:, d].min(axis=1)) for d in draws])
        own = float(np.median(apart[:, imaged].min(axis=1)))
        found = {
            "distance": own,
            "random_distance": float(np.median(far)),
            "as_far": monte_carlo_p(int((far >= own - 1e-12).sum()), N_RANDOM),
        }
    for name, values in scores.items():
        if np.isnan(values).any():
            unread = {"imaged_higher": np.nan, "as_uneven": np.nan}
            rows.append({"score": name, **unread, "empty": int(np.isnan(values).sum())})
            continue
        own, others = share_above(values, imaged[None])[0], share_above(values, draws)
        uneven = int((np.abs(others - 0.5) >= abs(own - 0.5) - 1e-12).sum())
        as_uneven = monte_carlo_p(uneven, N_RANDOM)
        shares = {"imaged_higher": float(own), "as_uneven": as_uneven}
        rows.append({"score": name, **shares, "empty": 0})
    return found, rows


def _score_values(table: pd.DataFrame, score_cols: Sequence[str]) -> dict[str, np.ndarray]:
    absent = [c for c in score_cols if c not in table.columns]
    if absent:
        raise ValueError(f"the candidate table has no score column {absent[0]!r}")
    text = [c for c in score_cols if not pd.api.types.is_numeric_dtype(table[c])]
    if text:
        raise TypeError(f"score column {text[0]!r} must hold numbers")
    return {c: table[c].to_numpy(dtype=float, na_value=np.nan) for c in score_cols}


def _missing(table: pd.DataFrame, selection: str | None, stage: bool, reasons: int) -> list[str]:
    """What the candidate table does not say, in words."""
    checks = (
        (selection is None, "how the positions were chosen (`selection`)"),
        (ELIGIBLE not in table.columns, f"which positions could be imaged (column `{ELIGIBLE}`)"),
        (reasons > 0, f"why some positions were excluded (column `{REASON}`)"),
        (SELECTED not in table.columns, f"which positions were chosen (column `{SELECTED}`)"),
        (not stage, "where the positions are (`stage_cols`)"),
    )
    return [words for absent, words in checks if absent]


def _read(
    table: pd.DataFrame,
    key: Sequence[str],
    acquired: np.ndarray,
    selection: str | None,
    stage: tuple[str, str] | None,
    score_cols: Sequence[str],
) -> _Positions:
    """The columns of the candidate table that say something about its positions."""
    eligible = _flags(table, ELIGIBLE, True)
    explained = table[REASON].notna().to_numpy() if REASON in table else np.zeros(len(table), bool)
    return _Positions(
        keys=row_keys(table, key),
        eligible=eligible,
        acquired=acquired,
        selected=_flags(table, SELECTED, None),
        unexplained=~eligible & ~explained,
        chances=_probabilities(table, eligible) if selection == "probability" else None,
        xy=None if stage is None else stage_matrix(table, stage),
        scores=_score_values(table, score_cols),
    )


def _group_row(
    all_: _Positions,
    at: np.ndarray,
    selection: str | None,
    eligible_known: bool,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The row of ``SamplingFrame.table`` and the rows of ``scores`` of the positions ``at``."""
    eligible, acquired = all_.eligible[at], all_.acquired[at]
    verdict, why = _verdict(selection, all_, at, eligible_known)
    # In the order of their names, so that no random choice depends on the order of the rows.
    order = np.array(sorted(at[eligible], key=lambda i: all_.keys[i]), dtype=int)
    xy = None if all_.xy is None else all_.xy[order]
    scores = {name: values[order] for name, values in all_.scores.items()}
    distances, score_rows = _against_random(xy, scores, all_.acquired[order], rng)
    selected = None if all_.selected is None else all_.selected[at]
    row = {
        "candidates": len(at),
        "eligible": int(eligible.sum()),
        "selected": None if selected is None else int(selected.sum()),
        "acquired": int(acquired.sum()),
        "acquired_not_eligible": int((acquired & ~eligible).sum()),
        "selected_not_acquired": None if selected is None else int((selected & ~acquired).sum()),
        "excluded_without_reason": int(all_.unexplained[at].sum()),
        "verdict": verdict,
        "why": why,
        **distances,
    }
    return row, score_rows


def _group_order(label: Any) -> list:
    """Where a group comes in the table: by its typed values, never by the order of the rows."""
    return [identity_key(value) for value in (label if isinstance(label, tuple) else (label,))]


def sampling_frame(
    candidates: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    selection: str | None = None,
    score_cols: Sequence[str] = (),
    stage_cols: tuple[str, str] | None = None,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    random_state: int = 0,
) -> SamplingFrame:
    """Compare the fields imaged (``fovs``) with every position that could have been
    (``candidates``, one row each, with the same identity columns); see the module.

    ``candidates`` may hold ``eligible``, ``exclusion_reason``, ``selected`` and
    ``selection_chance``. Every imaged field must be in it. A
    group without an imaged field is kept, with 0 acquired.
    """
    if selection is not None and selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}, or None when it is not known")
    check_seed(random_state)
    names = column_names(score_cols, "score_cols") or ()
    stage = None if stage_cols is None else stage_names(stage_cols)
    fovs, _ = drop_empty_optional_columns(fovs, None, ())
    candidates = candidates.reset_index(drop=True)
    groups, key, acquired = _keyed(candidates, fovs, fov_col, group_cols)
    found = _read(candidates, key, acquired, selection, stage, names)
    parts = {(): np.arange(len(candidates))}
    if groups:
        parts = candidates.groupby(list(groups), sort=False).indices
    known = ELIGIBLE in candidates.columns
    rows, score_rows = [], []
    for label in sorted(parts, key=_group_order):
        at = parts[label]
        group = dict(zip(groups, label if isinstance(label, tuple) else (label,), strict=True))
        row, scored = _group_row(found, at, selection, known, group_rng(random_state, group))
        rows.append({**group, **row})
        score_rows += [{**group, **score} for score in scored]
    reasons = int(found.unexplained.sum())
    settings = {
        ACQUISITION: fields_identity(fovs, key),
        "selection": selection,
        "score_cols": tuple(names),
        "stage_cols": stage,
        "position": key,
        "n_random": N_RANDOM,
        "random_state": random_state,
        "missing": _missing(candidates, selection, stage is not None, reasons),
    }
    return SamplingFrame(pd.DataFrame(rows), pd.DataFrame(score_rows), groups, settings)
