"""Every pair of conditions for one feature, as the lab's Plot&Stats notebook shows them
under each plot: the effect size and the test, in one matrix.

- ``pairwise_contrasts``: for every pair of conditions, Cohen's d on the observations (the
  row's condition minus the column's: signed, so lower and higher read apart) and its
  randomization test, by the one rule of the report's tables (``contrast_cells.trusted_test``;
  owner, 28 December 2026: one comparison has one d and one p), on the repeats that imaged both,
  each divided by the mean of the column's condition in the same repeat. So it is the same for raw
  and normalised values, whatever control each condition has. A pair the report compared takes
  the report's own numbers (``reported``: the shuffles differ). ``d_all`` and ``p_all``, for the
  CSV, pool every raw value of these repeats. Two conditions imaged in different repeats
  (two sub-experiments) get their d, marked †, and no test: the batch between their repeats would
  be in it. No p-value is corrected for the number of tests (owner, 28 December 2026). The
  paired t-test on the repeats' means stands beside it (``p_paired``, for pairs imaged in
  ``MIN_REPEATS`` shared repeats). Pairs without the control are not declared comparisons: they
  describe, as the notebook's do.
- ``add_pairwise``: the matrix drawn under a ``plots.plots_of_data`` figure, the figure made
  taller for it: the lower-left triangle holds d (blue lower, red higher, full colour at
  ``D_CAP``), the upper-right triangle the p-value (green and bold at or below ``ALPHA``,
  darker the smaller; grey above it), and † where the two conditions were imaged in
  different repeats.

The randomization test finds differences between these cells; when the difference varies between
repeats it passes more often than ``ALPHA`` without an effect ("Do the features differ between
conditions?" gives that chance for the readout). The paired test holds its rate but needs the
repeats.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ._checks import as_count, check_seed
from ._figure_layout import grow_bottom, panel_letter, remove_legend, sentences, set_legend
from ._gels import APART_COLUMN, APART_MARK, APART_WHY, with_apart
from ._palette import INK, MUTED
from ._repeat_groups import named_by_id, repeat_level
from ._repeat_statistics import has_negative
from ._seeds import group_rng
from ._statistics_roles import EXPLORATORY_SCREEN, REPRODUCIBILITY_ROLE, exploratory_sentences
from ._too_few import MIN_PER_REPEAT, MIN_VALUES, TOO_FEW, too_few_values
from ._unequal_words import HOW_COUNTED, few_named, unequal_words
from ._wording import p_value, shortened
from .data_check import validate_input_tables
from .metadata import CONDITION_COLUMN, sorted_labels
from .sampling_unit.contrast_cells import UNRESOLVED, cell_test, trusted_test
from .sampling_unit.contrast_repeats import MIN_REPEATS
from .schema import fov_positions
from .statistics import ALPHA, cohen_d, log_scale, paired_t, repeat_values

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.patches import FancyBboxPatch

D_CAP = 2.0
N_PERMUTATIONS = 1999
# The longest condition name a matrix writes in full: longer ones are cut with an ellipsis
# (the pairs' CSV holds them whole).
LABEL_CHARACTERS = 24
# The question each panel answers and what answers it, in the order drawn (owner, 28 December
# 2026: one heatmap a number): B the size, C every observation, D the repeats
# (``panel_letters``). Each pair is drawn once: its row's condition against its column's.
SIZE_PANEL, CELL_PANEL, PAIRED_PANEL = "size", "cells", "paired"
PANEL_TITLES = {
    SIZE_PANEL: "How large is the difference?",
    CELL_PANEL: "Do the measured values differ on average?",
    PAIRED_PANEL: "Is the difference reproducible?",
}
PANEL_TESTS = {
    SIZE_PANEL: "Cohen's d: the difference of the means in units of the spread of the values.",
    CELL_PANEL: f"p of a randomization test on the values. {EXPLORATORY_SCREEN.capitalize()}: "
    "risk of false positives when repeats are different.",
    PAIRED_PANEL: "p of a paired t-test on the means of the repeats. Conservative with few "
    "repeats.",
}
# The same in the static figure, whose legend holds the rest.
SHORT_TITLES = {
    SIZE_PANEL: "Cohen's d",
    CELL_PANEL: "p, randomization test",
    PAIRED_PANEL: "p, paired t-test",
}
# How wide a figure may be made, in inches, for its panels to stand in one row.
ONE_ROW = 14.8
# A pair whose cell-level test is numerically unresolved (``_null_counts.UNRESOLVED``): its
# own mark, never the "–" of a pair without a test (ChatGPT review bs).
UNRESOLVED_MARK = "?"
PAIR_READING = exploratory_sentences()
SIZE_NOTE = (
    "Every pair of conditions, each once: Cohen's d, the row's condition minus the column's "
    "(blue lower, red higher, full colour at |d| ≥ 2). The row and the column of the control "
    "answer the question, the other squares describe."
)
PAIRED_READING = (
    f"The test that {REPRODUCIBILITY_ROLE}: it holds its false-positive rate when the "
    "repeats differ, but it is conservative, more so with few repeats (with 3, only large, "
    "consistent effects reach 0.05)."
)
PAIR_NOTE = (
    f"{PAIR_READING} The randomization test on d, on the repeats that "
    "imaged both conditions (so each condition meets the control of its own repeats); not "
    "corrected (green at ≤ 0.05, darker the smaller). †, on d: the two conditions were "
    "imaged in different repeats (two sub-experiments): d describes, and "
    "they are not tested, since the difference between their repeats would be in it. "
    f"{UNRESOLVED_MARK}: numerically unresolved, no p (the arithmetic cannot order the "
    "shuffles at the values' precision)."
)
# A pair of conditions with no biological repeat in common: d described (†), no test.
DIFFERENT_REPEATS = "imaged in different repeats"
# Why a pair imaged in shared repeats has no cell-level test: too few values (``TOO_FEW``,
# ``contrast_cells.too_few_values``, one rule with the tables: no d either), or no spread at all.
NO_SPREAD = "one value everywhere"
SIZE_NOTE_SEVERAL = SIZE_NOTE.replace(
    "The row and the column of the control answer the question",
    "The pair of a condition and its own control answers the question",
)
FEW_NOTE = (
    f"–: no d and no randomization test: they need at least {MIN_PER_REPEAT} values in a typical "
    f"repeat (the median) and {MIN_VALUES} in total, for both conditions."
)
PAIRED_NOTE = (
    f"{PAIRED_READING} The paired t-test on the biological repeats' means: each condition's "
    "mean paired with the other's in every repeat that imaged both (on the log ratios when "
    "every value of the feature is positive); not corrected. Green at ≤ 0.05, darker the "
    "smaller; – : fewer than 3 "
    "repeats imaged both; =: not assessed, the difference is the same in every repeat imaged "
    "both, so the paired test has no variance to test with (not a result of no difference)."
)
# The paired panel's mark for a pair with enough shared repeats but no paired p (#90).
SAME_MARK = "="


def pair_notes(table: pd.DataFrame, many: str = "observations") -> list[str]:
    """The randomization panel's notes for a pair ``table`` of ``many``: how the test counts, the
    warning of very small repeats and the limits of the test when a pair is below them; those
    limits alone when every pair is."""
    few = table["status"] == TOO_FEW
    note = (
        []
        if len(table) and few.all()
        else [PAIR_NOTE, HOW_COUNTED.format(many=many, control="the column's condition")]
    )
    note += [said] if (said := unequal_words(table["few_repeats"], many)) else []
    return [*note, FEW_NOTE] if few.any() else note


def pair_note(table: pd.DataFrame, many: str = "observations") -> str:
    """``pair_notes`` in one text."""
    return " ".join(pair_notes(table, many))


def unpaired_words(pair: Any) -> tuple[str, str]:
    """The paired panel's mark and words for a pair without its p (#90): ``–`` fewer than
    ``MIN_REPEATS`` repeats imaged both, ``SAME_MARK`` enough, with the same difference in each
    (NaN is dropped and a log ratio needs every value positive, so nothing else leaves
    ``paired_t`` without a p): not assessed, never read as not significant."""
    shared = int(pair.shared_repeats)
    if shared < MIN_REPEATS:
        return "–", f"not tested ({shared} repeats imaged both, fewer than {MIN_REPEATS})"
    return SAME_MARK, (
        f"not assessed (the difference is the same in all {shared} repeats imaged both, so "
        "the paired test has no variance to test with)"
    )


def paired_square(pair: Any) -> tuple[float, str, str]:
    """A square of the paired panel: its p, its text and, without a p, why. A pair without a
    shared gel shows its p, marked and never coloured."""
    value = float(pair.p_paired)
    if np.isfinite(value) and getattr(pair, APART_COLUMN, False):
        return np.nan, f"{format_p(value)}{APART_MARK}", f"p {format_p(value)}, but {APART_WHY}"
    if np.isfinite(value):
        return value, format_p(value), ""
    return np.nan, *unpaired_words(pair)


def panel_letters(table: pd.DataFrame, across: bool = True) -> dict[str, str]:
    """The letter of each panel under the plot (which is A), in the order they are drawn: without
    the paired test when no pair can have it (``across``), and without the others when each of
    their squares is a dash (one value for each repeat)."""
    dashes = len(table) > 0 and table["status"].eq(TOO_FEW).all()
    shown = [p for p in PANEL_TITLES if (across if p == PAIRED_PANEL else not dashes)]
    return dict(zip(shown, "BCD", strict=False))


PAIR_COLUMNS = [
    "feature",
    "first",
    "second",
    "d",
    "observations",
    "second_observations",
    "shared_repeats",
    "p",
    "p_paired",
    "paired_values",
    "normalised",
    "balanced",
    "few_repeats",
    "d_all",
    "p_all",
    "status",
]
# The colours of d (lower, higher, the middle) and of p (strongest, weakest).
LOWER, HIGHER, MIDDLE = (42, 120, 214), (227, 73, 72), (240, 239, 236)
P_STRONG, P_WEAK = (46, 125, 50), (240, 239, 236)


# The values the paired test compares, as the figure's notes name them.
_VALUE_WORDS = {"normalised": "log ratios", "raw": "differences"}


def _paired(first: dict, second: dict, log: bool | None = None) -> tuple[float, str, int]:
    """The paired t-test of two conditions on the repeats they share, on the feature's scale
    ``log`` (``statistics.log_scale``), the values it compares, and how many repeats they
    share (no test below ``MIN_REPEATS``)."""
    shared = [r for r in first if r in second]
    if len(shared) < MIN_REPEATS:
        return np.nan, "", len(shared)
    a = np.array([np.mean(first[r]) for r in shared])
    b = np.array([np.mean(second[r]) for r in shared])
    values, compared, _ = repeat_values(a, b, log)
    return paired_t(compared), _VALUE_WORDS[values], len(shared)


def pairwise_contrasts(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    feature: str,
    conditions: Sequence[Any] | None = None,
    control: Any = None,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    n_permutations: int = N_PERMUTATIONS,
    random_state: int = 0,
    scale: str | None = None,
    reported: Mapping[tuple[Any, Any], Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """One row per pair of ``conditions`` (all, the ``control`` first, by default); see the
    module. ``first`` and ``second`` follow the order of the conditions; each pair's shuffles
    are seeded from ``random_state``, the feature and the pair. ``scale``: the feature's
    declared scale (``Setup.scales``), else the automatic rule. ``reported``: by ``(condition,
    control)``, the report's own row (``trusted_test``'s names), taken as it is."""
    # Zero shuffles would give every pair p = 1 as if the test had run.
    n_permutations = as_count(n_permutations, "n_permutations")
    random_state = check_seed(random_state)
    named = [c for c in (control, *(conditions or ())) if c is not None]
    objects, fovs = named_by_id(objects, fovs, {CONDITION_COLUMN: named})[:2]
    data = validate_input_tables(
        objects,
        fovs=fovs,
        feature_cols=[feature],
        fov_col=fov_col,
        group_cols=group_cols,
        observation_unit=observation_unit,
    )
    meta = data.fovs.iloc[fov_positions(data, data.fovs)].reset_index(drop=True)
    if CONDITION_COLUMN not in meta:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    values = data.feature_values(feature)
    keep = ~np.isnan(values)
    # The figure's biological-repeat level: repeat_group when the analysis groups name it.
    repeat = repeat_level(data.group_cols)
    frame = pd.DataFrame(
        {
            "condition": meta[CONDITION_COLUMN].to_numpy()[keep],
            "repeat": meta[repeat].to_numpy()[keep] if repeat in meta else 0,
            "value": values[keep],
        }
    )
    order = (
        list(conditions) if conditions is not None else sorted_labels(frame["condition"], control)
    )
    by_condition = {c: block for c, block in frame.groupby("condition", sort=False)}
    every = frame["value"].to_numpy()
    scales = log_scale(every, scale, repr(feature)), has_negative(every)
    rows = []
    for first, second in combinations(order, 2):
        a, b = by_condition.get(first), by_condition.get(second)
        if a is None or b is None:
            continue
        settings = n_permutations, random_state, reported or {}
        rows.append(_pair(feature, (first, second), a, b, scales, settings))
    table = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    within = repeat if repeat in data.observations else None
    return with_apart(table, data.observations, data.observation_unit, within)


def _pair(
    feature: str,
    pair: tuple[Any, Any],
    a: pd.DataFrame,
    b: pd.DataFrame,
    scales: tuple[bool, bool],
    settings: tuple[int, int, Mapping[tuple[Any, Any], Mapping[str, Any]]],
) -> dict:
    """One pair of conditions compared (``scales``: whether the feature is read as log ratios
    and whether it has negative values; ``settings``: the shuffles, the random state and the
    report's rows), on the repeats that imaged both: pooling a repeat that one side was not imaged
    in reads a batch as an effect. Without such a repeat (two sub-experiments), d alone (†)."""
    n_permutations, random_state, reported = settings
    first, second = pair
    repeats_a = {r: g.to_numpy() for r, g in a.groupby("repeat", sort=False)["value"]}
    repeats_b = {r: g.to_numpy() for r, g in b.groupby("repeat", sort=False)["value"]}
    p_paired, paired_values, shared = _paired(repeats_a, repeats_b, scales[0])
    row = {"feature": feature, "first": first, "second": second, "shared_repeats": shared}
    row |= {"p_paired": p_paired, "paired_values": paired_values}
    common = [r for r in repeats_a if r in repeats_b]
    if not common:
        own = [len(x) for x in repeats_a.values()], [len(x) for x in repeats_b.values()]
        few = too_few_values(repeats_a, repeats_b, own)
        d = np.nan if few else cohen_d(a["value"].to_numpy(), b["value"].to_numpy())
        sizes = {"observations": len(a), "second_observations": len(b)}
        return {**row, **sizes, "d": d, "d_all": d, "status": DIFFERENT_REPEATS}
    by_a, by_b = {r: repeats_a[r] for r in common}, {r: repeats_b[r] for r in common}
    seed = {"feature": feature, "first": first, "second": second}
    if pair in reported:
        row |= _as_row(reported[pair])
    elif (second, first) in reported:
        row |= _as_row(reported[(second, first)], turned=True)
    else:  # the row of the figure, later in the order, against its column
        rng = group_rng(random_state, seed)
        test = trusted_test(by_b, by_a, by_a, n_permutations, rng, signed=scales[1])
        status = TOO_FEW if test["too_few"] else UNRESOLVED if test["unresolved"] else "ok"
        few = few_named((second, first), test["few"])
        row |= _as_row({**test, "status": status, "few_repeats": few}, turned=True)
    if row["status"] != TOO_FEW:
        pooled = (np.concatenate(list(side.values())) for side in (by_a, by_b))
        every = cell_test(*pooled, n_permutations, group_rng(random_state, seed))
        row |= {"d_all": every.d, "p_all": every.p}
    return row


def _as_row(test: Mapping[str, Any], turned: bool = False) -> dict[str, Any]:
    """The columns of a pair from a condition's ``test`` against its control; ``turned``: the
    pair names the control first."""
    d, p, status = float(test["d"]), float(test["p"]), test["status"]
    if not np.isfinite(p) and status not in (TOO_FEW, UNRESOLVED):
        status = NO_SPREAD
    sizes = [test["observations"], test["control_observations"]]
    first, second = reversed(sizes) if turned else sizes
    row = {"d": -d if turned else d, "p": p, "status": status}
    row |= {"observations": first, "second_observations": second}
    return row | {key: test[key] for key in ("normalised", "balanced", "few_repeats")}


def _mix(start: tuple, end: tuple, share: float) -> tuple[float, float, float]:
    return tuple((s + (e - s) * share) / 255 for s, e in zip(start, end, strict=True))


def d_colour(d: float) -> tuple[float, float, float]:
    """The colour of ``d``: the middle at 0, blue lower, red higher, full at ``D_CAP``."""
    if not np.isfinite(d):
        return _mix(MIDDLE, MIDDLE, 0)
    return _mix(MIDDLE, LOWER if d < 0 else HIGHER, min(abs(d), D_CAP) / D_CAP)


def p_shade(p: float) -> float:
    """How strongly a p is shaded: 0 above ``ALPHA`` (so a p that does not pass is
    never coloured as if it did), then from 0.3 at ``ALPHA`` to 1 at 0.001."""
    if not np.isfinite(p) or p > ALPHA:
        return 0.0
    top = -np.log10(ALPHA)
    return 0.3 + 0.7 * min((-np.log10(max(p, 1e-3)) - top) / (3.0 - top), 1.0)


def p_colour(p: float) -> tuple[float, float, float]:
    """The colour of a p (``p_shade``): grey when it does not pass, green when it
    does, darker the smaller."""
    return _mix(P_WEAK, P_STRONG, p_shade(p))


def format_p(p: float) -> str:
    """A p-value in a cell, written as in a sentence (``_wording.p_value``: ``≤ 0.001``, two
    significant digits below 0.01, four decimals near 0.05; owner, 2026-10-12)."""
    return p_value(p)


def _ink(colour: tuple[float, float, float]) -> str:
    return "white" if sum(colour) / 3 < 0.55 else "#0b0b0b"


def _cells_d(pair: Any, row: Any) -> tuple[str, tuple, str]:
    """The size panel: d of the row's condition minus the column's."""
    d = pair.d if pair.first == row else -pair.d
    text = "–" if not np.isfinite(d) else f"{d:+z.2f}"
    if np.isfinite(d) and pair.shared_repeats == 0:
        text += "†"  # different repeats: the batch is in d too
    return text, d_colour(d), "normal"


def _cells_p(value: float, status: str = "") -> tuple[str, tuple, str]:
    """A p-value cell: green at or below ``ALPHA``, ``UNRESOLVED_MARK`` for a
    numerically unresolved test, "–" when there is none (a pair imaged in different repeats
    is not tested: its † is on its d)."""
    if status == UNRESOLVED:
        return UNRESOLVED_MARK, p_colour(np.nan), "normal"
    if not np.isfinite(value):
        return "–", p_colour(np.nan), "normal"
    return format_p(value), p_colour(value), "bold" if value <= ALPHA else "normal"


def _matrix(
    ax: Axes,
    conditions: list[Any],
    table: pd.DataFrame,
    panel: str,
    *,
    ylabels: bool,
    inches: float,
) -> None:
    """Draw one ``panel``: a square (``inches`` wide) for each pair, its row against its column."""
    n = len(conditions)
    lookup = {(r.first, r.second): r for r in table.itertuples()}
    font = min(8.0, 18 * inches)
    for i, row in enumerate(conditions):
        for j, column in enumerate(conditions[:i]):
            pair = lookup.get((row, column)) or lookup.get((column, row))
            if pair is None:
                continue
            if panel == SIZE_PANEL:
                cell = _cells_d(pair, row)
            elif panel == CELL_PANEL:
                cell = _cells_p(float(pair.p), pair.status)
            else:
                value, mark, _ = paired_square(pair)
                cell = (mark, *_cells_p(value)[1:])
            text, colour, weight = cell
            ax.add_patch(_square(j, i, colour))
            ax.text(
                j + 0.5,
                i + 0.5,
                text,
                ha="center",
                va="center",
                fontsize=min(font, 100 * inches / max(len(text), 1)),
                color=_ink(colour),
                weight=weight,
            )
    labels = [shortened(c, LABEL_CHARACTERS) for c in conditions]
    # Every condition is a row and a column (owner, 28 December 2026); itself: a grey square.
    for i in range(n):
        ax.add_patch(_square(i, i, SELF))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=font + 0.5)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels(labels if ylabels else [], fontsize=font + 0.5)
    ax.tick_params(length=0)
    # Each cell reads its row's condition against its column's.
    ax.set_xlabel("against", fontsize=font, color=MUTED, labelpad=4)
    if ylabels:
        ax.set_ylabel("condition", fontsize=font, color=MUTED, labelpad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(SHORT_TITLES[panel], fontsize=9, loc="left", color=INK, pad=6)


def add_pairwise(
    figure: Figure,
    table: pd.DataFrame,
    conditions: Sequence[Any],
    several: bool = False,
    across: bool = True,
    many: str = "observations",
    uses: Mapping[str, str] | None = None,
    wording: Callable[[str], str] = str,
) -> None:
    """The panels under the figure's plot (``panel_letters``: B Cohen's d, C the randomization test,
    D the paired t-test on the repeats' means), as many side by side as the width of the figure
    holds; the legend says what each shows (``several`` controls:
    ``SIZE_NOTE_SEVERAL``). Without ``across`` (no biological repeat is declared), no paired test
    is drawn; ``many``: the word for the observations; ``uses``: what each panel reads, for the
    legend; ``wording``: the legend's words of a table without images (``_plain_words``). Nothing
    with fewer than two conditions."""
    conditions = list(conditions)
    n = len(conditions)
    if n < 2 or table.empty:
        return
    # The paired test where a pair has the repeats for it: never a panel of dashes only.
    letters = panel_letters(table, across and bool(table["shared_repeats"].ge(MIN_REPEATS).any()))
    if not letters:
        return
    figure.panels = letters
    caption = getattr(figure, "caption", "")
    remove_legend(figure)  # written again under the new panels
    # The labels and, beside them, the axis title ("condition", "against").
    longest = max(len(shortened(c, LABEL_CHARACTERS)) for c in conditions)
    label_w = 0.45 + min(1.9, 0.075 * longest)
    width, height = figure.get_size_inches()
    # Squares as small as can be read, when that puts every panel in one row.
    room = ((width - label_w) / len(letters) - 0.25) / n
    cell = float(np.clip(room, 0.34, 0.45))
    side = cell * n
    slot = max(side, 1.55) + 0.25  # room for a panel's title and the gap after it
    row = label_w + len(letters) * slot
    if width < row <= ONE_ROW:
        figure.set_size_inches(row, height)
        width = row
    beside = max(1, min(len(letters), int((width - label_w) / slot + 0.01)))
    above, below = 0.45, label_w * 0.6 + 0.25  # the title; the slanted labels and "against"
    row_h = side + above + below
    extra = -(-len(letters) // beside) * row_h
    grow_bottom(figure, extra)
    total = figure.get_size_inches()[1]
    panel_letter(figure.axes[0], "A", pad=22)
    for k, (panel, letter) in enumerate(letters.items()):
        down, over = divmod(k, beside)
        x, y = label_w + over * slot, extra - down * row_h - above - side
        ax = figure.add_axes([x / width, y / total, side / width, side / total])
        _matrix(ax, conditions, table, panel, ylabels=over == 0, inches=cell)
        panel_letter(ax, letter, pad=6)
    notes = {PAIRED_PANEL: PAIRED_NOTE, CELL_PANEL: pair_note(table, many)}
    notes[PAIRED_PANEL] += f" {APART_MARK}: {APART_WHY}." * (APART_COLUMN in table)
    notes[SIZE_PANEL] = SIZE_NOTE_SEVERAL if several else SIZE_NOTE
    for panel, said in (uses or {}).items():
        if said and panel in letters:
            notes[panel] += f" This panel: {said}."
    set_legend(figure, [wording(t) for t in (sentences(caption), *map(notes.get, letters))])


# The square of a condition against itself.
SELF = (0.84, 0.84, 0.83)


def _square(x: float, y: float, colour: tuple[float, float, float]) -> FancyBboxPatch:
    from matplotlib.patches import FancyBboxPatch

    return FancyBboxPatch(
        (x + 0.05, y + 0.05),
        0.9,
        0.9,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor=colour,
        edgecolor="none",
    )


__all__ = [
    "ALPHA",
    "CELL_PANEL",
    "DIFFERENT_REPEATS",
    "D_CAP",
    "N_PERMUTATIONS",
    "PAIRED_NOTE",
    "PAIRED_PANEL",
    "PAIR_COLUMNS",
    "PAIR_NOTE",
    "PANEL_TESTS",
    "PANEL_TITLES",
    "SAME_MARK",
    "SIZE_NOTE",
    "SIZE_NOTE_SEVERAL",
    "SIZE_PANEL",
    "add_pairwise",
    "d_colour",
    "format_p",
    "p_colour",
    "p_shade",
    "pair_note",
    "pair_notes",
    "paired_square",
    "pairwise_contrasts",
    "panel_letters",
    "unpaired_words",
]
