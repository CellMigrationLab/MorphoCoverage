"""The fields that sway the result (private; ``retrospective.report``; owner, 2026-10-02).

The inspection's influence reason (``inspect_fovs``) asks whether leaving one field out
changes a summary of its analysis group in which every field weighs one. The result the
report states is the paired t-test on each biological repeat's mean of the observations
(``contrast_repeats``), every observation weighing one and the wells of a repeat pooled.
So in the report a field is influential when leaving it out moves the mean of its
condition in its repeat, as that test computes it, by at least ``threshold`` of it; the
reason then says what this does to the result: the condition's change against the control
(a fold change, or the difference of the means where a value is not positive) and the paired
t-test's p, with the field and without it. A control field (a field of the declared
control's groups) moves every condition compared with it in its repeat: the condition whose
change it moves most is named. With declared comparisons a field moves each comparison its
condition is in, as the condition or as the reference (owner, 2026-10-05).

The influence scales with the group (owner, 2026-10-05): with 3-5 noisy fields a group, leaving
almost any field out moves the mean by 10%, so a field is listed only when its change is also
more than ``INFLUENCE_SPREAD`` robust SDs from its analysis group's median change
(``inspection.stands_out``, which says why this rule), and a group of fewer than
``INFLUENCE_MIN_FIELDS`` fields is not judged, named once.

A relative change needs a positive scale: a readout with negative values (standardised,
centred), or a mean of 0, is not checked, as ``inspect_fovs`` skips it, and the report says
so once.
A group that no comparison of its repeat holds (a condition without its control in the repeat,
or a control beside no condition; every group of an unpaired design) has no result to sway: it
is named in ``skipped_unpaired``, never judged, and when no group is compared influence is not
counted as checked, so “Any issues with your measurements?” says it was not assessed and
why. With one paired biological repeat (n = 1) the result is that repeat's change alone, with no
test across repeats: its groups are named in ``skipped_one_repeat``, never judged, and influence
is not assessed either (owner, 2026-12-12). This is decided per comparison: a condition paired
with its control in one biological repeat only is not judged, even when other conditions have
three repeats or more; its groups are named in ``skipped_one_repeat`` and the condition in
``one_repeat_conditions``, so “Any issues with your measurements?” names it. A control group
is judged against the comparisons of its repeat that have two paired repeats or more, and named
only when it is in none. Influence is checked only when at least one group was weighed, a field
left out and the result recomputed; with every group too small, or with a mean of 0, it is not,
and the report says so with the reason (owner decision 13, 15 December 2026, #725). Without
biological repeats kept apart there is no test across repeats to sway, and the report keeps the
field-weighted check (``influence_on_result``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from .._control import comparison_label
from .._style import group_label
from .._unpaired import (
    MISSING_MEAN,
    NEGATIVE_VALUES,
    ONE_REPEAT_GROUP,
    UNPAIRED_GROUP,
    ZERO_MEAN,
    one_repeat_group,
)
from .._wording import change, p_value, percent
from ..data_check import validate_input_tables
from ..evaluator import iter_analysis_groups
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..retrospective._text import where
from ..retrospective.inspection import (
    INFLUENCE_MIN_FIELDS,
    INFLUENCE_SPREAD,
    SMALL_GROUP,
    InspectionResult,
    field_rows,
    stands_out,
)
from ..sampling_unit._groups import lacks_control
from ..sampling_unit._text_bank import section
from ..sampling_unit.contrast_repeats import MIN_REPEATS, with_both_means
from ..schema import ValidatedInput, fov_positions
from ..statistics import paired_t, repeat_values

TEXT = section("document")

THRESHOLD = 0.10


def influence_on_result(contrast: Any) -> bool:
    """Whether the report's influence check is on the result: a contrast whose rows keep
    the biological repeats apart."""
    table = getattr(contrast, "table", None)
    return (
        table is not None
        and len(table) > 0
        and REPEAT_COLUMN in table
        and bool(table[REPEAT_COLUMN].notna().any())
    )


def _where(group: dict[str, Any]) -> dict[str, str]:
    """A group where a check did not run: its key, and its label as the summaries name it."""
    return {"group": where(group), "label": group_label(group)}


def _result(
    means: np.ndarray, controls: np.ndarray, values: str | None = None, log: bool | None = None
) -> tuple:
    """``(change, values, p)`` over the repeats (``statistics.repeat_values``, on the
    readout's scale ``log``); with ``values`` given, on that scale only (NaN when it no
    longer applies)."""
    found, compared, moved = repeat_values(means, controls, log)
    if values is not None and found != values:
        return np.nan, values, np.nan
    p = paired_t(compared) if len(compared) >= MIN_REPEATS else np.nan
    return moved, found, p


def _effect(
    block: pd.DataFrame, repeat: Any, column: str, value: float, log: bool | None = None
) -> tuple[float, str]:
    """How far the condition's change moves with the repeat's mean in ``column`` set to
    ``value`` (the field left out), and the change and p before and after, in words, on the
    scale of the test as acquired."""
    means = block["mean"].to_numpy(float)
    controls = block["control_mean"].to_numpy(float)
    before, values, p_before = _result(means, controls, log=log)
    moved = (means if column == "mean" else controls).copy()
    moved[(block[REPEAT_COLUMN] == repeat).to_numpy()] = value
    after, _, p_after = (
        _result(moved, controls, values, log)
        if column == "mean"
        else _result(means, moved, values, log)
    )
    if np.isnan(after):
        return np.inf, TEXT.influence["no fold change"].format(change=change(before, values))
    words = f"{change(before, values)} to {change(after, values)}"
    if np.isfinite(p_before) and np.isfinite(p_after):
        words += f", the paired t-test's p from {p_value(p_before)} to {p_value(p_after)}"
    return abs(after - before), words


def _sums(data: ValidatedInput, readout: str) -> tuple[np.ndarray, np.ndarray]:
    """Per field of ``data.fovs``: the sum and the number of its non-missing readout values."""
    values = data.feature_values(readout)
    positions = fov_positions(data, data.fovs)
    keep = ~np.isnan(values) & (positions >= 0)
    sums = np.bincount(positions[keep], weights=values[keep], minlength=len(data.fovs))
    counts = np.bincount(positions[keep], minlength=len(data.fovs)).astype(float)
    return sums, counts


def _sides(
    group_data: ValidatedInput, condition: Any, in_repeat: pd.DataFrame, setup: Any
) -> tuple[pd.DataFrame, list[str]]:
    """The contrast rows of this repeat a group's fields move, and the side each is on
    (``mean``: the group's condition is compared; ``control_mean``: it is the control).
    With the declared control, a control group moves every condition of its repeat; with
    comparisons, a condition's group moves each comparison it is in, on either side (its
    mean, the same observations, is one on both)."""
    comparisons = getattr(setup, "comparisons", None)
    if comparisons:
        subjects = {comparison_label(c, r): c for c, r in comparisons}
        mine = in_repeat["condition"].map(subjects) == condition
        reference = in_repeat["control_condition"] == str(condition)
        rows = in_repeat[mine | reference]
        return rows, ["mean" if m else "control_mean" for m in mine[mine | reference]]
    if _is_control(group_data, setup.control or {}):
        # Every condition compared with the control in this repeat.
        return in_repeat, ["control_mean"] * len(in_repeat)
    rows = in_repeat[in_repeat["condition"] == condition].head(1)
    return rows, ["mean"] * len(rows)


def _is_control(group_data: ValidatedInput, control: Mapping[str, Any]) -> bool:
    """Whether the group belongs to the declared control (every control column matches)."""
    columns = [c for c in control if c in group_data.fovs.columns]
    if not control or len(columns) < len(control) or group_data.fovs.empty:
        return False
    values = group_data.fovs[columns].drop_duplicates()
    return len(values) == 1 and all(values.iloc[0][c] == v for c, v in control.items())


def _held(
    group: dict[str, Any], group_data: ValidatedInput, table: pd.DataFrame, setup: Any
) -> bool:
    """Whether a comparison of the group's repeat with both means holds the group."""
    in_repeat = table[table[REPEAT_COLUMN] == group.get(REPEAT_COLUMN)]
    return not _sides(group_data, group.get(CONDITION_COLUMN), in_repeat, setup)[0].empty


def _lone(table: pd.DataFrame) -> list[Any]:
    """The comparisons (contrast rows' ``condition``) that only one biological repeat holds
    with both means: n = 1, no result across repeats to sway (owner decision on #711)."""
    repeats = table.groupby("condition", sort=False)[REPEAT_COLUMN].nunique()
    return [label for label, n in repeats.items() if n == 1]


def _every_lone(named: list[Any], lone: list[Any]) -> list[Any]:
    """Every comparison with one paired repeat: those ``named`` by their groups, then the rest
    of ``lone`` in table order (a comparison whose group was set aside for another reason,
    or whose groups another comparison holds too, as a shared or chained control)."""
    return [*named, *(label for label in lone if label not in named)]


def _one_repeat(
    group: dict[str, Any], group_data: ValidatedInput, table: pd.DataFrame, setup: Any
) -> list[Any]:
    """The comparisons of a group's repeat with both means that hold it, in table order."""
    in_repeat = table[table[REPEAT_COLUMN] == group.get(REPEAT_COLUMN)]
    rows, _ = _sides(group_data, group.get(CONDITION_COLUMN), in_repeat, setup)
    return list(dict.fromkeys(rows["condition"]))


def _found(
    group: dict[str, Any],
    group_data: ValidatedInput,
    table: pd.DataFrame,
    setup: Any,
    threshold: float,
    skipped: list[dict[str, Any]],
    small: list[dict[str, Any]],
    spread: float | None = INFLUENCE_SPREAD,
    log: bool | None = None,
) -> tuple[list[dict[str, Any]], bool] | None:
    """``(rows, weighed)``: the influence rows of one analysis group's fields (see the module)
    and whether any field was left out and weighed (a leave-one-field-out assessment took
    place: not a group of a mean of 0 or too few fields, #725); a mean of 0 has
    no relative change and goes in ``skipped``, as ``inspect_fovs`` records it, and a group
    too small to judge in ``small``; ``log`` the readout's scale in the test. ``None`` when
    no comparison of its repeat with both means holds the group (``_unjudged`` says why):
    there is no result for it to sway."""
    condition, repeat = group.get(CONDITION_COLUMN), group.get(REPEAT_COLUMN)
    rows, columns = _sides(group_data, condition, table[table[REPEAT_COLUMN] == repeat], setup)
    if rows.empty:
        return None  # no comparison with both means holds this group: nothing to sway
    readout = setup.readout
    sums, counts = _sums(group_data, readout)
    unit = group_data.observation_unit or "observation"
    size = "observations" if columns[0] == "mean" else "control_observations"
    mean, total = float(rows[columns[0]].iloc[0]), float(rows[size].iloc[0])
    if not mean > 0:
        skipped.append({**_where(group), "summary": f"mean of {readout}", "reason": ZERO_MEAN})
        return [], False
    if spread is not None and np.count_nonzero(counts) < INFLUENCE_MIN_FIELDS:
        small.append({**_where(group), "reason": SMALL_GROUP})
        return [], False
    positions = [p for p in np.flatnonzero(counts) if total - counts[p] >= 1]
    withouts = [(mean * total - sums[p]) / (total - counts[p]) for p in positions]
    changes = [(without - mean) / mean for without in withouts]
    apart = stands_out(np.asarray(changes), spread)
    found = []
    for position, without, moved, alone in zip(positions, withouts, changes, apart, strict=True):
        if abs(moved) < threshold or not alone:
            continue
        # The condition whose change the field moves most (itself, for a treated field).
        effects = [
            (
                *_effect(
                    table[table["condition"] == r.condition], repeat, columns[i], without, log
                ),
                i,
            )
            for i, r in enumerate(rows.itertuples())
        ]
        _, effect, best = max(effects, key=lambda item: item[0])
        named, column = rows["condition"].iloc[best], columns[best]
        side = f"{named}'s mean" if column == "mean" else "the control's mean"
        whose = (
            "its change against the control"
            if column == "mean"
            else (f"{named}'s change against it")
        )
        if getattr(setup, "comparisons", None):  # the row names the comparison
            side, whose = f"{condition}'s mean", f"the change of {named}"
        way = "lowers" if moved < 0 else "raises"
        found.append(
            {
                "position": int(position),
                "reason": "influence",
                "value": float(moved),
                "detail": TEXT.influence["text"].format(
                    way=way,
                    side=side,
                    readout=readout,
                    one=unit,
                    share=percent(abs(moved)),
                    whose=whose,
                    effect=effect,
                ),
            }
        )
    return found, bool(positions)


def _unjudged(
    group: dict[str, Any], group_data: ValidatedInput, full: pd.DataFrame, setup: Any
) -> tuple[str, dict[str, Any]]:
    """Why a group has no comparison to sway, and where to record it: a comparison of its
    repeat that holds it but lacks a mean on one side (``skipped_summaries``: the mean is
    unavailable, #473's own case), else no comparison holds it (``skipped_unpaired``; a row
    without its control in the repeat, ``NO_CONTROL``, is no comparison)."""
    condition, repeat = group.get(CONDITION_COLUMN), group.get(REPEAT_COLUMN)
    compared = ~full["status"].map(lacks_control).astype(bool)
    in_repeat = full[compared & (full[REPEAT_COLUMN] == repeat)]
    rows, _ = _sides(group_data, condition, in_repeat, setup)
    if rows.empty:
        return "skipped_unpaired", {**_where(group), "reason": UNPAIRED_GROUP}
    summary = f"mean of {setup.readout}"
    return "skipped_summaries", {**_where(group), "summary": summary, "reason": MISSING_MEAN}


def _checked(inspection: InspectionResult, weighed: bool) -> list[str]:
    """The inspection's ``checked`` reasons, with influence when some group was weighed: at
    least one field left out and the result recomputed. Groups set aside, too small or with a
    mean of 0, are not (#473, #725)."""
    checked = {*inspection.settings.get("checked", []), *(["influence"] if weighed else [])}
    order = ("new state", "influence", "count", "neighbours")
    return [reason for reason in order if reason in checked]


def with_result_influence(
    inspection: InspectionResult,
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    contrast: Any,
    setup: Any,
    threshold: float = THRESHOLD,
    spread: float | None = INFLUENCE_SPREAD,
) -> InspectionResult:
    """``inspection`` (run without summaries) with the influence of each field on the result
    (see the module); unchanged without a contrast across repeats. ``objects`` holds the
    raw values the contrast compared. ``spread=None``: the threshold
    alone, every group judged."""
    if not influence_on_result(contrast):
        return inspection
    full = contrast.table
    table = with_both_means(full)
    data = validate_input_tables(objects, fovs=fovs, feature_cols=[setup.readout], **setup.common)
    trace = inspection.settings.get("trace", [])
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    small: list[dict[str, Any]] = []
    unpaired: list[dict[str, Any]] = []
    one_repeat: list[dict[str, Any]] = []
    # One paired repeat in the whole design, or for some comparisons only (#714): those
    # comparisons have no result across repeats, so the rest are judged without them.
    single = table[REPEAT_COLUMN].nunique() == 1
    lone = _lone(table)
    paired = table[~table["condition"].isin(lone)]
    named: list[Any] = []
    judged = False
    for group, both in iter_analysis_groups(data):
        group_data = both.with_tables(feature_cols=(setup.readout,))
        values = group_data.feature_values(setup.readout)
        if np.nanmin(values, initial=0.0) < 0:
            skipped.append(
                {**_where(group), "summary": f"mean of {setup.readout}", "reason": NEGATIVE_VALUES}
            )
            continue
        held = _one_repeat(group, group_data, table, setup) if lone else []
        if held and not _held(group, group_data, paired, setup):
            reason = ONE_REPEAT_GROUP if single else one_repeat_group(held)
            one_repeat.append({**_where(group), "reason": reason})
            named += [label for label in held if label not in named]
            continue
        log = contrast.settings.get("log_scale")
        weighing = _found(group, group_data, paired, setup, threshold, skipped, small, spread, log)
        if weighing is None:
            key, entry = _unjudged(group, group_data, full, setup)
            (unpaired if key == "skipped_unpaired" else skipped).append(entry)
            continue
        found, weighed = weighing
        judged = judged or weighed
        rows += field_rows(group, group_data, found, trace)
    frame = pd.concat([inspection.fovs, pd.DataFrame(rows)], ignore_index=True)
    checked = _checked(inspection, judged)
    settings = {
        **inspection.settings,
        "checked": checked,
        "influence_on": "result",
        "influence_of": setup.readout,
        "influence_threshold": float(threshold),
        "influence_spread": None if spread is None else float(spread),
        "skipped_summaries": skipped,
        "skipped_small": small,
        "skipped_unpaired": unpaired,
        "skipped_one_repeat": one_repeat,
        # Named in “Any issues with your measurements?” when other comparisons were judged:
        # every one with n = 1 (#714).
        "one_repeat_conditions": [] if single else [str(c) for c in _every_lone(named, lone)],
    }
    return replace(inspection, fovs=frame, settings=settings)
