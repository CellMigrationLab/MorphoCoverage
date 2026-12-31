"""Fills ``ResultAnswers`` from what the report has already calculated (private; ``retrospective``;
owner decisions 53 to 56 and 59, 27 December 2026).

One path for every table. A feature gives the per-repeat rows of its contrast
(``enough_features``), a table tested whole the rows of its shift (``WholeTable.shifts``), which
hold the same columns. Both are read by the same rules (``sampling_unit.result_rules``). Whether a
result is reproducible is the verdict of the tables across repeats
(``repeats_verdict.across_frame``, ``WholeTable.significant``), or of the test for different
donors, never decided here. What is missing (a repeat, a well, a field, the control) gives "not
known" with its reason, in the words of the page.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._control import VS, comparison_label
from .._gels import apart_in
from .._identity import identity_key
from .._single_values import rows_are_units
from .._unpaired import UNPAIRED
from .._wording import change, unpaired_code
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit import result_rules as rules
from ..sampling_unit._groups import lacks_control
from ..sampling_unit.contrast_repeats import MIN_REPEATS, directions, side_of, with_both_means
from ..sampling_unit.experiment_needs import experiment_needs
from ..sampling_unit.repeats_verdict import CONFIRMED, across_frame
from ._enough_features import feature_contrasts, in_order
from ._result_answers import REPEAT_COLUMNS, TABLE_COLUMNS, ResultAnswers

FEATURE, WHOLE = "feature", "image embedding"


class _Pair(NamedTuple):
    """One feature or whole table and one condition: its per-repeat ``rows`` (a contrast's
    columns), whether it is ``reproducible``, whether a test across repeats was run, whether all
    repeats go the ``same`` way and how many go the way of the difference (``same_way``), and the
    repeats ``needed`` in all."""

    feature: str
    kind: str
    condition: Any
    control: Any
    rows: pd.DataFrame
    held: int
    reproducible: bool
    tested: bool
    same: bool
    needed: float
    p: float = np.nan  # of the test across repeats
    candidate: bool | None = None  # of the randomization test; None: not run for this result
    donors: tuple[int, int] | None = None  # on each side, when they are declared to be different
    refused: str = ""  # the code of the pairing or of the donors' test, when it was refused
    change: str = ""  # against the control, as the test across repeats compares it
    d: float = np.nan  # over all observations, as the randomization test compares them
    same_way: int = 0  # the repeats that go the way of the difference


def _contrasts_of(
    results: Mapping[str, Any],
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Any,
    made: dict[str, Any],
) -> dict[str, Any]:
    """Each feature's contrast, in the order of the page: those of "Did I image enough?", the
    readout's own when it is the only feature, else (no feature has an interval) those ``made``
    for it already, or here."""
    contrast, each = results.get("contrast"), results.get("enough_features")
    if contrast is None:
        return {}
    names = in_order(setup.columns, results.get("discovery"))
    if each is not None:
        return {name: each.contrasts[name] for name in names}
    if len(names) < 2:
        return {setup.readout: contrast}
    if not _in_repeats(contrast):  # no repeat to compare within, for any feature
        return dict.fromkeys(names, contrast)
    if made:
        return made
    return dict(zip(names, feature_contrasts(objects, fovs, names, setup), strict=True))


def _in_repeats(contrast: Any) -> bool:
    """Whether ``contrast`` compares within biological repeats; else over the whole table (no
    repeat is named, or they could not be paired with the control's)."""
    return contrast.settings.get("repeat_col") is not None


def _true(value: Any) -> bool:
    """Whether a verdict of the tests is true; False when it is missing."""
    return bool(pd.notna(value) and value)


def _donors(results: Mapping[str, Any]) -> dict[Any, Any]:
    """The test for different donors of each feature and condition (``unpaired_contrast``)."""
    unpaired = results.get("unpaired")
    rows = () if unpaired is None else unpaired.tests.itertuples()
    return {(r.feature, identity_key(r.condition)): r for r in rows}


def _tested(test: Any) -> dict[str, Any]:
    """The change, d and p of a row of the table across repeats; not known without a row."""
    if test is None:
        return {"change": "", "d": np.nan, "p": np.nan}
    moved = change(test.change, test.values) if pd.notna(test.change) else ""
    return {"change": moved, "d": test.d, "p": test.p}


def _feature_pairs(results: Mapping[str, Any], contrasts: Mapping[str, Any]) -> Iterator[_Pair]:
    """Every feature and condition with the verdict of the table across repeats, or of the test
    for different donors."""
    discovery, donors = results.get("discovery"), _donors(results)
    frame = across_frame(discovery)
    tests = getattr(discovery, "tests", pd.DataFrame())
    tested = {(r.feature, identity_key(r.condition)): r for r in tests.itertuples()}
    verdicts = {(r.feature, identity_key(r.condition)): r for r in frame.itertuples()}
    for feature, contrast in contrasts.items():
        paired = _in_repeats(contrast)
        plan = contrast.plan.set_index("condition") if len(contrast.plan) else pd.DataFrame()
        for (condition, control), rows in contrast.table.groupby(
            ["condition", "control_condition"], sort=False
        ):
            rows = with_both_means(rows[~rows["status"].map(lacks_control) & paired])
            key = (feature, identity_key(condition))
            row = tested.get(key)
            ran = row is not None and pd.notna(row.p_cells)
            candidate = _true(row.passes) if ran else None
            named = feature, FEATURE, condition, control
            test = verdicts.get(key)
            shown = _tested(test)
            if (own := donors.get(key)) is not None:
                pair = _donor_pair(named, rows.iloc[:0], own, row, candidate)
                yield pair._replace(change=shown["change"], d=shown["d"])
                continue
            known = condition in plan.index
            needed = float(plan.at[condition, "repeats_needed"]) if known else np.nan
            ways = directions(rows["mean"] - rows["control_mean"])
            same_way = side_of(rows["d_objects"].mean(), **ways)[1]
            yield _Pair(
                *named,
                rows,
                len(rows),
                paired and test is not None and test.verdict == CONFIRMED,
                paired and pd.notna(shown["p"]),
                bool(len(rows)) and len(rows) in ways.values(),
                needed,
                shown["p"],
                candidate,
                change=shown["change"],
                d=shown["d"],
                same_way=same_way,
            )


def _donor_pair(
    named: tuple[Any, ...], no_rows: pd.DataFrame, own: Any, row: Any, candidate: bool | None
) -> _Pair:
    """The pair of one feature and condition from different donors (``own``: its test)."""
    good = row is not None and _true(row.confirmed)
    sides = int(own.n_condition), int(own.n_control)
    shown = good, bool(pd.notna(own.p))
    return _Pair(*named, no_rows, 0, *shown, False, np.nan, own.p, candidate, sides, own.code)


def _whole_pairs(whole: Any, several: bool) -> Iterator[_Pair]:
    """Every table tested whole and condition, its shift in each repeat read as a feature; with
    ``several`` controls the condition has the name of its comparison, as for the features."""
    if whole is None:
        return
    confirmed = set(whole.significant().index)
    for test in whole.tests.itertuples():
        rows = whole.shifts
        if len(rows):
            mine = (rows["table"] == test.table) & (rows["condition"] == test.condition)
            rows = rows[mine & (rows["control_condition"] == test.control)]
        held = int(test.repeats)
        yield _Pair(
            test.table,
            WHOLE,
            comparison_label(test.condition, test.control) if several else test.condition,
            test.control,
            rows,
            held,
            test.Index in confirmed,
            pd.notna(test.p_repeats),
            held > 1 and test.same_way == held,
            np.nan,
            test.p_repeats,
            same_way=int(test.same_way) if held else 0,
        )


def _repeat_rows(pair: _Pair, in_fields: bool) -> list[dict[str, Any]]:
    """What each repeat of ``pair`` shows, one row each (``ResultAnswers.repeats``)."""
    return [
        {
            "feature": pair.feature,
            "kind": pair.kind,
            "condition": pair.condition,
            "control": pair.control,
            "repeat": row.get(REPEAT_COLUMN, ""),
            "difference": row["d_objects"],
            "low": row["d_low"],
            "high": row["d_high"],
            "same_mean": row.get("mean", np.nan) == row.get("control_mean", np.nan),
            "shows": rules.repeat_shows(row),
            "wells_differ": rules.wells_differ(row),
            "few_fields": in_fields and not row["assessable"],
            "fields": int(row["fields"]),
            "control_fields": int(row["control_fields"]),
            "wells": int(row["technical"]),
            "control_wells": int(row["control_technical"]),
            "fields_per_well": row["fields_per_well"],
            "fields_se": row["fields_se"],
            "moves_by": rules.movement([row["fields_se"]]),
        }
        for row in pair.rows.to_dict("records")
    ]


def _why_not_judged(pair: _Pair, repeats: pd.DataFrame, in_fields: bool) -> str:
    """Why "Did I image enough?" has no answer for ``pair``."""
    if pair.donors is not None:
        return rules.DIFFERENT_DONORS
    if not pair.held:
        return rules.NOT_MATCHED if pair.refused else rules.NO_SHARED
    if not in_fields:
        return rules.SINGLE_VALUES
    if pair.kind == WHOLE and pair.held == 1:
        few = len(repeats) and repeats["few_fields"].all()
        return rules.FEW_FIELDS if few else rules.ONE_REPEAT
    if not len(repeats) or repeats["difference"].isna().all():
        return rules.NO_SPREAD
    if repeats["shows"].eq(rules.NOT_JUDGED).all():
        return rules.FEW_FIELDS
    return rules.ONE_FIELD


def _one_well(pair: _Pair, repeats: pd.DataFrame) -> str:
    """Where only one well was recorded: ``drugA in some repeats and for DMSO``; else empty."""
    said = []
    for name, held in (
        (pair.condition, repeats["wells"]),
        (pair.control, repeats["control_wells"]),
    ):
        if held.eq(1).any():
            some = "" if held.eq(1).all() else " in some repeats"
            said.append(f"{str(name).split(VS)[0]}{some}")
    return " and for ".join(said)


def _answer(pair: _Pair, repeats: pd.DataFrame, in_fields: bool) -> dict[str, Any]:
    """One row of ``ResultAnswers.table``: the rules of ``result_rules`` on the ``repeats``."""
    known = repeats[repeats["shows"] != rules.NOT_JUDGED]
    n = len(known)
    difference = float((known if n else repeats)["difference"].mean())
    moves = rules.movement(known["fields_se"]) if in_fields else np.nan
    expected = rules.expected_movement(moves, n)
    limit = rules.stable_limit(difference)
    sides = repeats[["wells", "control_wells"]].to_numpy()
    wells = int(sides.min()) if len(repeats) else 0
    fields = float(known["fields_per_well"].mean()) if n else np.nan
    now, planned = (rules.stability(by, limit, fields) for by in (moves, expected))
    imaged = rules.imaged_answer(planned.stable, pair.reproducible, wells)
    judged = imaged != rules.NOT_JUDGED
    result = rules.result_of(repeats, pair.reproducible, pair.tested)
    shows, can = known["shows"], rules.compared(pair.held, pair.donors, pair.refused)
    advice = rules.advice_of(result, repeats, imaged, pair.same, pair.needed, wells, can)
    enough = pair.held >= MIN_REPEATS
    follow = rules.follow_of(result, repeats, difference, rules.FOLLOW_SD)
    return {
        "feature": pair.feature,
        "kind": pair.kind,
        "condition": pair.condition,
        "control": pair.control,
        "compared": can,
        "donors": pair.donors[0] if pair.donors else 0,
        "control_donors": pair.donors[1] if pair.donors else 0,
        "repeats": pair.held,
        "repeats_judged": n,
        "difference": difference,
        "d": pair.d,
        "p": pair.p,
        "candidate": pair.candidate,
        "moves_by": moves,
        "moves_by_expected": expected,
        "stable_limit": limit,
        "stable_now": bool(now.stable),
        "stable": bool(planned.stable),
        "close_to_limit": planned.close,
        "imaged": imaged,
        "imaged_reason": "" if judged else _why_not_judged(pair, repeats, in_fields),
        "fields_per_well": fields,
        "fields_needed": planned.fields,
        "wells": wells,
        "one_well": _one_well(pair, repeats),
        "result": result,
        "change": pair.change,
        "seen": int(shows.isin((rules.HIGHER, rules.LOWER)).sum()),
        "higher": int((shows == rules.HIGHER).sum()),
        "lower": int((shows == rules.LOWER).sum()),
        "same_direction": pair.same,
        "same_way": pair.same_way,
        "large_ruled_out": rules.large_ruled_out(repeats),
        "advice": "; ".join(advice),
        "repeats_needed": pair.needed if enough else np.nan,
        "more_repeats": rules.more_repeats(pair.needed, pair.held) if enough else np.nan,
        "repeats_guide": rules.repeats_guide(pair.held, pair.needed),
        "follow": follow,
        "follow_first": follow == rules.FOLLOW_FIRST,
    }


def answers_in_report(
    results: Mapping[str, Any],
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Any,
    made: dict[str, Any],
) -> ResultAnswers:
    """The answers of a report from its filled ``results`` and the tables it read; ``made``:
    each feature's contrast on these tables, when it was made already (else empty)."""
    in_fields = not rows_are_units(objects, fovs)
    contrasts = _contrasts_of(results, objects, fovs, setup, made)
    rows, repeats = [], []
    refused = unpaired_code(getattr(results.get("contrast"), "settings", None)) or ""
    if refused == UNPAIRED:  # the repeats are known: none holds both
        refused = ""
    gels = apart_in(getattr(results.get("discovery"), "settings", None))
    whole = _whole_pairs(results.get("whole_table"), setup.comparisons is not None)
    for pair in [*_feature_pairs(results, contrasts), *whole]:
        if not pair.held and pair.donors is None:
            pair = pair._replace(refused=refused)
        elif pair.condition in gels:
            # Never reproducible, and no number of repeats shows it; its values and its p stay.
            untold = {"reproducible": False, "tested": False, "needed": np.nan}
            pair = pair._replace(refused=rules.NO_GEL, **untold)
        mine = _repeat_rows(pair, in_fields)
        repeats += mine
        rows.append(_answer(pair, pd.DataFrame(mine, columns=REPEAT_COLUMNS), in_fields))
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    settings = {
        "has_control": bool(rows),
        "sampled": "fields" if in_fields else "single values",
        "stable_sd": rules.STABLE_SD,
        "stable_share": rules.STABLE_SHARE,
        "small_sd": rules.SMALL_D,
        "large_sd": rules.LARGE_SD,
        "follow_sd": rules.FOLLOW_SD,
        "fine_sd": rules.FINE_SD,
        "min_fields": rules.MIN_FIELDS,
        "planned_repeats": rules.PLANNED_REPEATS,
    }
    held = pd.DataFrame(repeats, columns=REPEAT_COLUMNS)
    imaged = fovs.groupby(CONDITION_COLUMN).size().min() if CONDITION_COLUMN in fovs else len(fovs)
    precision = results.get("precision_now")
    needs = experiment_needs(table, precision, setup.readout, float(imaged), in_fields)
    return ResultAnswers(table, held, needs, settings)


__all__ = ["answers_in_report"]
