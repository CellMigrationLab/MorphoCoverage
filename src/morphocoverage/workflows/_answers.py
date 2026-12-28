"""Fills ``ResultAnswers`` from what the report has already calculated (private; ``retrospective``;
owner decisions 53 to 56 and 59, 27 December 2026).

One path for every table. A feature gives the per-repeat rows of its contrast
(``enough_features``), a table tested whole the rows of its shift (``WholeTable.shifts``), which
hold the same columns. Both are read by the same rules (``sampling_unit.result_rules``). Whether a
result is reproducible is the verdict of the tables across repeats (``_html_across.across_frame``,
``WholeTable.significant``), or of the test for different donors, never decided here. What is
missing (a repeat, a well, a field, the control) gives "not known" with its reason, in the words
of the page.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._control import comparison_label
from .._identity import identity_key
from .._single_values import rows_are_units
from .._unpaired import UNPAIRED
from .._wording import unpaired_code
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit import result_rules as rules
from ..sampling_unit._groups import lacks_control
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.reading_text import CONFIRMED
from ..statistics import fovs_to_detect
from ._enough_features import feature_contrasts, in_order
from ._html_across import across_frame
from ._result_answers import REPEAT_COLUMNS, TABLE_COLUMNS, ResultAnswers
from ._results import Report

REPRODUCIBLE = "reproducible differences"
FEATURE, WHOLE = "feature", "image embedding"
# Rare cells in the plan of the next experiment: in 1 of 10 fields, seen in at least 2 of the
# fields imaged with a 95% chance.
RARE_SHARE, RARE_CHANCE, RARE_FIELDS = 0.1, 0.95, 2
# The numbers of repeats the plan of the next experiment says the reproducible differences for:
# this many times the repeats of now, at most so many in all.
TIMES, MOST_PLANNED = (2, 4), 12


class _Pair(NamedTuple):
    """One feature or whole table and one condition: its per-repeat ``rows`` (a contrast's
    columns), whether it is ``reproducible``, whether a test across repeats was run, whether all
    repeats go the ``same`` way, and the repeats ``needed`` in all."""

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


def _contrasts_of(
    results: Mapping[str, Any], objects: pd.DataFrame, fovs: pd.DataFrame, setup: Any
) -> dict[str, Any]:
    """Each feature's contrast, in the order of the page: those of "Did I image enough?", the
    readout's own when it is the only feature, else (no feature has an interval) made here."""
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
    return dict(zip(names, feature_contrasts(objects, fovs, names, setup), strict=True))


def _in_repeats(contrast: Any) -> bool:
    """Whether ``contrast`` compares within biological repeats; else over the whole table (no
    repeat is named, or they could not be paired with the control's)."""
    return contrast.settings.get("repeat_col") is not None


def _true(value: Any) -> bool:
    """Whether a verdict of the tests is true; False when it is missing."""
    return bool(pd.notna(value) and value)


def _donors(result: Any) -> dict[Any, Any]:
    """The test for different donors of each feature and condition (``unpaired_contrast``)."""
    unpaired = result.results.get("unpaired")
    rows = () if unpaired is None else unpaired.tests.itertuples()
    return {(r.feature, identity_key(r.condition)): r for r in rows}


def _feature_pairs(result: Any, contrasts: Mapping[str, Any]) -> Iterator[_Pair]:
    """Every feature and condition with the verdict of the table across repeats, or of the test
    for different donors."""
    frame, donors = across_frame(result), _donors(result)
    tests = getattr(result.discovery, "tests", pd.DataFrame())
    tested = {(r.feature, identity_key(r.condition)): r for r in tests.itertuples()}
    verdicts = {(r.feature, identity_key(r.condition)): r for r in frame.itertuples()}
    for feature, contrast in contrasts.items():
        paired = _in_repeats(contrast)
        plan = contrast.plan.set_index("condition") if len(contrast.plan) else pd.DataFrame()
        for (condition, control), rows in contrast.table.groupby(
            ["condition", "control_condition"], sort=False
        ):
            both = rows["mean"].notna() & rows["control_mean"].notna()
            rows = rows[~rows["status"].map(lacks_control) & both & paired]
            key = (feature, identity_key(condition))
            alone_tested, candidate = tested.get(key), None
            if alone_tested is not None and pd.notna(alone_tested.p_cells):
                candidate = _true(alone_tested.passes)
            if (own := donors.get(key)) is not None:
                sides = int(own.n_condition), int(own.n_control)
                good = alone_tested is not None and _true(alone_tested.confirmed)
                shown = good, bool(pd.notna(own.p))
                empty = feature, FEATURE, condition, control, rows.iloc[:0], 0
                yield _Pair(*empty, *shown, False, np.nan, own.p, candidate, sides, own.code)
                continue
            test = verdicts.get(key)
            needed = np.nan
            if condition in plan.index:
                alone, together = plan.loc[condition, ["repeats_needed", "repeats_needed_all"]]
                needed = float(alone if pd.isna(together) else together)
            way = np.sign(rows["mean"] - rows["control_mean"])
            yield _Pair(
                feature,
                FEATURE,
                condition,
                control,
                rows,
                len(rows),
                paired and test is not None and test.verdict == CONFIRMED,
                paired and test is not None and pd.notna(test.p),
                bool(len(rows)) and way.nunique() == 1 and bool((way != 0).all()),
                needed,
                np.nan if test is None else test.p,
                candidate,
            )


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


def _answer(pair: _Pair, repeats: pd.DataFrame, in_fields: bool) -> dict[str, Any]:
    """One row of ``ResultAnswers.table``: the rules of ``result_rules`` on the ``repeats``."""
    known = repeats[repeats["shows"] != rules.NOT_JUDGED]
    n = len(known)
    difference = float((known if n else repeats)["difference"].mean())
    moves = rules.movement(known["fields_se"]) if in_fields else np.nan
    expected = rules.expected_movement(moves, n)
    limit = rules.stable_limit(difference) if np.isfinite(difference) else np.nan
    sides = repeats[["wells", "control_wells"]].to_numpy()
    wells = int(sides.min()) if len(repeats) else 0
    imaged = rules.imaged_answer(expected, difference, pair.reproducible, wells)
    judged = imaged != rules.NOT_JUDGED
    fields = float(known["fields_per_well"].mean()) if n else np.nan
    needs = rules.fields_for(fields, expected, limit) if judged else np.nan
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
        "p": pair.p,
        "candidate": pair.candidate,
        "moves_by": moves,
        "moves_by_expected": expected,
        "stable_limit": limit,
        "stable_now": bool(moves <= limit),
        "stable": bool(expected <= limit),
        "close_to_limit": bool(abs(expected - limit) < rules.NEAR * limit),
        "imaged": imaged,
        "imaged_reason": "" if judged else _why_not_judged(pair, repeats, in_fields),
        "fields_per_well": fields,
        "fields_needed": np.inf if needs > rules.PRACTICAL * fields else needs,
        "wells": wells,
        "result": result,
        "seen": int(shows.isin((rules.HIGHER, rules.LOWER)).sum()),
        "higher": int((shows == rules.HIGHER).sum()),
        "lower": int((shows == rules.LOWER).sum()),
        "same_direction": pair.same,
        "large_ruled_out": rules.large_ruled_out(repeats),
        "advice": "; ".join(advice),
        "repeats_needed": pair.needed if enough else np.nan,
        "more_repeats": rules.more_repeats(pair.needed, pair.held) if enough else np.nan,
        "repeats_guide": rules.repeats_guide(pair.held, pair.needed),
        "follow": follow,
        "follow_first": follow == rules.FOLLOW_FIRST,
    }


def _need(about: str, feature: str = "", **numbers: Any) -> dict[str, Any]:
    """One row of ``ResultAnswers.needs``; what it is not about stays NaN (counts: 0)."""
    empty = dict.fromkeys(
        ("fields_per_well", "fields_per_condition", "repeats", "have_fields", "have_repeats"),
        np.nan,
    )
    return {"about": about, "feature": feature, **empty, "now": 0, "results": 0, "of": 0,
            "reason": "",
            **numbers}  # fmt: skip


def _fields_need(about: str, table: pd.DataFrame, limits: pd.Series) -> dict[str, Any]:
    """The fields in each well with which every result moves by its limit or less, among those
    that at most ``PRACTICAL`` times the fields of now can settle."""
    judged = table[table["imaged"] != rules.NOT_JUDGED]
    if not len(judged):
        return _need(about, of=len(table), reason=_first_reason(table))
    columns = judged[["fields_per_well", "moves_by_expected"]].assign(limit=limits[judged.index])
    fields = pd.Series([rules.fields_for(*row) for row in columns.to_numpy(float)], judged.index)
    within = fields[fields <= rules.PRACTICAL * judged["fields_per_well"]]
    have = float(judged["fields_per_well"].mean())
    if not len(within):
        why = f"more than {rules.PRACTICAL} times the fields of now"
        return _need(about, have_fields=have, of=len(judged), reason=why)
    # Never fewer than the report can judge: MIN_FIELDS for a condition in each repeat.
    least = np.ceil(rules.MIN_FIELDS / max(int(judged["wells"].min()), 1))
    needed = max(float(within.max()), float(least))
    now = int((judged["moves_by_expected"] <= columns["limit"]).sum())
    counts = {"now": now, "results": len(within), "of": len(judged)}
    return _need(about, fields_per_well=needed, have_fields=have, **counts)


def _first_reason(table: pd.DataFrame) -> str:
    """Why no result of ``table`` can be judged: the reason most of them have."""
    return str(table["imaged_reason"].mode().iloc[0])


def _precise_need(now: pd.DataFrame | None, readout: str) -> dict[str, Any]:
    """The fields in the well that needs most for a precise mean of the readout
    (``_precision_now``)."""
    about = "mean of each well"
    mine = None if now is None else now[now["feature"] == readout]
    if mine is None or not len(mine):
        return _need(about, reason="no precision rule for the mean")
    have = float(mine["fields"].mean())
    judged = mine[mine["error"].notna() & (mine["filled"] >= rules.MIN_FIELDS)]
    known = judged[~np.isinf(judged["needs"])]
    if not len(known):
        why = f"fewer than {rules.MIN_FIELDS} fields" if not len(judged) else "too many fields"
        return _need(about, readout, have_fields=have, of=len(mine), reason=f"{why} in every well")
    needed = float(known["needs"].fillna(known["fields"]).max())
    counts = {"now": int(judged["needs"].isna().sum()), "results": len(known), "of": len(mine)}
    return _need(about, readout, fields_per_well=needed, have_fields=have, **counts)


def _repeats_need(table: pd.DataFrame) -> list[dict[str, Any]]:
    """How many differences are reproducible with more repeats: those of now and those whose
    plan asks for no more (4 in 5 chance, ``repeat_plan``)."""
    about = REPRODUCIBLE
    have = int(table["repeats"].max())
    if not have:
        return [_need(about, of=len(table), reason=_first_reason(table))]
    now = int((table["result"] == rules.REPRODUCIBLE).sum())
    if have < MIN_REPEATS:
        why = f"at least {MIN_REPEATS} repeats are needed"
        return [_need(about, repeats=MIN_REPEATS, have_repeats=have, of=len(table), reason=why)]
    wanted = table[table["advice"].str.contains(rules.MORE_REPEATS, regex=False)]
    needed = wanted["repeats_needed"].dropna()
    left = table[table["result"].ne(rules.REPRODUCIBLE) & table["advice"].ne(rules.ONE_VALUE)]
    if len(left) and left["repeats_needed"].isna().all():
        whole = left["kind"].eq(WHOLE).all()
        why = rules.NO_PLAN if whole else _first_reason(left) or "the repeats vary too much"
        counts = {"now": now, "results": now, "of": len(table)}
        return [_need(about, have_repeats=have, reason=why, **counts)]
    rows = []
    for repeats in sorted({min(have * times, MOST_PLANNED) for times in TIMES}):
        if repeats > have:
            counts = {
                "now": now,
                "results": now + int((needed <= repeats).sum()),
                "of": len(table),
            }
            rows.append(_need(about, repeats=repeats, have_repeats=have, **counts))
    return rows or [_need(about, have_repeats=have, now=now, results=now, of=len(table))]


def _needs(
    table: pd.DataFrame,
    results: Mapping[str, Any],
    fovs: pd.DataFrame,
    setup: Any,
    in_fields: bool,
) -> pd.DataFrame:
    """The rows of "If you care about ..." (``ResultAnswers.needs``)."""
    rows = []
    if len(table):
        fine = pd.Series(rules.FINE_SD, table.index)
        rows.append(_fields_need("differences seen now", table, table["stable_limit"]))
        rows.append(_fields_need("smaller differences", table, fine))
    if setup.readout is not None:
        rows.append(_precise_need(results.get("precision_now"), setup.readout))
    if len(table):
        rows += _repeats_need(table)
    imaged = fovs.groupby(CONDITION_COLUMN).size().min() if CONDITION_COLUMN in fovs else len(fovs)
    detect = fovs_to_detect(RARE_SHARE, RARE_CHANCE, RARE_FIELDS)
    rows.append(_need("rare cells", fields_per_condition=detect, have_fields=float(imaged)))
    if not in_fields:  # without fields, only the row of the repeats can have an answer
        rows = [
            r
            if r["about"] == REPRODUCIBLE
            else _need(r["about"], r["feature"], reason=rules.SINGLE_VALUES)
            for r in rows
        ]
    return pd.DataFrame(rows)


def answers_in_report(
    results: Mapping[str, Any], objects: pd.DataFrame, fovs: pd.DataFrame, setup: Any
) -> ResultAnswers:
    """The answers of a report from its filled ``results`` and the tables it read."""
    result = Report(dict(results), None, setup, version="")  # the version is slow to look up
    in_fields = not rows_are_units(objects, fovs)
    contrasts = _contrasts_of(results, objects, fovs, setup)
    rows, repeats = [], []
    refused = unpaired_code(getattr(results.get("contrast"), "settings", None)) or ""
    if refused == UNPAIRED:  # the repeats are known: none holds both
        refused = ""
    whole = _whole_pairs(results.get("whole_table"), setup.comparisons is not None)
    for pair in [*_feature_pairs(result, contrasts), *whole]:
        if not pair.held and pair.donors is None:
            pair = pair._replace(refused=refused)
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
    return ResultAnswers(table, held, _needs(table, results, fovs, setup, in_fields), settings)


__all__ = ["answers_in_report"]
