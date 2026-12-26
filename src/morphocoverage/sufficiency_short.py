"""The short form of the sufficiency report: the rules in one table, the novelty in a few lines.

``SufficiencyReport.summary()`` (``detail="short"``) states, across the
analysis groups at once:

- **Did I sample enough?** One row per rule, by its readable name
  (``_style.rule_label``): in how many groups its own threshold was met by
  the acquired fields, and after how many fields it was first met in the
  recorded order (the range over groups) and in the random orders (the
  median of the groups' medians, with the lowest 10% point to the highest 90%
  point of any group). With rules that differ between groups, one table per
  group.
- **Would one more field show something new?** The chance and its nominal
  bound, the states not yet seen, the states seen in few fields and the
  fields still needed, each as one line over the groups (ranges, and the
  groups that differ by name).
- **Every caveat once**, as a ⚠️ line at the end: the rules' own cautions
  (a caution alike in several groups but for its numbers becomes one line
  with each number as a range, ``_style.merge_numbers``), what every stop
  rests on (the order check or the random-sample assumption), and what every
  novelty bound assumes.

``rule_tallies`` gives the per-rule counts the report's status reads
(``retrospective.report_status``). The full form, every number group by
group, is ``sufficiency_full``; the sentences per group and rule are the
``answer`` columns (``sufficiency_text``).
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ._caveats import assumption, caveat_lines, is_assumption
from ._style import (
    among,
    group_columns,
    group_label,
    low_to_high,
    merge_numbers,
    number_pattern,
    rule_label,
    span,
    table,
    wrap,
)
from ._wording import count, listing, number, percent, plural, rows_of
from .order_check import order_caveat
from .schema import observation_words
from .sufficiency_null import split_uninformative, uninformative_sentence
from .sufficiency_text import NAME_THE_REPEAT, no_repeat_named, not_reached

_MET = ("yes", "target reached")


def _group(row: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {key: row[key] for key in keys}


def _present(value: Any) -> bool:
    """Whether a table cell holds a value (not None, NaN or <NA>)."""
    return (
        value is not None
        and value is not pd.NA
        and not (isinstance(value, float) and pd.isna(value))
    )


def _span(values: Sequence[float], format_one: Any = number) -> str:
    """``8`` or ``3 to 5``; ``4%`` or ``0 to 20%`` for ``percent`` (``_style.span``)."""
    return span(values, "percent" if format_one is percent else "number")


def _warning_list(row: Mapping[str, Any]) -> list[str]:
    """A rule's cautions one by one (the ``warning_list`` of a ``final`` row)."""
    return list(row["warning_list"])


def _data_warnings(row: Mapping[str, Any]) -> list[str]:
    """A rule's cautions about these data: its warnings but the standing assumptions it
    states beside every value (``_style.Assumption``), which never raise a status."""
    return [text for text in _warning_list(row) if not is_assumption(text)]


def _ever_met(stops: pd.DataFrame, row: Mapping[str, Any], keys: Sequence[str]) -> bool:
    """Whether any replayed order of this group met this rule's criterion."""
    if stops.empty:
        return False
    own = rows_of(stops, {**_group(row, keys), "config_id": row["config_id"]})
    return bool((own["orders"] > own["never_stopped"]).any())


# How the mean-precision rules are named (``_rule_names``), and the one per field.
_PRECISION, _PER_FIELD = "mean-precision rule, per ", "mean-precision rule, per field"
NOT_JUDGED = "not judged"  # in place of "no" for a rule that waits for more fields


def awaits_fields(row: Mapping[str, Any]) -> bool:
    """Whether a rule could not judge this group yet (a row of the ``final`` table)."""
    waits, reason = row["verdict"] == "continue", row.get("insufficient_reason")
    return bool(waits and isinstance(reason, str) and reason)


def rule_tallies(report: Any) -> list[dict[str, Any]]:
    """Per rule (first-seen order): its label and in how many groups it was met, undefined,
    met and then lost, carried a caution of its own or was flagged by the order check.

    ``data_rule`` is false for a fixed amount of effort (fields, objects, area),
    whose "met" says its target was reached, not that the data were enough.
    """
    enough, final, keys = report.enough, report.final, list(report.group_cols)
    if enough.empty:
        return []
    unit = getattr(report, "observation_unit", None)
    tallies = []
    for config, rows in enough.groupby("config_id", sort=False):
        own = final[final["config_id"].eq(config)] if len(final) else final
        effort = bool(own["effort_rule"].any()) if "effort_rule" in own else False
        first = rows.iloc[0]
        met = rows["sampled_enough"].isin(_MET)
        warned = flagged = lost = waiting = 0
        for _, row in own.iterrows():
            waiting += awaits_fields(row)
            stopped = row["verdict"] == "stop"
            warned += bool(stopped and _data_warnings(row))
            flagged += bool(stopped and _flagged(row))
            lost += bool(row["verdict"] == "continue" and _ever_met(report.stops, row, keys))
        tallies.append(
            {
                "config_id": config,
                "label": rule_label(first, unit),
                "data_rule": not effort,
                "groups": len(rows),
                "met": int(met.sum()),
                "undefined": int(rows["sampled_enough"].eq("undefined").sum()),
                "waiting": waiting,
                "lost": lost,
                "warned": warned,
                "flagged": flagged,
            }
        )
    return tallies


def several_per_field(report: Any) -> bool:
    """Whether the fields of ``report`` hold more than one observation each."""
    final = report.final
    if not len(final):
        return False
    one = final[final["config_id"].eq(final["config_id"].iloc[0])]
    return bool(one["n_observations"].sum() > one["n_fovs"].sum())


def answering_first(tallies: list[dict[str, Any]], several: bool) -> list[dict[str, Any]]:
    """The rules on the data that say how precise a mean is, of ``tallies`` (``rule_tallies``),
    the one that answers first: with ``several`` observations per field the mean-precision rule
    per field, then the one per observation, which takes fields that differ as alike (owner, 26
    December 2026); else the first rule alone. A rule undefined in every group says nothing."""
    defined = [t for t in tallies if t["data_rule"] and t["undefined"] < t["groups"]]
    fields = [t for t in defined if t["label"].startswith(_PER_FIELD)]
    if not several or not fields:
        return defined[:1]
    others = [t for t in defined if t["label"].startswith(_PRECISION) and t not in fields]
    return [*fields[:1], *others[:1]]


def _flagged(row: Mapping[str, Any]) -> bool:
    """Whether the order check flagged the group's fields for this rule's stop."""
    flagged = row.get("order_flagged")
    if isinstance(flagged, bool):
        return flagged
    caution = row.get("order_caution")
    return isinstance(caution, str) and caution.startswith("caution:")


def _stops_cell(stops: pd.DataFrame, config: str, kind: str, groups: int) -> str | None:
    """Where one kind of order first met the rule, over the groups; ``None`` if not replayed."""
    rows = stops[stops["config_id"].eq(config) & stops["order_kind"].eq(kind)]
    if rows.empty:
        return None
    met = rows["orders"] - rows["never_stopped"]
    reached = rows[met > 0]
    if reached.empty:
        return not_reached(rows)
    if kind == "recorded":
        text = _span(reached["stop_fov_median"])
        return text if len(reached) == groups else f"{text} ({len(reached)} of {groups})"
    median = statistics.median(reached["stop_fov_median"].astype(float))
    text = (
        f"{number(median)} ("
        + low_to_high(number(reached["stop_fov_p10"].min()), number(reached["stop_fov_p90"].max()))
        + ")"
    )
    total, stopped = int(rows["orders"].sum()), int(met.sum())
    if stopped == total:
        return text
    # Some orders never met it: said first, the fields only for those that did (audit).
    that = "the order" if stopped == 1 else f"the {stopped}"
    return f"never in {total - stopped} of {total} orders; {text} in {that} that met it"


def met_count(tally: Mapping[str, Any], word: str | None = None) -> str:
    """In how many groups a rule was met, of the groups it could judge: "0 of 27 judged; 12
    too few fields; 1 undefined" (audit 10, owner, 2026-10-06), so the groups too small to
    judge are never read as groups where the rule was not met; "3 of 40" when every group
    was judged; "none judged; 4 too few fields" when no group could be. ``word`` names the
    groups ("0 of 27 wells judged")."""
    waiting, undefined = int(tally.get("waiting", 0)), int(tally["undefined"])
    judged = tally["groups"] - waiting - undefined
    of = str(judged) if word is None else count(judged, word)
    if not waiting and not undefined:
        return f"{tally['met']} of {of}"
    parts = [f"{tally['met']} of {of} judged" if judged else "none judged"]
    if waiting:
        parts.append(f"{waiting} too few fields")
    if undefined:
        parts.append(f"{undefined} undefined")
    return "; ".join(parts)


def _met_cell(report: Any, tally: dict[str, Any]) -> str:
    """Where the rule was met: the answer itself with one group, else the count of groups."""
    if tally["groups"] == 1:
        one = report.enough[report.enough["config_id"].eq(tally["config_id"])]
        return NOT_JUDGED if tally["waiting"] else str(one["sampled_enough"].iloc[0])
    return "not defined here" if tally["undefined"] == tally["groups"] else met_count(tally)


def _rules_table(report: Any, tallies: list[dict[str, Any]], indent: int) -> list[str]:
    """The rules across groups: met in, first met after (recorded; random orders)."""
    groups = max(t["groups"] for t in tallies)
    kinds = [k for k in ("recorded", "permuted") if k in set(report.stops.get("order_kind", []))]
    header = [
        "rule",
        "met with the fields that hold observations"
        if report.fovs_from_observations
        else "met with the fields acquired",
        *(("fields when first met",) if "recorded" in kinds else ()),
    ]
    if "permuted" in kinds:
        header.append("fields needed in random orders: median (10 to 90%)")
    rows = []
    for tally in tallies:
        cells = [tally["label"], _met_cell(report, tally)]
        cells += [_stops_cell(report.stops, tally["config_id"], k, tally["groups"]) for k in kinds]
        rows.append(cells)
    where = "the group" if groups == 1 else f"{groups} groups"
    pad = " " * indent
    lines = [f"{pad}Each rule by its own threshold (not a held-out check), in {where}:"]
    lines.append(table(rows, header, indent=indent + 2))
    if kinds:
        spreads = []
        if groups > 1 and "recorded" in kinds:
            spreads.append("recorded: the range over groups")
        if groups > 1 and "permuted" in kinds:
            spreads.append(
                "random: the median of the groups' medians, 10 to 90% from the lowest to the "
                "highest group"
            )
        first = (
            ["Fields when first met: in the order acquired, when it first said enough"]
            if "recorded" in kinds
            else ["Fields when first met in random orders"]
        )
        text = "; ".join([*first, *spreads])
        lines.append(wrap(f"{text}.", indent, hang=indent + 2))
    if no_repeat_named(report):
        lines.append(wrap(NAME_THE_REPEAT, indent, hang=indent + 2))
    return lines


def _labels(rows: pd.DataFrame, keys: Sequence[str], limit: int = 3) -> str:
    """The groups of ``rows`` by their labels, ``listing`` style."""
    return listing([group_label(_group(row, keys)) for _, row in rows.iterrows()], limit=limit)


def _novelty_lines(report: Any, target: float | None) -> tuple[list[str], list[str]]:
    """The next-field answers over the groups, and the caveats they rest on."""
    frame, keys = report.next_fov, list(report.group_cols)
    if frame.empty:
        return [], []
    groups = len(frame)
    lines, cautions = [], []
    estimable = frame[frame["chance_new"].map(_present)]
    missing = frame[~frame["chance_new"].map(_present)]
    if len(missing):
        reasons = listing(sorted({str(r) for r in missing["reason"]}))
        lines.append(f"Not estimable in {among(len(missing), groups)}: {reasons}.")
    estimable, silent = split_uninformative(estimable)
    said = uninformative_sentence(silent, groups)
    if said:
        lines.append(said)
    if estimable.empty:
        return lines, cautions
    confidence = percent(float(estimable["confidence"].iloc[0]))
    lines.append(_one_more_field(estimable, groups, keys, confidence))
    unseen = _span(estimable["unseen_state_max_frequency"], percent)
    lines.append(
        f"Not yet seen: a state no field has shown is in at most {unseen} of fields "
        f"({confidence} confidence); rarer states can remain."
    )
    technical = _technical_lines(estimable, groups, confidence)
    lines += technical
    lines += _few_lines(estimable, keys, confidence)
    if target is not None:
        # The fields still needed are projections: the full form gives them, the short form
        # points there (they read as a plan, not as what these fields showed).
        lines.append(
            "How many more fields would rule out unseen states, or bring the next-field bound "
            f"below {percent(target)}, is in the full report (report_full.txt)."
        )
    return lines, _novelty_cautions(report, estimable, groups, target, bool(technical))


def _one_more_field(
    estimable: pd.DataFrame, groups: int, keys: Sequence[str], confidence: str
) -> str:
    """The fields that showed a state counted as new, the chance and the next-field bound."""
    bound = _span(estimable["chance_new_at_most"], percent)
    new = estimable[estimable["fovs_with_new"].astype(int) > 0]
    if new.empty:
        where = "" if groups == 1 else f", in {among(len(estimable), groups)}"
        return (
            f"One more field: no field showed a state counted as new{where}; nominal "
            f"{confidence} bound for the next field {bound}."
        )
    if groups == 1:
        shown = count(int(new["fovs_with_new"].iloc[0]), "field")
        return (
            f"One more field: {shown} showed a state counted as new; chance "
            f"{percent(new['chance_new'].max())}, nominal {confidence} bound {bound}."
        )
    named = listing(
        [
            f"{group_label(_group(row, keys))} ({count(int(row['fovs_with_new']), 'field')})"
            for _, row in new.iterrows()
        ],
        limit=3,
    )
    return (
        f"One more field: fields with a state counted as new in "
        f"{among(len(new), len(estimable))}: {named}; chance up to "
        f"{percent(new['chance_new'].max())}, nominal {confidence} bound {bound}."
    )


def _technical_lines(estimable: pd.DataFrame, groups: int, confidence: str) -> list[str]:
    """Where groups pool technical repeats, the bound on a state none of them showed."""
    shares = estimable.get("unseen_state_max_technical_share")
    technical = estimable[shares.map(_present)] if shares is not None else estimable.iloc[:0]
    if not len(technical):
        return []
    share = _span(technical["unseen_state_max_technical_share"], percent)
    return [
        (
            f"Pooled technical repeats ({among(len(technical), groups)}): a state none of them "
            f"showed is in at most {share} of technical repeats ({confidence} confidence)."
        )
    ]


def _novelty_cautions(
    report: Any, estimable: pd.DataFrame, groups: int, target: float | None, pooled: bool
) -> list[str]:
    """The caveats of the next-field answers: what the bounds assume, technical repeats
    pooled, a target claimed at a fixed number of fields, states never counted, fields
    without observations."""
    cautions = [
        assumption(
            "the next-field bound is approximate: the leave-one-field-out outcomes share their "
            "reference fields"
        ),
        assumption(
            "the novelty bounds treat fields as independent, representative draws: neighbouring "
            "fields acquired in a raster over patchy states make them too low"
        ),
    ]
    if pooled:
        cautions.append(
            "fields of one technical repeat are not independent of each other: where a group pools "
            "technical repeats, the field bound is optimistic"
        )
    if target is not None:
        cautions.append(
            assumption(
                "every novelty bound holds at a number of fields fixed in advance, not at the "
                "first field where it passes: stopping there is premature more often than "
                f"{percent(1 - float(estimable['confidence'].iloc[0]))} of the time"
            )
        )
    m = estimable["min_novel_observations"].dropna()
    words = observation_words(report)[1]
    if len(m) and int(m.max()) > 1:
        cautions.append(
            assumption(
                f"a state carried by fewer than {int(m.max())} similar {words} per field is "
                "never counted, however many fields hold it"
            )
        )
    # Said only where known: unknown (<NA>, a rebuilt FOV table) is not none (#688).
    empty = estimable[estimable["fovs_without_observations"].astype("Int64").gt(0).fillna(False)]
    if len(empty):
        cautions.append(
            f"in {among(len(empty), groups)} the field counts include fields without "
            "observations, which cannot show a state"
        )
    return cautions


def _few_lines(frame: pd.DataFrame, keys: Sequence[str], confidence: str) -> list[str]:
    """States seen in few fields: which groups hold one, and what seeing one again takes."""
    if "few_fovs" not in frame or not frame["few_fovs"].map(_present).any():
        return []
    rows = frame[frame["fovs_with_state_in_few"].map(_present)]
    few = int(frame["few_fovs"].dropna().iloc[0])
    lines = []
    unjudged = len(frame) - len(rows)
    if unjudged:
        lines.append(f"Seen in few fields: not estimable in {among(unjudged, len(frame))}.")
    if rows.empty:
        return lines
    fewest = int(rows["fewest_recurrent_fovs"].min())
    span = f"{fewest}" if fewest == few else f"{fewest} to {few}"
    holding = rows[rows["fovs_with_state_in_few"].astype(int) > 0]
    single = len(rows) == 1
    if holding.empty:
        who = "no field holds" if single else "no group holds"
        lines.append(f"Seen in few fields: {who} a state seen in only {span} fields.")
        return lines
    who = (
        f"{count(int(holding['fovs_with_state_in_few'].iloc[0]), 'field')} hold"
        if single
        else f"{among(len(holding), len(rows))} hold"
    )
    where = "" if single else f" ({_labels(holding, keys)})"
    lines.append(
        f"Seen in few fields: {who} a state seen in only {span} fields{where}; look at those "
        "fields before calling the sample settled."
    )
    return lines


def uniformity_assumption(label: str, unit: str) -> str:
    """The standing assumption of a rule that treats ``unit`` observations as independent
    (``rule_tallies``' label), as the rules' text and the HTML page state it."""
    return assumption(
        f"{label} treats {plural(unit)} as independent: it assumes a spatially uniform sample"
    )


# The mean-precision rule per field with its upper-95 SD: its bound is a bootstrap of whole fields.
_FIELD_BOUND = "scalar_precision_fov_upper95"


def field_bound_assumption(label: str, own: pd.DataFrame) -> str | None:
    """The simulated coverage of the per-field upper-95 bound (``_averaging_cv``), when ``own``
    (a rule's rows of the final table) are that rule's; ``None`` otherwise (owner, 2026-10-05)."""
    if "strategy" not in own or not own["strategy"].astype(str).str.startswith(_FIELD_BOUND).any():
        return None
    return assumption(
        f"{label}: in simulations its upper bound, a bootstrap of whole fields, covered the true "
        "averaging error about 85 to 95% of the time with uneven field sizes and 93 to 99% "
        "with Poisson sizes"
    )


def _rule_cautions(
    report: Any, tallies: list[dict[str, Any]], name_groups: bool = False
) -> list[str]:
    """Each rule's cautions once over the groups, then what every stop rests on;
    ``name_groups`` names the groups a caution holds in when it is not all of them."""
    final, keys = report.final, list(report.group_cols)
    if final.empty:
        return []
    unit = getattr(report, "observation_unit", None) or "object"
    cautions, stops = [], []
    for tally in tallies:
        config, label = tally["config_id"], tally["label"]
        own = final[final["config_id"].eq(config)]
        groups = len(own)
        if not tally["data_rule"]:
            cautions.append(
                assumption(
                    f"{label}: a fixed amount of effort reaching its target says nothing about "
                    "what the data show"
                )
            )
        if own["assumes_spatial_uniformity"].astype(bool).any():
            cautions.append(uniformity_assumption(label, unit))
        if bound := field_bound_assumption(label, own):
            cautions.append(bound)
        cautions += _warning_cautions(label, own, keys, name_groups)
        undefined = own[own["verdict"].isna()]["undefined_reason"].dropna().astype(str)
        waiting = own[own["verdict"].eq("continue")]["insufficient_reason"].dropna().astype(str)
        for reasons, what in ((waiting, "cannot be judged yet"), (undefined, "is undefined")):
            reasons = [r for r in reasons if r]
            if reasons:
                alike: dict[str, list[str]] = {}
                for reason in sorted(set(reasons)):
                    alike.setdefault(number_pattern(reason), []).append(reason)
                cautions.append(
                    f"{label} {what} in {among(len(reasons), groups)}: "
                    f"{listing([merge_numbers(texts) for texts in alike.values()])}"
                )
        if tally["lost"]:
            cautions.append(
                f"{label} was met and then lost as more fields arrived, in "
                f"{among(tally['lost'], groups)}"
            )
        stops += _order_cautions(report, own, keys)
    return cautions + _stop_cautions(stops)


def _warning_cautions(
    label: str, own: pd.DataFrame, keys: Sequence[str], name_groups: bool
) -> list[str]:
    """A rule's warnings, each kind once with the groups it holds in (named when asked and
    not all of them), its numbers merged."""
    found: dict[str, list[tuple[str, str]]] = {}
    for _, row in own.iterrows():
        for text in _warning_list(row):
            where = group_label(_group(row, keys))
            found.setdefault(number_pattern(text), []).append((where, text))
    cautions = []
    groups = len(own)
    for pairs in found.values():
        where = among(len(pairs), groups)
        if name_groups and len(pairs) < groups:
            where += f" ({listing([w for w, _ in pairs], limit=5)})"
        merged = f"{label}, in {where}: {merge_numbers([t for _, t in pairs])}"
        standing = all(is_assumption(t) for _, t in pairs)
        cautions.append(assumption(merged) if standing else merged)
    return cautions


def _order_cautions(report: Any, own: pd.DataFrame, keys: Sequence[str]) -> list[tuple[str, str]]:
    """The order check's caution of each group where the rule stopped or was ever met."""
    stops = []
    for _, row in own.iterrows():
        text = row.get("order_caution")
        if (
            isinstance(text, str)
            and text
            and (row["verdict"] == "stop" or _ever_met(report.stops, row, keys))
        ):
            stops.append((group_label(_group(row, keys)), text))
    return stops


def _stop_cautions(stops: list[tuple[str, str]]) -> list[str]:
    """What the stops rest on, once per kind of sentence, with the groups it concerns."""
    groups = list(dict.fromkeys(label for label, _ in stops))
    by_kind: dict[str, list[tuple[str, str]]] = {}
    for label, text in stops:
        by_kind.setdefault(number_pattern(text), []).append((label, text))
    lines = []
    for pairs in by_kind.values():
        text = merge_numbers([t for _, t in pairs])
        mine = list(dict.fromkeys(label for label, _ in pairs))
        if text.startswith("caution: "):
            flagged = text.removeprefix("caution: ")
            lines.append(f"order check in {listing(mine, limit=3)}: {flagged}")
            continue
        caveat = order_caveat(text)
        where = "" if len(mine) == len(groups) else f" in {listing(mine, 3)}"
        if text.startswith("treats"):
            caveat = caveat.replace("so every stop", f"so every stop{where}", 1)
        elif where:
            caveat = type(caveat)(f"{listing(mine, 3)}: {caveat}")
        lines.append(caveat)
    return lines


def short_parts(
    report: Any, target: float | None = None, indent: int = 0
) -> tuple[list[str], list[str]]:
    """The short form's lines (wrapped under ``indent``) and its caveats, apart, so a report
    can put the caveats of several analyses together at the end of one section."""
    keys = list(report.group_cols)
    target = target if target is not None else getattr(report, "novelty_target", None)
    pad = " " * indent
    lines = [f"{pad}Analysis groups: {group_columns(keys)}."] if keys else []
    tallies = rule_tallies(report)
    if tallies:
        lines += _rules_table(report, tallies, indent)
    novelty, novelty_cautions = _novelty_lines(report, target)
    lines += [wrap(line, indent, hang=indent + 2) for line in novelty]
    definition = _new_in_short(report)
    if definition and novelty:
        lines.append(wrap(definition, indent, hang=indent + 2))
    return lines, [*_rule_cautions(report, tallies), *novelty_cautions]


def _new_in_short(report: Any) -> str | None:
    """What counts as new, in one plain line: its exact definition is the full form's."""
    if not report.novelty_definition:
        return None
    frame = report.next_fov
    m = frame["min_novel_observations"].dropna() if "min_novel_observations" in frame else []
    words = observation_words(report)[1]
    least = f"at least {int(max(m))} similar {words}" if len(m) else f"similar {words}"
    others = frame["min_other_fovs"].dropna() if "min_other_fovs" in frame else []
    few = int(max(others)) if len(others) else 1
    shown = "no other field shows" if few == 1 else f"fewer than {few} other fields show"
    if len(m) and int(max(m)) == 1:  # one observation per field (plan v2): a field's own
        unit = observation_words(report)[0]
        least = f"{'an' if unit[:1] in 'aeiou' else 'a'} {unit}"
    return f"'New': {least} that {shown}; the exact definition is in the full report."


def short_summary(report: Any, target: float | None = None) -> str:
    """The short form of a ``SufficiencyReport`` (see the module)."""
    lines, cautions = short_parts(report, target)
    return "\n".join([*lines, *caveat_lines(cautions, indent=0)])


__all__ = [
    "answering_first",
    "field_bound_assumption",
    "met_count",
    "rule_tallies",
    "several_per_field",
    "short_parts",
    "short_summary",
    "uniformity_assumption",
]
