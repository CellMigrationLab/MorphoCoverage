"""In how many groups each rule was met (private): the counts that the short sufficiency report
(``sufficiency_short``), the status of "Did I sample enough?" and the page read alike, and which
rule answers first."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ._caveats import is_assumption
from ._style import rule_label
from ._wording import rows_of

_MET = ("yes", "target reached")

# How the mean-precision rules are named (``_rule_names``), and the one per field.
_PRECISION, _PER_FIELD = "mean-precision rule, per ", "mean-precision rule, per field"


def _group(row: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {key: row[key] for key in keys}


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


def undefined_rules(report: Any) -> list[str]:
    """The rules that did not apply to any group (one per object, on tracks); none without a
    ``report``."""
    tallies = rule_tallies(report) if report is not None else []
    return [t["label"] for t in tallies if t["groups"] and t["undefined"] == t["groups"]]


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


__all__ = [
    "answering_first",
    "awaits_fields",
    "rule_tallies",
    "several_per_field",
    "undefined_rules",
]
