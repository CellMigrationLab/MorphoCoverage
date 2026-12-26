"""What the reader must know beside the answer to "Do the conditions differ?" (private; owner,
26 December 2026). Words only: no test, number or marker changes.

- ``copies_first``: a condition is called different and fields of that comparison may be copies
  of each other (the integrity's findings on pairs of fields): look at them first.
- ``two_fields``: with one biological repeat and one field a side, a candidate may be a
  difference between two fields.
- ``with_verdict_notes``: both at the end of the one-line answer ("At a glance").

``_html_cards`` says both beside each condition too.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._style import Status
from .._wording import listing
from ..metadata import CONDITION_COLUMN
from ..sampling_unit.reading_text import CONFIRMED, condition_readings, one_repeat

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport

TWO_FIELDS = "this may be a difference between two fields"


def _pairs(rows: Any) -> dict[str, set[str]]:
    """Each condition of ``rows`` with its controls."""
    found: dict[str, set[str]] = {}
    # The whole-table tests name their control "control".
    control_col = "control_condition" if "control_condition" in rows else "control"
    for condition, control in zip(rows["condition"], rows[control_col], strict=True):
        found.setdefault(str(condition), set()).add(str(control))
    return found


def _called_different(results: Mapping[str, Any]) -> dict[str, set[str]]:
    """The conditions called different, each with its controls: on a feature, on a whole table
    or on the readout; every condition compared when the answer rests on another test."""
    tables = []
    discovery, contrast = results.get("discovery"), results.get("contrast")
    if discovery is not None:
        tests = discovery.tests
        tables.append(tests[tests["confirmed"].fillna(False).astype(bool)])
    if results.get("whole_table") is not None:
        tables.append(results["whole_table"].significant())
    if contrast is not None:
        readings = condition_readings(contrast)
        tables.append(readings[readings["verdict"] == CONFIRMED])
    found: dict[str, set[str]] = {}
    for table in tables:
        for condition, controls in (_pairs(table) if len(table) else {}).items():
            found.setdefault(condition, set()).update(controls)
    if not found and contrast is not None and len(contrast.table):
        return _pairs(contrast.table)
    return found


def copies_first(results: Mapping[str, Any], conditions: Collection[str]) -> str:
    """``look first at the 2 fields that may be copies``: the pairs the integrity names with a
    field of one of ``conditions``; empty without. A field that only repeats its own rows is no
    copy of another. Every pair counts when the fields' key does not hold the condition."""
    integrity = results.get("integrity")
    if integrity is None or not len(integrity.findings):
        return ""
    settings = getattr(results.get("contrast"), "settings", None) or {}
    condition_col = settings.get("condition_col", CONDITION_COLUMN)
    columns, keys = integrity.settings["field_columns"], integrity.settings["field_keys"]
    at = columns.index(condition_col) if condition_col in columns else None
    named: set[str] = set()
    for first, second in zip(
        integrity.findings["field"], integrity.findings["other_field"], strict=True
    ):
        pair = {first, second}
        if len(pair) == 2 and (at is None or {str(keys[f][at]) for f in pair} & set(conditions)):
            named |= pair
    return f"look first at the {len(named)} fields that may be copies" if named else ""


def two_fields(contrast: Any, condition: Any) -> bool:
    """Whether ``condition`` was compared with its control in one biological repeat, on one
    field a side."""
    if contrast is None or contrast.settings.get("repeat_col") is None or not one_repeat(contrast):
        return False
    table = contrast.table[contrast.table["condition"] == condition]
    return bool(len(table) and (table[["fields", "control_fields"]] == 1).all(axis=None))


def _two_fields_said(results: Mapping[str, Any]) -> str:
    """``TWO_FIELDS`` when a candidate rests on two fields; the conditions named when other
    candidates rest on more."""
    contrast, discovery = results.get("contrast"), results.get("discovery")
    if contrast is None or discovery is None:
        return ""
    tests = discovery.tests
    passing = pd.unique(tests.loc[tests["passes"].fillna(False).astype(bool), "condition"])
    alone = [c for c in passing if two_fields(contrast, c)]
    if not alone:
        return ""
    named = "" if len(alone) == len(passing) else f"for {listing([str(c) for c in alone], 3)}, "
    return named + TWO_FIELDS


def with_verdict_notes(
    document: MicroscopistReport, results: Mapping[str, Any]
) -> MicroscopistReport:
    """The report with both notes at the end of the one-line answer on the conditions."""
    said = [_two_fields_said(results)]
    if document.statuses.get("conditions") is Status.OK:
        different = _called_different(results)
        said.append(copies_first(results, set(different).union(*different.values())))
    if not any(said):
        return document
    answer = document.headlines.get("conditions", "").rstrip(".")
    joined = "; ".join(part for part in (answer, *said) if part)
    return replace(document, headlines={**document.headlines, "conditions": joined})


__all__ = ["TWO_FIELDS", "copies_first", "two_fields", "with_verdict_notes"]
