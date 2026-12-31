"""A population group's feature rule in words (private; ``_populations``, ``_html_next``,
``_html_plan``): the rule shown is fitted on every cell, and its numbers describe the
procedure refitted with whole fields held out (``sampling_unit._population_rule``; owner,
2026-10-05).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._wording import percent
from ..sampling_unit._text_bank import section

TEXT = section("populations")

# Beside a rule whose values were divided by their control's mean: its thresholds are no values
# of the table.
RELATIVE = "times the control's mean"


def relative_rules(result: Any, setup: Any) -> bool:
    """Whether the groups' rules read values divided by their control's mean: declared
    (``normalize``), or because the experiments differ (``PopulationsResult.normalised``)."""
    return bool(result.normalised or setup.normalize is not None)


def rule_cell(row: Any) -> str:
    """``AR > 3.18 and MinFeret ≤ 17.7 (91%, 97%)`` for the table, ``(91%, 97%, within one
    field)`` for a group in one field; ``–`` without a rule."""
    if not row.rule:
        return "–"
    # With several explainable tables, each rule feature's table (owner, 2026-10-06).
    tables = getattr(row, "rule_tables", "") or ""
    if pd.isna(row.rule_recall):
        return f"{row.rule} ({tables})" if tables else row.rule
    cells = ", within one field" if row.rule_held_out == "cells" else ""
    tables = f"; {tables}" if tables else ""
    return f"{row.rule} ({percent(row.rule_recall)}, {percent(row.rule_precision)}{cells}{tables})"


def rule_words(row: Any, units: str, relative: bool = False) -> str:
    """``picked by AR > 3.18 and MinFeret ≤ 17.7, fitted on all the cells; the procedure,
    refitted with whole fields held out, finds 91% of the group's cells in them, 97% of those
    it picks being in it``, or empty without a rule (``units``: the observations' plural
    word; ``relative``: ``relative_rules``). The numbers describe the procedure, not the
    thresholds shown (owner, 2026-10-05)."""
    if not row["rule"]:
        return ""
    tables = row.get("rule_tables") or ""
    rule = f"{row['rule']} ({RELATIVE})" if relative else row["rule"]
    rule = f"{rule}, {tables}" if tables else rule
    if pd.isna(row["rule_recall"]):
        return f"picked by {rule}"
    held = (
        TEXT.rule["one field"].format(many=units, found=percent(row["rule_recall"]))
        if row.get("rule_held_out") == "cells"
        else TEXT.rule["whole fields"].format(found=percent(row["rule_recall"]), many=units)
    )
    return TEXT.rule["text"].format(
        rule=rule, many=units, held=held, right=percent(row["rule_precision"])
    )
