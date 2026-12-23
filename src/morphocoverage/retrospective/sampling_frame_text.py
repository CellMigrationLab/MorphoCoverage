"""The words of "Were my selected locations representative of the specimen?" (question P9).

``frame_summary(result, detail)``: the headline and its status (✅ every group ``supported``, ⚠️ a
group chosen by preference, ➖ the choice unknown), how many positions were imaged, what stands
apart from random choices, and what the candidate table does not say; with ``detail="full"`` a
table with a row per group.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._style import Status, among, check_detail, group_label, headline, table, wrap
from .._wording import count, listing, percent
from .._wording import fields as fields_text

TITLE = "Were the imaged positions a fair choice?"
# The share of random choices under which a difference is pointed out, as `spatial.CHANCE_LEVEL`.
UNUSUAL = 0.05


def _label(result: Any, row: pd.Series) -> str:
    return group_label({c: row[c] for c in result.group_cols})


def _headline(result: Any, apart: list[str]) -> str:
    rows = result.table
    n = len(rows)
    by = {v: rows[rows["verdict"] == v] for v in ("preferential", "unknown", "supported")}
    if len(by["preferential"]):
        words = listing(list(dict.fromkeys(by["preferential"]["why"])))
        return headline(
            Status.CAUTION, TITLE, f"no in {among(len(by['preferential']), n)}: {words}."
        )
    if len(by["unknown"]):
        words = listing(list(dict.fromkeys(by["unknown"]["why"])))
        return headline(
            Status.NOT_ASSESSED, TITLE, f"cannot tell for {among(len(by['unknown']), n)}: {words}."
        )
    words = listing(list(dict.fromkeys(by["supported"]["why"])))
    if apart and result.settings["selection"] in ("random", "probability"):
        return headline(Status.CAUTION, TITLE, f"declared so ({words}), but look at this.")
    return headline(Status.OK, TITLE, f"yes, as declared: {words}.")


def _counts(result: Any) -> list[str]:
    totals = result.table[
        ["candidates", "eligible", "acquired", "acquired_not_eligible", "excluded_without_reason"]
    ].sum()
    lines = [
        (
            f"{fields_text(totals['acquired'])} imaged of {totals['eligible']} eligible positions "
            f"({totals['candidates']} listed)."
        )
    ]
    empty = [_label(result, row) for _, row in result.table.iterrows() if not row["acquired"]]
    if empty:
        lines.append(f"No field was imaged in {listing(empty)}.")
    if totals["acquired_not_eligible"]:
        lines.append(f"{fields_text(totals['acquired_not_eligible'])} imaged were not eligible.")
    missed = result.table["selected_not_acquired"]
    if missed.notna().all() and missed.sum():
        lines.append(f"{count(int(missed.sum()), 'chosen position')} not imaged.")
    return lines


def _apart(result: Any) -> list[str]:
    """What random choices of as many positions rarely give."""
    lines = []
    if "as_far" in result.table:
        judged = result.table[result.table["as_far"].notna()]
        far = judged[judged["as_far"] <= UNUSUAL]
        if len(far):
            names = listing([_label(result, row) for _, row in far.iterrows()])
            lines.append(
                f"The imaged fields are closer together than random positions would be in {names}: "
                "parts of the sample are far from any of them."
            )
    if len(result.scores):
        for name, rows in result.scores.groupby("score", sort=False):
            uneven = rows[rows["as_uneven"] <= UNUSUAL]
            for _, row in uneven.iterrows():
                lines.append(
                    f"{name}, {_label(result, row)}: an imaged field scores above one left out in "
                    f"{percent(row['imaged_higher'])} of pairs (50% for a random choice)."
                )
    return lines


def _full(result: Any) -> str:
    columns = ["candidates", "eligible", "selected", "acquired", "verdict"]
    columns += [c for c in ("distance", "random_distance") if c in result.table]
    rows = [
        [_label(result, row)]
        + [f"{row[c]:.3g}" if isinstance(row[c], float) else row[c] for c in columns]
        for _, row in result.table.iterrows()
    ]
    return table(rows, ["group", *(c.replace("_", " ") for c in columns)])


def frame_summary(result: Any, detail: str = "short") -> str:
    """The answer in sentences (see the module)."""
    check_detail(detail)
    apart = _apart(result)
    lines = [wrap(_headline(result, apart), hang=3)]
    lines += [wrap(line, 3) for line in _counts(result) + apart]
    if (result.table["verdict"] == "preferential").any():
        lines.append(
            wrap(
                "Averages and shares over these fields describe the choice as well as the sample; "
                "nothing is corrected for it. Finding a phenotype in them is still a finding.",
                3,
            )
        )
    if detail == "full":
        lines += ["", _full(result)]
    if result.settings["missing"]:
        lines.append(wrap(f"Not in the table: {'; '.join(result.settings['missing'])}.", 3))
    return "\n".join(lines)
