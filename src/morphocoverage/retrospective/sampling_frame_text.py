"""The words of "Were my selected locations representative of the specimen?" (question P9).

``frame_summary(result, detail)``: the headline and its status (✅ every group ``supported``, ⚠️ a
group chosen by preference, ➖ it cannot be told), how many positions were imaged, the distances
and scores beside those of random choices (numbers only: they never change the status), and what
the candidate table does not say; with ``detail="full"`` a table with a row per group.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._style import Status, among, check_detail, group_label, headline, span, table, wrap
from .._wording import count, listing, percent
from .._wording import fields as fields_text

TITLE = "Were the imaged positions a fair choice?"


def _label(result: Any, row: pd.Series) -> str:
    return group_label({c: row[c] for c in result.group_cols})


def _headline(result: Any) -> str:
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
    # Each reason with the groups it is true of: "every position was imaged" is said of no other.
    held = by["supported"]["why"].value_counts(sort=False)
    words = (
        held.index[0]
        if len(held) == 1
        else "; ".join(f"in {among(int(k), n)}, {why}" for why, k in held.items())
    )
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


def _beside_random(result: Any) -> list[str]:
    """The distances and the scores beside what random choices of as many positions give."""
    lines = []
    if "distance" in result.table:
        rows = result.table[result.table["distance"].notna()]
        lines.append(
            f"Half of the positions are within {span(rows['distance'])} of an imaged field "
            f"(random choices of as many: {span(rows['random_distance'])})."
        )
    if len(result.scores):
        for name, rows in result.scores.groupby("score", sort=False):
            read = rows[rows["empty"] == 0]
            if len(read):
                lines.append(
                    f"{name}: an imaged field scores above one left out in "
                    f"{span(read['imaged_higher'], 'percent')} of pairs (random choices: 50% on "
                    "average)."
                )
            for _, row in rows[rows["empty"] > 0].iterrows():
                lines.append(
                    f"{name} is empty at {count(int(row['empty']), 'eligible position')} of "
                    f"{_label(result, row)}: not compared there."
                )
    return lines


def _full(result: Any) -> str:
    columns = ["candidates", "eligible", "selected", "acquired", "verdict"]
    columns += [c for c in ("distance", "random_distance", "as_far") if c in result.table]
    rows = [
        [_label(result, row)]
        + [f"{row[c]:.3g}" if isinstance(row[c], float) else row[c] for c in columns]
        for _, row in result.table.iterrows()
    ]
    text = table(rows, ["group", *(c.replace("_", " ") for c in columns)])
    read = result.scores[result.scores["empty"] == 0] if len(result.scores) else result.scores
    if len(read):
        shares = [
            [_label(result, r), r["score"], percent(r["imaged_higher"]), percent(r["as_uneven"])]
            for _, r in read.iterrows()
        ]
        text += "\n\n" + table(shares, ["group", "score", "imaged higher", "as uneven"])
    if "as_far" in result.table or len(read):
        note = (
            "'as far' and 'as uneven': the share of random choices at least as far or as uneven. "
        )
        text += "\n" + wrap(note + "Among many groups, some are low by chance.")
    return text


def frame_summary(result: Any, detail: str = "short") -> str:
    """The answer in sentences (see the module)."""
    check_detail(detail)
    lines = [wrap(_headline(result), hang=3)]
    lines += [wrap(line, 3) for line in _counts(result) + _beside_random(result)]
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
