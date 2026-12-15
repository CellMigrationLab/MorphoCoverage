"""What question 9 says of a declared unpaired design (``contrast_unpaired``): the design and
the test, with the number of biological repeats on each side; every comparison's effect, its 95%
interval and q; and, with its reason, every comparison that is not assessed. The text never
reads a q above 0.05 as no difference, and counts no field and no cell as a repeat.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._caveats import assumption, caveat_lines
from .._style import Status, low_to_high, span, table, wrap
from .._unpaired_declared import NOT_UNDER_UNPAIRED
from .._wording import change, count, listing, number, p_value
from ..statistics import ALPHA
from .contrast_repeats import MIN_REPEATS
from .contrast_unpaired import OWN, UnpairedContrast

SHORT_ROWS = 10
ASSUMES = assumption(
    "Welch's t-test reads one mean per biological repeat: the biological repeats are different "
    "individuals or experiments, independent of each other, and their means (or the logs of "
    "them) are roughly normal. Fields and cells are never counted as repeats."
)


def tested_rows(result: UnpairedContrast) -> pd.DataFrame:
    """The comparisons with a p-value, the smallest q first."""
    tests = result.tests
    return tests[tests["p"].notna()].sort_values(["q", "p"], kind="stable")


def significant_rows(result: UnpairedContrast) -> pd.DataFrame:
    """The main comparisons whose corrected p is at most 0.05."""
    rows = tested_rows(result)
    return rows[(rows["kind"] == OWN) & (rows["q"] <= ALPHA)]


def design_words(result: UnpairedContrast) -> str:
    """``unpaired design, declared: Welch's t on the means of n = 4 and 5 biological
    repeats``: the condition's repeats, then the control's, each a range when they vary."""
    rows = tested_rows(result)
    rows = rows[rows["kind"] == OWN]
    if not len(rows):
        return "unpaired design, declared"
    sides = [span([int(n) for n in rows[c].unique()]) for c in ("n_condition", "n_control")]
    return (
        f"unpaired design, declared: Welch's t on the means of n = {sides[0]} and {sides[1]} "
        "biological repeats"
    )


def _named(rows: pd.DataFrame, limit: int = 4) -> str:
    """``area for tumour; length for tumour``."""
    return listing([f"{r.feature} for {r.condition}" for r in rows.itertuples()], limit)


def unpaired_answer(result: UnpairedContrast) -> tuple[Status, str]:
    """Question 9's status and one-line answer from the unpaired test."""
    main = result.tests[result.tests["kind"] == OWN] if len(result.tests) else result.tests
    tested = main[main["p"].notna()] if len(main) else main
    if not len(tested):
        codes = list(dict.fromkeys(main["code"])) if len(main) else [result.settings["refused"]]
        return Status.NOT_ASSESSED, (
            f"{design_words(result)}; reproducibility across biological repeats not assessed "
            f"({listing(codes)})"
        )
    found = significant_rows(result)
    text = f"{design_words(result)}: {len(found)} of {count(len(tested), 'comparison')} at q ≤ 0.05"
    text += f" ({_named(found)})" if len(found) else ", which is not evidence of no difference"
    if left := len(main) - len(tested):
        text += f"; {left} not assessed"
    return (Status.OK if len(found) else Status.CAUTION), text


def _row(row: Any) -> list[str]:
    """One comparison's cells, as the text and the page print them."""
    interval = low_to_high(change(row.ci_low, row.values), change(row.ci_high, row.values))
    return [
        str(row.feature),
        str(row.comparison),
        f"{row.n_condition} and {row.n_control}",
        change(row.effect, row.values),
        interval,
        f"{row.t:.2f}",
        number(row.df),
        p_value(row.p),
        p_value(row.q),
    ]


COLUMNS = ["feature", "comparison", "n", "change", "95% interval", "t", "df", "p", "q"]


def table_rows(rows: pd.DataFrame) -> list[list[str]]:
    """The cells of ``rows`` under ``COLUMNS``."""
    return [_row(row) for row in rows.itertuples()]


def untested_lines(result: UnpairedContrast) -> list[str]:
    """Each comparison without a p and why, the features that share a reason named together."""
    tests = result.tests
    if not len(tests):
        return [f"Welch's t-test not run ({result.settings['refused']}): {result.settings['why']}."]
    features = tests["feature"].nunique()
    lines = []
    for (comparison, code, status), rows in tests[tests["code"] != ""].groupby(
        ["comparison", "code", "status"], sort=False
    ):
        mine = "" if len(rows) == features else f", {listing(list(rows['feature']), 4)}"
        lines.append(f"{comparison}{mine} ({code}): {status}.")
    if whole := result.settings.get("whole_tables"):  # the test that pairs by repeat
        lines.append(
            f"The other feature tables tested whole ({listing(whole)}): {NOT_UNDER_UNPAIRED}."
        )
    return lines


def head(result: UnpairedContrast) -> str:
    """What was compared and how, in plain words."""
    words = design_words(result)
    if not len(tested_rows(result)):
        return f"{words[0].upper()}{words[1:]}: no comparison could be tested."
    return (
        f"{words[0].upper()}{words[1:]}. Each biological repeat counts once, by the mean of its "
        "observations, however many fields or cells it holds. Change: the condition's repeat "
        "means over the control's, a fold change (the difference for a feature with a value "
        "that is not positive), with its 95% interval. The differences between individuals stay "
        "in this comparison, so it needs larger changes or more biological repeats than a "
        "paired test."
    )


def reading(result: UnpairedContrast) -> str | None:
    """What can, and cannot, be concluded from the comparisons tested."""
    rows = tested_rows(result)
    if not len(rows):
        return None
    few = int(rows[["n_condition", "n_control"]].min().min())
    limit = (
        f" With {few} biological repeats on a side, only large and consistent changes reach it."
        if few <= MIN_REPEATS + 1
        else ""
    )
    return (
        "A change with q ≤ 0.05 is reproducible across these biological repeats. One with q "
        f"above 0.05 is not shown, and not shown to be absent: read its interval.{limit}"
    )


def unpaired_parts(result: UnpairedContrast, detail: str = "short", indent: int = 2) -> str:
    """Question 9's block on the unpaired design (``"short"``: at most ``SHORT_ROWS`` rows)."""
    rows = tested_rows(result)
    shown = rows if detail == "full" else rows.head(SHORT_ROWS)
    lines = [wrap(head(result), indent, hang=indent + 2)]
    if len(shown):
        align = "lllrlrrrr"
        lines.append(table(table_rows(shown), COLUMNS, indent=indent + 2, align=align))
    if len(rows) > len(shown):
        lines.append(" " * (indent + 2) + f"and {len(rows) - len(shown)} more (report_full.txt)")
    said = [reading(result), *untested_lines(result)]
    lines += [wrap(line, indent, hang=indent + 2) for line in said if line]
    return "\n".join(
        [*lines, *caveat_lines([ASSUMES] if len(rows) else [], indent=indent, detail=detail)]
    )


def unpaired_legend(result: UnpairedContrast, feature: str) -> str:
    """The figure legend's sentences on ``feature``: the test, n on each side, and each
    comparison's effect, 95% interval and q, or that it was not assessed."""
    if not len(result.tests):
        return " Not assessed across biological repeats: they could not be counted."
    mine = result.tests[(result.tests["feature"] == feature) & (result.tests["kind"] == OWN)]
    parts = []
    for r in mine.itertuples():
        n = f"n = {r.n_condition} and {r.n_control} biological repeats"
        if pd.isna(r.p):
            parts.append(f"{r.comparison}, {n}, not assessed")
            continue
        low, high = change(r.ci_low, r.values), change(r.ci_high, r.values)
        effect = f"{change(r.effect, r.values)} (95% interval {low_to_high(low, high)})"
        parts.append(f"{r.comparison}, {n}, {effect}, q {p_value(r.q)}")
    return (
        f" Unpaired design: Welch's t-test on the biological-repeat means: {'; '.join(parts)} "
        "(Benjamini-Hochberg within the sub-experiment)."
    )


__all__ = [
    "COLUMNS",
    "design_words",
    "head",
    "reading",
    "significant_rows",
    "table_rows",
    "tested_rows",
    "unpaired_answer",
    "unpaired_legend",
    "unpaired_parts",
    "untested_lines",
]
