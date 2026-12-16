"""What question 9 says of a declared unpaired design (``contrast_unpaired``): the design and
the test, with the number of biological repeats on each side; every comparison's effect, its 95%
interval and q; and, with its reason, every comparison that is not assessed. The text never
reads a q above 0.05 as no difference, and counts no field and no cell as a repeat.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._caveats import assumption, caveat_lines
from .._statistics_roles import NO_UNPAIRED_ROW
from .._style import Status, low_to_high, span, table, wrap
from .._unpaired_declared import NOT_UNDER_UNPAIRED
from .._wording import change, count, listing, number, p_value
from ..metadata import REPEAT_COLUMN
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


def without_values(result: UnpairedContrast) -> pd.DataFrame:
    """The biological repeats imaged but without a value, so not counted in n: one row per
    feature, condition and repeat of ``UnpairedContrast.means``, for the conditions compared."""
    means, tests = result.means, result.tests
    if not len(means):
        return means
    compared = {*tests["condition"], *tests["control_condition"]}
    return means[means["mean"].isna() & means["condition"].isin(compared)]


def without_values_line(result: UnpairedContrast) -> str | None:
    """Those repeats named, with their fields: a repeat without cells may be a result."""
    rows = without_values(result)
    if not len(rows):
        return None
    features = result.means["feature"].nunique()
    named = []
    for (condition, repeat), mine in rows.groupby(["condition", REPEAT_COLUMN], sort=False):
        of = "" if len(mine) == features else f"; {listing(list(mine['feature']), 4)}"
        fields = count(int(mine["fields"].iloc[0]), "field")
        named.append(f"{repeat} ({condition}, {fields} imaged{of})")
    return (
        f"Imaged but without a value, so not counted in n: {listing(named, len(named))}. A "
        "biological repeat without cells may itself be a result (cells lost, or not detected): "
        "look at its fields before reading the test, which says nothing of it."
    )


def family_line(result: UnpairedContrast, q: str = "q") -> str | None:
    """What ``q`` is, and which comparisons were corrected together."""
    rows = result.tests[result.tests["p"].notna()]
    if not len(rows):
        return None
    main = rows[rows["kind"] == OWN]
    groups = [
        f"{count(len(mine), 'comparison')} ({count(mine['feature'].nunique(), 'feature')}; "
        f"{listing(list(dict.fromkeys(mine['comparison'])), 6)})"
        for _, mine in main.groupby("family", sort=True)
    ]
    together = (
        "each experiment you declared"
        if result.settings.get("declared_experiments")
        else "every feature of all the conditions that share a control or a biological repeat"
    )
    apart = " The controls against the master control are corrected apart." * (
        len(main) < len(rows)
    )
    name = q if len(q) == 1 else q.capitalize()
    said = (
        f" Corrected together: {together}; here {'; and, apart, '.join(groups)}." if groups else ""
    )
    return (
        f"{name}: p corrected for testing several comparisons at once (Benjamini-Hochberg); of the "
        f"changes with {q} ≤ 0.05, at most 5% are expected to be false discoveries, on average."
        f"{said}{apart}"
    )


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
    if empty := len(without_values(result)[["condition", REPEAT_COLUMN]].drop_duplicates()):
        text += f"; {count(empty, 'biological repeat')} imaged without a value, not counted in n"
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


def table_columns(q: str = "q") -> list[str]:
    """``COLUMNS``, the corrected p under the name its reader uses."""
    return [*COLUMNS[:-1], q]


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
        shown = rows[rows["effect"].notna()]
        seen = [f"{r.feature} {change(r.effect, r.values)}" for r in shown.itertuples()]
        described = f"; the change seen, described only: {listing(seen, 4)}" if seen else ""
        lines.append(f"{comparison}{mine} ({code}): {status}{described}.")
    if whole := result.settings.get("whole_tables"):  # the test that pairs by repeat
        lines.append(
            f"The other feature tables tested whole ({listing(whole)}): {NOT_UNDER_UNPAIRED}."
        )
    if result.settings.get("beyond"):  # the fingerprint's spread and quantiles, per repeat
        lines.append(f"Beyond the mean (spread and quantiles): {NOT_UNDER_UNPAIRED}.")
    if share := result.settings.get("share"):
        lines.append(
            f"The {share}: compared by the exploratory screen only ({NO_UNPAIRED_ROW}); Welch's "
            "t-test reads the features."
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


def reading(result: UnpairedContrast, q: str = "q") -> str | None:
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
        f"A change with {q} ≤ 0.05 is reproducible across these biological repeats. One with a "
        f"larger {q} is not shown, and not shown to be absent: read its interval.{limit}"
    )


def said_lines(result: UnpairedContrast, q: str = "q") -> list[str]:
    """What is said under the table, in order: the repeats not counted, the reading, the
    correction (``q``: the corrected p's name) and the comparisons not assessed."""
    said = [without_values_line(result), reading(result, q), family_line(result, q)]
    return [line for line in said if line] + untested_lines(result)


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
    lines += [wrap(line, indent, hang=indent + 2) for line in said_lines(result)]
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
    empty = without_values(result)
    empty = empty[empty["feature"] == feature]
    named = [f"{r.biological_repeat} ({r.condition})" for r in empty.itertuples()]
    missing = f" Imaged without a value, not in n: {listing(named, 6)}." if named else ""
    return (
        f" Unpaired design: Welch's t-test on the biological-repeat means: {'; '.join(parts)} "
        f"(q: p corrected over the features and conditions compared together).{missing}"
    )


__all__ = [
    "COLUMNS",
    "design_words",
    "head",
    "said_lines",
    "significant_rows",
    "table_columns",
    "table_rows",
    "tested_rows",
    "unpaired_answer",
    "unpaired_legend",
    "unpaired_parts",
    "untested_lines",
]
