"""What “Do the features differ between conditions?” says of a declared unpaired design
(``contrast_unpaired``): the design and the test, with the number of biological repeats on each
side; every comparison's effect, its 95% interval and p; and, with its reason, every comparison that
is not assessed. The text never reads a p above 0.05 as no difference, and counts no field and no
cell as a repeat.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._caveats import assumption, caveat_lines
from .._statistics_roles import NO_UNPAIRED_ROW
from .._style import span, table, wrap
from .._unpaired_declared import NOT_UNDER_UNPAIRED
from .._wording import NOT_CORRECTED, change, change_range, count, listing, number, p_value
from ..metadata import REPEAT_COLUMN
from ._text_bank import section
from .contrast_repeats import MIN_REPEATS
from .contrast_unpaired import OWN, UnpairedContrast
from .legend_text import fold

TEXT = section("tests").unpaired
SHORT_ROWS = 10
ASSUMES = assumption(TEXT["assumes"])


def tested_rows(result: UnpairedContrast) -> pd.DataFrame:
    """The comparisons with a p-value, the smallest p first."""
    tests = result.tests
    return tests[tests["p"].notna()].sort_values("p", kind="stable")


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
    return TEXT["no value"].format(repeats=listing(named, len(named)))


def family_line(result: UnpairedContrast) -> str | None:
    """That p is not corrected, with more than one comparison tested."""
    return NOT_CORRECTED if result.tests["p"].notna().sum() > 1 else None


def design_words(result: UnpairedContrast) -> str:
    """``unpaired design, declared: Welch's t on the means of n = 4 and 5 biological
    repeats``: the condition's repeats, then the control's, each a range when they vary."""
    rows = tested_rows(result)
    rows = rows[rows["kind"] == OWN]
    if not len(rows):
        return TEXT["design"]
    sides = [span([int(n) for n in rows[c].unique()]) for c in ("n_condition", "n_control")]
    return TEXT["design, tested"].format(condition=sides[0], control=sides[1])


def _row(row: Any) -> list[str]:
    """One comparison's cells, as the text and the page print them."""
    interval = change_range(row.ci_low, row.ci_high, row.values)
    return [
        str(row.feature),
        str(row.comparison),
        f"{row.n_condition} and {row.n_control}",
        change(row.effect, row.values),
        interval,
        f"{row.t:.2f}",
        number(row.df),
        p_value(row.p),
    ]


COLUMNS = ["feature", "comparison", "n", "change", "95% interval", "t", "df", "p"]


def table_rows(rows: pd.DataFrame) -> list[list[str]]:
    """The cells of ``rows`` under ``COLUMNS``."""
    return [_row(row) for row in rows.itertuples()]


def untested_lines(result: UnpairedContrast) -> list[str]:
    """Each comparison without a p and why, the features that share a reason named together."""
    tests, settings = result.tests, result.settings
    if not len(tests):
        return [TEXT["not run"].format(refused=settings["refused"], why=settings["why"])]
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
    if whole := settings.get("whole_tables"):  # the test that pairs by repeat
        lines.append(TEXT["whole tables"].format(tables=listing(whole), why=NOT_UNDER_UNPAIRED))
    if settings.get("beyond"):  # the fingerprint's spread and quantiles, per repeat
        lines.append(TEXT["beyond the mean"].format(why=NOT_UNDER_UNPAIRED))
    if share := settings.get("share"):
        lines.append(TEXT["share"].format(share=share, code=NO_UNPAIRED_ROW))
    return lines


def head(result: UnpairedContrast) -> str:
    """What was compared and how, in plain words."""
    words = design_words(result)
    text = TEXT["head" if len(tested_rows(result)) else "not tested"]
    return text.format(Design=f"{words[0].upper()}{words[1:]}")


def reading(result: UnpairedContrast) -> str | None:
    """What can, and cannot, be concluded from the comparisons tested."""
    rows = tested_rows(result)
    if not len(rows):
        return None
    few = int(rows[["n_condition", "n_control"]].min().min())
    limit = f" {TEXT['few'].format(n=few)}" if few <= MIN_REPEATS + 1 else ""
    return f"{TEXT['reading']}{limit}"


def said_lines(result: UnpairedContrast) -> list[str]:
    """What is said under the table, in order: the repeats not counted, the reading,
    that p is not corrected, and the comparisons not assessed."""
    said = [without_values_line(result), reading(result), family_line(result)]
    return [line for line in said if line] + untested_lines(result)


def unpaired_parts(result: UnpairedContrast, detail: str = "short", indent: int = 2) -> str:
    """“Do the features differ between conditions?” block on the unpaired design (``"short"``: at
    most ``SHORT_ROWS`` rows)."""
    rows = tested_rows(result)
    shown = rows if detail == "full" else rows.head(SHORT_ROWS)
    lines = [wrap(head(result), indent, hang=indent + 2)]
    if len(shown):
        align = "lllrlrrr"
        lines.append(table(table_rows(shown), COLUMNS, indent=indent + 2, align=align))
    if len(rows) > len(shown):
        lines.append(" " * (indent + 2) + f"and {len(rows) - len(shown)} more (report_full.txt)")
    lines += [wrap(line, indent, hang=indent + 2) for line in said_lines(result)]
    return "\n".join(
        [*lines, *caveat_lines([ASSUMES] if len(rows) else [], indent=indent, detail=detail)]
    )


def unpaired_legend(result: UnpairedContrast, feature: str) -> str:
    """The figure legend's sentences on ``feature``: the test, n on each side, and each
    comparison's effect, 95% interval and p, or that it was not assessed."""
    if not len(result.tests):
        return f" {TEXT['legend, not assessed']}"
    mine = result.tests[(result.tests["feature"] == feature) & (result.tests["kind"] == OWN)]
    parts = []
    for r in mine.itertuples():
        n = f"n = {r.n_condition} and {r.n_control}"
        if pd.isna(r.p):
            parts.append(f"{r.comparison} ({n}), not assessed")
            continue
        interval = change_range(r.ci_low, r.ci_high, r.values)
        p = f"p = {p_value(r.p)}".replace("= ≤", "≤")
        effect = fold(change(r.effect, r.values))
        parts.append(f"{r.comparison} ({n}), {effect} (95% CI {interval}, {p})")
    empty = without_values(result)
    empty = empty[empty["feature"] == feature]
    named = [f"{r.biological_repeat} ({r.condition})" for r in empty.itertuples()]
    missing = f" {TEXT['legend, no value'].format(repeats=listing(named, 6))}" if named else ""
    return f" {TEXT['legend'].format(comparisons='; '.join(parts))}{missing}"


__all__ = [
    "COLUMNS",
    "design_words",
    "head",
    "said_lines",
    "table_rows",
    "tested_rows",
    "unpaired_legend",
    "unpaired_parts",
    "untested_lines",
]
