"""“Do the features differ between conditions?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..._style import Status
from ..._wording import change, listing, p_value, percent_fine
from ...sampling_unit import result_rules as rules
from ...sampling_unit._text_bank import section
from .compared import why_not
from .words import Words, names, of

TEXT = section("conditions")

FEW = 5  # conditions with their own count in the answer of the page
MANY = 12  # conditions named in one text


class Group(NamedTuple):
    """The results of one condition: its features, or one image embedding (``whole``)."""

    name: str
    condition: Any
    rows: pd.DataFrame
    whole: bool

    @property
    def word(self) -> str:
        """What one result is."""
        return "embedding" if self.whole else "feature"


def groups(table: pd.DataFrame) -> list[Group]:
    """The conditions of ``ResultAnswers.table``, those with a reproducible result first, then by
    the size of their differences; then the image embeddings, each with its own row, in the same
    order of the conditions."""
    found = [Group(*part, part[2]["kind"].iloc[0] != "feature") for part in _parts(table)]
    best = sorted(found, key=lambda g: (g.whole, not _reproducible(g.rows).any(), *_size(g.rows)))
    order = list(dict.fromkeys(g.condition for g in best))
    return sorted(found, key=lambda g: (g.whole, order.index(g.condition)))


def ordered(table: pd.DataFrame) -> pd.DataFrame:
    """``ResultAnswers.table`` in the order of ``groups``."""
    return pd.concat([group.rows for group in groups(table)])


def _parts(table: pd.DataFrame) -> Iterator[tuple[str, Any, pd.DataFrame]]:
    for condition, rows in table.groupby("condition", sort=False):
        name, whole = str(condition), rows["kind"].ne("feature")
        if (~whole).any():
            yield name, condition, rows[~whole]
        for feature, own in rows[whole].groupby("feature", sort=False):
            yield (f"{name}, {feature}" if len(rows) > 1 else name), condition, own


def _reproducible(rows: pd.DataFrame) -> pd.Series:
    return rows["result"].eq(rules.REPRODUCIBLE)


def _sizes(rows: pd.DataFrame) -> pd.DataFrame:
    """The size of each result: of d, the one of the figures (owner, 2026-12-29), and of its fold
    change (``×1.25``), which decides where there is no d (one value in each repeat)."""
    folds = rows["change"].astype(str).str.extract(r"^×(\d*\.?\d+)$")[0].astype(float)
    return pd.DataFrame(
        {"d": rows["d"].astype(float).abs(), "fold": np.log(folds.where(folds > 0)).abs()}
    )


def _size(rows: pd.DataFrame) -> tuple[float, ...]:
    """The place of a condition, the largest first: the largest of ``_sizes`` of its reproducible
    results, else of all; without a d, the largest mean of the d of each repeat."""
    sizes = _sizes(rows)
    sizes["d"] = sizes["d"].fillna(rows["difference"].abs())
    best = sizes.where(_reproducible(rows)).max().fillna(sizes.max()).fillna(-1.0)
    return tuple(-best)


def largest_first(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` by ``_sizes``. Equal ones stay in the order of the ranking."""
    sizes = _sizes(rows).sort_values(["d", "fold"], ascending=False, kind="stable")
    return rows.loc[sizes.index]


def tests_by_size(tests: pd.DataFrame) -> pd.DataFrame:
    """The discovery's ``tests`` as the results are ordered: the reproducible ones, then the others,
    each ``largest_first``."""
    moved = [change(c, v) for c, v in zip(tests["change"], tests["paired_values"], strict=True)]
    order = largest_first(tests.assign(change=moved)).index
    return tests.loc[order].sort_values("confirmed", ascending=False, kind="stable")


def counted(rows: pd.DataFrame) -> dict[str, Any]:
    """The values of an answer that counts the reproducible features of ``rows`` and names those
    with the largest difference first."""
    yes = largest_first(rows[_reproducible(rows)])
    return {**of(len(yes), len(rows), "feature"), "names": names(yes["feature"])}


def short(words: Words, group: Group, named: bool = True) -> str:
    """The answer of one condition for "In short"; ``named``: with the features' names."""
    if said := why_not(words, group.rows):
        return said
    yes = _reproducible(group.rows)
    if group.whole:
        return words(TEXT.short["yes" if yes.all() else "no"])
    kind = "all" if yes.all() and len(yes) > 1 else "some" if yes.any() else "none"
    kind = "count" if kind == "some" and not named else kind
    kind = "one" if len(yes) == 1 and yes.all() else kind
    return words(TEXT.short[kind], **counted(group.rows))


def total(words: Words, held: list[Group]) -> str:
    """The answer for all the conditions together: a count for each when they are few."""
    rows = [group.rows for group in held if not why_not(words, group.rows)]
    if not rows:
        if len(held) == 1:
            return why_not(words, held[0].rows)
        few = all(group.rows["compared"].eq(rules.FEW_REPEATS).all() for group in held)
        shown = TEXT.answers["figures"] if few and words.plotted else ""
        return f"{TEXT.answers[rules.FEW_REPEATS if few else 'not known']} {shown}".strip()
    if len(held) <= FEW:
        each = "; ".join(_count(words, group) for group in held)
        return words(TEXT.answers[_kind("each", rows[0])], each=each)
    yes, known = sum(int(_reproducible(own).sum()) for own in rows), sum(map(len, rows))
    left = sum(len(group.rows) for group in held) - known
    others = TEXT.answers["others"].format(left=left) if left else ""
    said = TEXT.answers[_kind("total", rows[0])]
    return words(said, **of(yes, known, "result"), others=others)


def unpaired(table: pd.DataFrame) -> bool:
    """Whether the design is declared unpaired: a difference is never called reproducible."""
    return bool(table["compared"].isin(rules.DECLARED_DONORS).any())


def _kind(kind: str, rows: pd.DataFrame) -> str:
    """The key of an answer in the words of the design of ``rows``."""
    return f"{kind}, unpaired" if unpaired(rows) else kind


def _count(words: Words, group: Group) -> str:
    """``BI-2536: 9 of 14 features``; an image embedding: yes or no."""
    if why_not(words, group.rows):
        return f"{group.name}: not known"
    yes = _reproducible(group.rows)
    if group.whole:
        return f"{group.name}: {'yes' if yes.all() else 'no'}"
    return f"{group.name}: {yes.sum()} of {words('{of}', **of(1, len(yes), group.word))}"


def answer(words: Words, group: Group) -> str:
    """The answer of one condition; when it cannot be compared, with how many features are
    candidates, of how many the randomization test was run for."""
    if said := why_not(words, group.rows):
        run = group.rows["candidate"].dropna()
        counts = of(int(run.sum()), len(run), "feature")
        found = words(TEXT.answers["candidates"], **counts) if len(run) else ""
        return f"{said} {found}".strip()
    yes = _reproducible(group.rows)
    if group.whole:
        p = group.rows["p"].iloc[0]
        shown = f" (p {p_value(p)})" if np.isfinite(p) else ""
        return words(TEXT.answers["whole yes" if yes.all() else "whole no"], p=shown)
    kind = "one" if len(yes) == 1 else "reproducible"
    kind = _kind(kind if yes.any() else "none", group.rows)
    said = words(TEXT.answers[kind], **counted(group.rows))
    row: Any = next(group.rows.itertuples())
    if row.compared == rules.DONORS:
        said += " " + words(TEXT.answers["donors"], donors=row.donors, control=row.control_donors)
    return said


def share(
    words: Words, label: str, named: tuple[Any, Any], shares: tuple[float, float], good: bool
) -> str:
    """The share of the declared rare observations in a condition and its control (``named``)."""
    values = dict(zip(("condition", "control"), named, strict=True))
    values |= dict(zip(("share", "other"), map(percent_fine, shares), strict=True))
    return words(TEXT.answers["share yes" if good else "share no"], label=label, **values)


def per_field(words: Words, *lost: tuple[Any, Any, float, float]) -> str:
    """How many observations a field holds, when far from the control's: for each condition, its
    control and the numbers of both, the conditions with the same control together."""
    against: dict[str, list[str]] = {}
    for condition, control, cells, others in lost:
        against.setdefault(f"{_a_field(others)} in {control}", []).append(
            f"{_a_field(cells)} in {condition}"
        )
    held = "; ".join(f"{listing(own, MANY)}, {other}" for other, own in against.items())
    return words(TEXT.answers["per field"], held=held)


def gels(words: Words, condition: Any, repeats: list[Any]) -> str:
    """What is said of a condition without a shared gel in ``repeats`` only."""
    named = f"repeat{'s' * (len(repeats) > 1)} {listing([str(r) for r in repeats], 6)}"
    return words(TEXT.answers["gels"], repeats=named, condition=condition)


def _a_field(cells: float) -> str:
    return f"{cells:.0f}" if cells >= 9.95 or cells == 0 else f"{cells:.1f}"


def together(words: Words, held: list[Group]) -> list[str]:
    """One text for all: the conditions with the same answer are named together."""
    same: dict[str, list[Group]] = {}
    for group in held:
        rows = group.rows.assign(condition="the condition")
        same.setdefault(answer(words, group._replace(rows=rows)), []).append(group)
    return [
        f"{own[0].name}: {answer(words, own[0])}"
        if len(own) == 1
        else f"{listing([g.name for g in own], MANY)}, each: {said}"
        for said, own in same.items()
    ]


def status(table: pd.DataFrame) -> Status:
    """Whether a condition differs, none does, or it is not known."""
    if _reproducible(table).any():
        return Status.OK
    known = table["compared"].isin((rules.COMPARED, rules.DONORS)).any()
    return Status.CAUTION if known else Status.NOT_ASSESSED


def about(table: pd.DataFrame | None, status: Status | None) -> tuple[str, str]:
    """The general text, by the tests that were run and the design, and the badge when an unpaired
    design needs other words than the section's (else empty)."""
    donors = table is not None and unpaired(table)
    badge = TEXT.badge["unpaired"] if donors and status is Status.CAUTION else ""
    if table is not None and not table["candidate"].notna().any():
        return TEXT.paired_only, badge
    return vars(TEXT)["general, unpaired" if donors else "general"], badge


def assumes(table: pd.DataFrame | None, lanes: bool = False) -> str:
    """What the answers assume, by what is compared; ``lanes``: of blots whose gels are not
    known."""
    donors = table is not None and len(table) and table["compared"].eq(rules.DONORS).any()
    also = [TEXT.donors_assume] * bool(donors) + [TEXT.lanes_assume] * lanes
    return " ".join([TEXT.assumes, *also])
