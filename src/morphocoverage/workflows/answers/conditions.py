"""“Do the features differ between conditions?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..._style import Status
from ..._wording import listing, p_value, percent_fine
from ...sampling_unit import result_rules as rules
from .compared import why_not
from .words import Words, names, of

TITLE = "Do the features differ between conditions?"
_SIZE = (
    "Reproducible does not mean large: read the size of the difference too. With few repeats, "
    "small differences are missed. No p is corrected for the number of tests: among many features, "
)
_ABSENT = (
    "“Not reproducible” does not show that there is no difference. With several controls, also "
    "compare the controls with each other: a condition can differ from its control as much as two "
    "controls differ."
)
GENERAL = (
    "Two questions for each feature. Do the {many} differ on average (candidate, exploratory)? Is "
    f"the difference reproducible? {_SIZE}some candidates arise by chance, more when the averages "
    "change between repeats. Reproducible is stricter: the difference must also hold across the "
    f"repeats. {_ABSENT}"
)
# In its place where no randomization test was run (one value for each repeat).
PAIRED_ONLY = (
    f"For each feature: is the difference reproducible? {_SIZE}some p of 0.05 or less arise by "
    f"chance. {_ABSENT}"
)
ASSUMES = "The repeats are independent experiments."
LANES_ASSUME = "Each gel has its own control lane."
DONORS_ASSUME = "No donor is in two conditions."
ACROSS = (
    "The controls are compared on the measured values. The conditions are compared after each is "
    "divided by its own control."
)
ANSWERS = {
    "reproducible": "{n} of {of} {are} reproducible: {names}.",
    "none": "0 of {of} {are} reproducible.",
    "whole yes": "As a whole: reproducible{p}.",
    "whole no": "As a whole: not reproducible{p}.",
    "candidates": "Candidates: {n} of {of}.",
    "donors": "{donors} and {control} donors.",
    "share yes": "Share of {label}: {share} in {condition}, {other} in {control}. Reproducible.",
    "share no": "Share of {label}: {share} in {condition}, {other} in {control}. Not reproducible.",
    "per field": (
        "{Many} per field: {held}. The treatment itself can cause this, or missing or cut "
        "outlines: look at the images first."
    ),
    "gels": (
        "In {repeats}, no gel holds both {condition} and its control, so the difference there can "
        "come from the gel."
    ),
    # Of the page; the line of each condition is in "In short" and in Details.
    "each": "Reproducible: {each}.",
    "total": "{n} of {of} {are} reproducible. “In short” has the answer for each condition.",
    "not known": "Not known. “In short” has the reason for each condition.",
}
UNDECLARED = "Not compared: it is under none of the controls that you named."
FEW = 5  # conditions with their own count in the answer of the page
MORE = "And {n} more."
MANY = 12  # conditions named in one text
# The same, for "In short".
SHORT = {
    "all": "Yes, for all {of}: {names}.",
    "some": "Yes, for {n} of {of}: {names}.",
    "count": "Yes, for {n} of {of}.",
    "none": "No (0 of {of}).",
    "yes": "Yes.",
    "no": "No.",
}
WORDS = {Status.OK: "Differs", Status.CAUTION: "Not reproducible", Status.NOT_ASSESSED: "Not known"}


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
    the size of their differences; an image embedding has its own row, by its name."""
    found = [Group(*part, part[2]["kind"].iloc[0] != "feature") for part in _parts(table)]
    return sorted(found, key=lambda g: (not _reproducible(g.rows).any(), -_size(g.rows)))


def _parts(table: pd.DataFrame) -> Iterator[tuple[str, Any, pd.DataFrame]]:
    for condition, rows in table.groupby("condition", sort=False):
        name, whole = str(condition), rows["kind"].ne("feature")
        if (~whole).any():
            yield name, condition, rows[~whole]
        for feature, own in rows[whole].groupby("feature", sort=False):
            yield (f"{name}, {feature}" if len(rows) > 1 else name), condition, own


def _reproducible(rows: pd.DataFrame) -> pd.Series:
    return rows["result"].eq(rules.REPRODUCIBLE)


def _size(rows: pd.DataFrame) -> float:
    sizes = rows["difference"].abs().where(_reproducible(rows)).dropna()
    sizes = sizes if len(sizes) else rows["difference"].abs().dropna()
    return float(sizes.max()) if len(sizes) else -1.0


def _largest_first(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` by the size of d, the one of the figures (owner, 2026-12-29); without a d (one
    value in each repeat), by the fold change. Equal ones stay in the order of the ranking."""
    folds = rows["change"].astype(str).str.extract(r"^×(\d*\.?\d+)$")[0].astype(float)
    sizes = pd.DataFrame(
        {"d": rows["d"].astype(float).abs(), "fold": np.log(folds.where(folds > 0)).abs()}
    )
    return rows.loc[sizes.sort_values(["d", "fold"], ascending=False, kind="stable").index]


def counted(rows: pd.DataFrame) -> dict[str, Any]:
    """The values of an answer that counts the reproducible features of ``rows`` and names those
    with the largest difference first."""
    yes = _largest_first(rows[_reproducible(rows)])
    return {**of(len(yes), len(rows), "feature"), "names": names(yes["feature"])}


def short(words: Words, group: Group, named: bool = True) -> str:
    """The answer of one condition for "In short"; ``named``: with the features' names."""
    if said := why_not(words, group.rows):
        return said
    yes = _reproducible(group.rows)
    if group.whole:
        return words(SHORT["yes" if yes.all() else "no"])
    kind = "all" if yes.all() and len(yes) > 1 else "some" if yes.any() else "none"
    kind = "count" if kind == "some" and not named else kind
    return words(SHORT[kind], **counted(group.rows))


def total(words: Words, held: list[Group]) -> str:
    """The answer for all the conditions together: a count for each when they are few."""
    rows = [group.rows for group in held if not why_not(words, group.rows)]
    if not rows:
        return why_not(words, held[0].rows) if len(held) == 1 else ANSWERS["not known"]
    if len(held) <= FEW:
        return words(ANSWERS["each"], each="; ".join(_count(words, group) for group in held))
    yes = sum(int(_reproducible(own).sum()) for own in rows)
    return words(ANSWERS["total"], **of(yes, sum(map(len, rows)), "result"))


def _count(words: Words, group: Group) -> str:
    """``BI-2536 9 of 14 features``; an image embedding: yes or no."""
    if why_not(words, group.rows):
        return f"{group.name} not known"
    yes = _reproducible(group.rows)
    if group.whole:
        return f"{group.name} {'yes' if yes.all() else 'no'}"
    return f"{group.name} {yes.sum()} of {words('{of}', **of(1, len(yes), group.word))}"


def answer(words: Words, group: Group) -> str:
    """The answer of one condition; when it cannot be compared, with how many features are
    candidates, of how many the randomization test was run for."""
    if said := why_not(words, group.rows):
        run = group.rows["candidate"].dropna()
        counts = of(int(run.sum()), len(run), "feature")
        found = words(ANSWERS["candidates"], **counts) if len(run) else ""
        return f"{said} {found}".strip()
    yes = _reproducible(group.rows)
    if group.whole:
        p = group.rows["p"].iloc[0]
        shown = f" (p {p_value(p)})" if np.isfinite(p) else ""
        return words(ANSWERS["whole yes" if yes.all() else "whole no"], p=shown)
    said = words(ANSWERS["reproducible" if yes.any() else "none"], **counted(group.rows))
    row: Any = next(group.rows.itertuples())
    if row.compared == rules.DONORS:
        said += " " + words(ANSWERS["donors"], donors=row.donors, control=row.control_donors)
    return said


def share(
    words: Words, label: str, named: tuple[Any, Any], shares: tuple[float, float], good: bool
) -> str:
    """The share of the declared rare observations in a condition and its control (``named``)."""
    values = dict(zip(("condition", "control"), named, strict=True))
    values |= dict(zip(("share", "other"), map(percent_fine, shares), strict=True))
    return words(ANSWERS["share yes" if good else "share no"], label=label, **values)


def per_field(words: Words, *lost: tuple[Any, Any, float, float]) -> str:
    """How many observations a field holds, when far from the control's: for each condition, its
    control and the numbers of both, the conditions with the same control together."""
    against: dict[str, list[str]] = {}
    for condition, control, cells, others in lost:
        against.setdefault(f"{_a_field(others)} in {control}", []).append(
            f"{_a_field(cells)} in {condition}"
        )
    held = "; ".join(f"{listing(own, MANY)}, {other}" for other, own in against.items())
    return words(ANSWERS["per field"], held=held)


def gels(words: Words, condition: Any, repeats: list[Any]) -> str:
    """What is said of a condition without a shared gel in ``repeats`` only."""
    named = f"repeat{'s' * (len(repeats) > 1)} {listing([str(r) for r in repeats], 6)}"
    return words(ANSWERS["gels"], repeats=named, condition=condition)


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


def assumes(table: pd.DataFrame | None, lanes: bool = False) -> str:
    """What the answers assume, by what is compared; ``lanes``: of blots whose gels are not
    known."""
    donors = table is not None and len(table) and table["compared"].eq(rules.DONORS).any()
    also = [DONORS_ASSUME] * bool(donors) + [LANES_ASSUME] * lanes
    return " ".join([ASSUMES, *also])
