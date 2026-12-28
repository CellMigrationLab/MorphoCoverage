"""“Do the conditions differ?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..._control import VS
from ..._style import Status
from ..._wording import p_value, percent_fine
from ...sampling_unit import result_rules as rules
from .compared import why_not
from .words import Words, names, of

TITLE = "Do the conditions differ?"
GENERAL = (
    "Two questions for each feature. Do the {many} differ on average (candidate, "
    "exploratory)? Is the difference reproducible? Reproducible does not mean large: read the "
    "size of the difference too. With few repeats, small differences are missed. "
    "About 1 test in 20 gives p of 0.05 or less by chance. “Not "
    "reproducible” does not show that there is no difference. With several controls, also compare "
    "the controls with each other: a condition can differ from its control as much as two controls "
    "differ."
)
ASSUMES = "The repeats are independent experiments."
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
        "{Many} per field: {cells} in {condition}, {others} in {control}. Missing or cut outlines "
        "can cause this: check them first."
    ),
}
# The same, for "In short".
SHORT = {
    "all": "Yes, for all {of}: {names}.",
    "some": "Yes, for {n} of {of}: {names}.",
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


def groups(table: pd.DataFrame, features: Sequence[str] = ()) -> list[Group]:
    """The conditions of ``ResultAnswers.table``, those with a reproducible result first, then by
    the size of their differences; an image embedding has its own row, by its name. ``features``:
    the order in which the features are named."""
    several = table["control"].astype(str).nunique() > 1
    found = []
    for name, condition, mine in _parts(table, several):
        whole = mine["kind"].iloc[0] != "feature"
        place = {str(f): i for i, f in enumerate(features)}
        at = [place.get(str(f), len(place)) for f in mine["feature"]]
        rows = mine.assign(_at=at).sort_values("_at", kind="stable").drop(columns="_at")
        found.append(Group(name, condition, rows, whole))
    return sorted(found, key=lambda g: (not _reproducible(g.rows).any(), -_size(g.rows)))


def _parts(table: pd.DataFrame, several: bool) -> Iterator[tuple[str, Any, pd.DataFrame]]:
    # With several controls the features' conditions are "X vs Y", an embedding's is "X".
    plain = table["condition"].astype(str).str.split(VS).str[0]
    for (alone, control), rows in table.groupby([plain, "control"], sort=False):
        name = f"{alone}{VS}{control}" if several else str(rows["condition"].iloc[0])
        whole, condition = rows["kind"].ne("feature"), rows["condition"].iloc[0]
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


def counted(rows: pd.DataFrame) -> dict[str, Any]:
    """The values of an answer that counts the reproducible features of ``rows``."""
    yes = _reproducible(rows)
    return {**of(int(yes.sum()), len(rows), "feature"), "names": names(rows.loc[yes, "feature"])}


def short(words: Words, group: Group) -> str:
    """The answer of one condition for "In short"."""
    if said := why_not(words, group.rows):
        return said
    yes = _reproducible(group.rows)
    if group.whole:
        return words(SHORT["yes" if yes.all() else "no"])
    kind = "all" if yes.all() and len(yes) > 1 else "some" if yes.any() else "none"
    return words(SHORT[kind], **counted(group.rows))


def answer(
    words: Words, group: Group, candidates: tuple[int, int] | None = None, p: float = np.nan
) -> str:
    """The answer of one condition; ``candidates``: how many features are, of how many the
    randomization test was run for (named when the condition cannot be compared); ``p``: an image
    embedding's."""
    if said := why_not(words, group.rows):
        found = "" if not candidates else words(ANSWERS["candidates"], **of(*candidates, "feature"))
        return f"{said} {found}".strip()
    yes = _reproducible(group.rows)
    if group.whole:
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


def per_field(words: Words, condition: Any, control: Any, cells: float, others: float) -> str:
    """How many observations a field holds, when far from the control's."""
    held = [f"{n:.0f}" if n >= 9.95 or n == 0 else f"{n:.1f}" for n in (cells, others)]
    return words(
        ANSWERS["per field"], condition=condition, control=control, cells=held[0], others=held[1]
    )


def status(table: pd.DataFrame) -> Status:
    """Whether a condition differs, none does, or it is not known."""
    if _reproducible(table).any():
        return Status.OK
    known = table["compared"].isin((rules.COMPARED, rules.DONORS)).any()
    return Status.CAUTION if known else Status.NOT_ASSESSED


def assumes(table: pd.DataFrame | None) -> str:
    """What the answers assume, by what is compared."""
    donors = table is not None and len(table) and table["compared"].eq(rules.DONORS).any()
    return f"{ASSUMES} {DONORS_ASSUME}" if donors else ASSUMES
