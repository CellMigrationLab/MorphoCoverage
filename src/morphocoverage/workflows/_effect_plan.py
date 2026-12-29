"""In words, how many fields keep the difference from the control, in the plan (“How many fields
should I image next time?”; #81).

``optimise`` judges each well's own mean, fingerprint and rare state. With a control it also asks
whether ``k`` fields a side keep the readout's difference from the control
(``retrospective.effect_preservation``: Cohen's d within one biological repeat, against fields
held back), at the numbers of fields, held-back share, splits and draws of the plan. Its size is
kept when d is within ``DEFAULT_TOLERANCE`` of the held-back one with the same sign, its direction
when the sign is the same. The plan prints, per condition, the lowest shares **among the repeats
that could be judged**, how many splits those rest on, and every repeat that could not be judged
with its reason. More fields measure one repeat better; they are never more biological repeats,
which the text says once. ``_report_steps.effect_in_plan`` runs it.
"""

from __future__ import annotations

from textwrap import dedent

import pandas as pd

from .._style import DASH, table, wrap
from .._wording import count, listing, number, percent
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..retrospective import EffectPreservation
from ..retrospective.effect_preservation import BEYOND, NO_CONTROL, OK, SHALLOW, UNCLEAR
from ..sampling_unit._text_bank import section
from ..schema import observation_words

TEXT = section("document")

SHOWN = 12
_PAIR = [CONDITION_COLUMN, REPEAT_COLUMN]
# Why a condition was not judged in a repeat, in words.
_WHY = {NO_CONTROL: "no control", SHALLOW: "shallow", UNCLEAR: "unclear", BEYOND: "beyond"}


def _wrapped(text: str) -> str:
    """``text`` wrapped for the report, which indents the block by two columns."""
    return dedent(wrap(text, 2))


def _lowest(rows: pd.DataFrame, k: int) -> str:
    """The lowest shares over the repeats judged at ``k`` fields: ``direction / size``."""
    judged = rows[(rows["fovs"] == k) & (rows["status"] == OK)]
    if judged.empty:
        return DASH
    return f"{percent(judged['same_direction'].min())} / {percent(judged['share'].min())}"


def _splits(rows: pd.DataFrame) -> str:
    """The splits whose held-back fields showed the difference, fewest to most over repeats."""
    low, high = int(rows["evaluable_splits"].min()), int(rows["evaluable_splits"].max())
    return f"{low if low == high else f'{low} to {high}'} of {int(rows['splits'].max())}"


def _not_judged(frame: pd.DataFrame, units: str) -> list[str]:
    """Each condition and repeat without a judged number of fields, under its reason, then the
    judged ones too small for the larger numbers, whose columns rest on the other repeats."""
    found: dict[str, list[str]] = {}
    small = []
    for (condition, repeat), rows in frame.groupby(_PAIR, sort=False, dropna=False):
        status = set(rows["status"])
        if OK not in status:
            why = next(reason for reason in _WHY if reason in status)
            found.setdefault(why, []).append(f"{condition} in {repeat}")
        elif BEYOND in status:
            most = int(rows.loc[rows["status"] == OK, "fovs"].max())
            small.append(f"{condition} in {repeat} (up to {most})")
    lines = [
        _wrapped(
            f"Not judged, {TEXT.effect[_WHY[why]].format(many=units)}: {listing(found[why], 6)}."
        )
        for why in _WHY
        if why in found
    ]
    if small:
        lines.append(_wrapped(TEXT.effect["too few"].format(conditions=listing(small, 6))))
    return lines


def effect_text(effect: EffectPreservation) -> str:
    """The question, one row per condition judged, and what was not judged, in sentences."""
    settings, frame = effect.settings, effect.table
    units = observation_words(settings)[1]
    judged = frame[frame["status"] == OK]
    title = TEXT.effect["title"].format(feature=settings["feature"])
    named = judged[CONDITION_COLUMN].drop_duplicates().tolist()
    if not named:
        return "\n".join([_wrapped(f"{title}: cannot be judged here."), *_not_judged(frame, units)])
    counts = settings["fov_counts"]
    rows = []
    for condition in named[:SHOWN]:
        own = judged[judged[CONDITION_COLUMN] == condition]
        repeats = frame.loc[frame[CONDITION_COLUMN] == condition, REPEAT_COLUMN].nunique()
        found = f"{own[REPEAT_COLUMN].nunique()} of {repeats}"
        rows.append([condition, found, _splits(own), *(_lowest(own, k) for k in counts)])
    header = ["condition", "repeats judged", "splits used", *(str(k) for k in counts)]
    intro = TEXT.effect["text"].format(title=title, tolerance=number(settings["tolerance"]))
    parts = [_wrapped(intro), table(rows, header, align="lrr" + "r" * len(counts))]
    more = len(named) - SHOWN
    if more > 0:
        parts.append(f"{count(more, 'more condition')} in results['effect'].table.")
    return "\n".join(
        [*parts, *_not_judged(frame, units), _wrapped(TEXT.effect["limits"].format(many=units))]
    )
