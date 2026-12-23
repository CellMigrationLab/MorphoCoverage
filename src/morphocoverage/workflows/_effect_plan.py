"""In words, how many fields keep the difference from the control, in the plan (question 4; #81).

``optimise`` judges each well's own mean, fingerprint and rare state. With a control it also asks
whether ``k`` fields a side keep the readout's difference from the control
(``retrospective.effect_preservation``: Cohen's d within one biological repeat, against fields
held back), at the numbers of fields, held-back share, splits and draws of the plan. Its size is
kept when d is within ``DEFAULT_TOLERANCE`` of the held-back one with the same sign, its direction
when the sign is the same. The plan prints each condition's weakest repeat. More fields measure
one repeat better; they are never more biological repeats, which the text says once.
``_report_steps.effect_in_plan`` runs it.
"""

from __future__ import annotations

import pandas as pd

from .._style import DASH, table, wrap
from .._wording import count, listing, number, percent
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..retrospective import EffectPreservation
from ..retrospective.effect_preservation import OK

SHOWN = 12


def _weakest(rows: pd.DataFrame, k: int) -> str:
    """The lowest shares over the repeats judged at ``k`` fields: ``direction / size``."""
    judged = rows[(rows["fovs"] == k) & (rows["status"] == OK)]
    if judged.empty:
        return DASH
    return f"{percent(judged['same_direction'].min())} / {percent(judged['share'].min())}"


def effect_text(effect: EffectPreservation) -> str:
    """The question, one row per condition judged, and what was not judged, in sentences."""
    settings, frame = effect.settings, effect.table
    judged = frame[frame["status"] == OK]
    title = f"Fields that keep the difference from the control ({settings['feature']})"
    every = frame[CONDITION_COLUMN].drop_duplicates().tolist()
    named = judged[CONDITION_COLUMN].drop_duplicates().tolist()
    without = [c for c in every if c not in named]
    if not named:
        return wrap(
            f"{title}: cannot be judged here. In no biological repeat do the fields held back "
            "show the difference themselves (its 95% interval includes 0, or too few fields)."
        )
    counts = settings["fov_counts"]
    rows = []
    for condition in named[:SHOWN]:
        own = judged[judged[CONDITION_COLUMN] == condition]
        repeats = frame.loc[frame[CONDITION_COLUMN] == condition, REPEAT_COLUMN].nunique()
        found = f"{own[REPEAT_COLUMN].nunique()} of {repeats}"
        rows.append([condition, found, *(_weakest(own, k) for k in counts)])
    header = ["condition", "repeats judged", *(str(k) for k in counts)]
    parts = [
        wrap(
            f"{title}. By fields per side, how often random fields kept its direction / its size "
            f"(d within {number(settings['tolerance'])}), in each condition's weakest repeat:"
        ),
        table(rows, header, align="lr" + "r" * len(counts)),
    ]
    more = len(named) - SHOWN
    if more > 0:
        parts.append(wrap(f"{count(more, 'more condition')} in results['effect'].table."))
    if without:
        parts.append(
            wrap(
                f"Not judged, as the fields held back do not show a difference: {listing(without)}."
            )
        )
    parts.append(
        wrap(
            "More fields measure each biological repeat better. They do not replace biological "
            "repeats, which show whether the difference comes back."
        )
    )
    return "\n".join(parts)


__all__ = ["effect_text"]
