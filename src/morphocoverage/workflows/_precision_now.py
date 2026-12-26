"""How precise each well's mean is now, and about how many fields the precision rule needs in all
(private; "Did I sample enough?"; owner, 26 December 2026).

"No rule met" left out the two numbers a reader asks for: how far am I, and how many more.

- **Now**: the standard error of the mean from the fields imaged, as a share of the mean, with
  whole fields as the unit (the mean-precision rule's own estimate, before its upper limit).
- **In all**: the fewest fields at which the rule would be met if further fields vary as these
  do. The rule asks that the *upper limit* of the standard error be small, so the projection
  takes both the error, which falls with the square root of the fields, and the margin of the
  upper limit, which narrows with more fields (the chi-square one; the rule's own limit, a
  bootstrap of whole fields, is close to it). A field without a value adds nothing to the
  precision (owner, 22 December 2026, #417): the projection counts the fields holding one, then
  the fields to image at the share of fields that hold one here. A guide, not a promise.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .._style import low_to_high, wrap
from .._wording import count, percent_fine
from ..sampling_unit._fields_text import rounded_fields
from ..statistics import sd_upper_bound_factor
from ..strategies._averaging_cv import BOUND_FIELDS
from ..strategies.scalar_precision import ScalarPrecisionStrategy
from ..sufficiency import rules_on_acquired

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from .setup import Setup

# Beyond this many fields no number is given.
_MOST = 1000


def fields_in_all(error: float, fields: int, target: float, filled: int | None = None) -> float:
    """The fewest fields to image at which the upper limit of the standard error reaches
    ``target``, from the ``error`` with ``fields`` now, ``filled`` of them holding a value (all
    without it) and as large a share of the further ones; ``inf`` beyond ``_MOST``."""
    filled = fields if filled is None else filled
    spread = error * np.sqrt(filled)
    for n in range(BOUND_FIELDS, _MOST * filled // fields + 1):
        if spread * sd_upper_bound_factor(n - 1) / np.sqrt(n) <= target:
            return float(-(-n * fields // filled))  # whole fields, rounded up
    return np.inf


def _field_rule(setup: Setup) -> ScalarPrecisionStrategy | None:
    """The readout's mean-precision rule per field, judged as fields come in; None without."""
    for rule in setup.stopping_rules():
        if not isinstance(rule, ScalarPrecisionStrategy) or rule.pilot_fovs is not None:
            continue
        if rule.resampling_unit == "fov" and rule.sd_estimate == "upper_95":
            return rule
    return None


def precision_now(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, features: Sequence[str]
) -> pd.DataFrame | None:
    """Per feature and well: the ``fields`` imaged, the standard ``error`` of the mean now, the
    rule's ``target`` and the fields it ``needs`` in all, NaN where it is met; None without the
    rule per field."""
    rule = _field_rule(setup)
    if rule is None:
        return None
    rules, feature_of, now = [], {}, {}
    for feature in features:
        for estimate in ("upper_95", "point"):
            own = replace(rule, feature=feature, sd_estimate=estimate)
            rules.append(own)
            feature_of[own.config_id] = feature
            now[own.config_id] = estimate == "point"
    final = rules_on_acquired(
        objects,
        fovs,
        feature_cols=list(features),
        strategies=rules,
        objective=setup.objective(),
        **setup.common,
    ).final
    if "q.averaging_cv" not in final:
        return None
    point = final["config_id"].map(now).astype(bool)
    rows = []
    for (_, mine), (_, limit) in zip(
        final[point].iterrows(), final[~point].iterrows(), strict=True
    ):
        error, fields = float(mine["q.averaging_cv"] or np.nan), int(mine["n_fovs"])
        if not np.isfinite(error):
            continue
        met = limit["verdict"] == "stop"
        filled = int(mine["fovs_with_objects"])
        needs = np.nan if met else fields_in_all(error, fields, rule.target_cv, filled)
        rows.append(
            {
                "feature": feature_of[mine["config_id"]],
                "fields": fields,
                "error": error,
                "target": rule.target_cv,
                "needs": needs if met else max(needs, fields + 1.0),
            }
        )
    return pd.DataFrame(rows, columns=["feature", "fields", "error", "target", "needs"])


def now_line(now: Any, feature: str, word: str, fields: str) -> str:
    """``The standard error of the mean is now 4.8% of the mean, with 7 images. If further
    images vary as these do, the rule needs about 16 images in all.``; empty without numbers."""
    mine = now[now["feature"] == feature] if now is not None else pd.DataFrame()
    if not len(mine):
        return ""
    one = len(mine) == 1
    errors = [percent_fine(e) for e in (mine["error"].min(), mine["error"].max())]
    imaged = sorted({int(n) for n in mine["fields"]})
    said = (
        f"The standard error of {'the' if one else f'each {word}'}{'' if one else chr(8217) + 's'}"
        f" mean is now {low_to_high(*errors)} of the mean, "
        f"with {low_to_high(str(imaged[0]), str(imaged[-1]))} {fields}"
        f"{'' if one else f' per {word}'}."
    )
    open_ = mine["needs"].dropna()
    known = open_[np.isfinite(open_)]
    if not len(open_):
        return said
    if not len(known):
        return f"{said} The rule would need more than {_MOST} {fields}."
    ends = [rounded_fields(n) for n in (known.min(), known.max())]
    more = " or more" if len(known) < len(open_) else ""
    where = "" if one else f" per {word}"
    still = "" if len(open_) == len(mine) else f" in the {count(len(open_), word)} not there yet"
    return (
        f"{said} If further {fields} vary as these do, the rule needs about "
        f"{low_to_high(str(ends[0]), str(ends[1]))}{more} {fields}{where} in all{still}: a guide."
    )


def with_precision_now(
    document: MicroscopistReport, now: Any, setup: Setup, word: str, fields: str
) -> MicroscopistReport:
    """The report with ``now_line`` of the readout at the end of "Did I sample enough?"."""
    said = now_line(now, setup.readout, word, fields)
    if not said or "enough" not in document.sections:
        return document
    line = wrap(f"{setup.readout}: {said[:1].lower()}{said[1:]}", 2, hang=4)
    sections, short = dict(document.sections), dict(document.short)
    for held in (sections, short):
        if "enough" in held:
            held["enough"] = f"{held['enough']}\n\n{line}"
    return replace(document, sections=sections, short=short)


__all__ = ["fields_in_all", "now_line", "precision_now", "with_precision_now"]
