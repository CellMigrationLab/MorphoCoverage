"""How precise each well's mean is now, and about how many fields the precision rule needs in all
(private; "Did I image enough?"; owner, 26 December 2026).

"No rule met" left out the two numbers a reader asks for: how far am I, and how many more.

- **Now**: the standard error of the mean from the fields imaged, as a share of the mean, with
  whole fields as the unit (the mean-precision rule's own estimate, before its upper limit).
- **In all**: the fewest fields at which the rule would be met if further fields vary as these
  do. The rule asks that the *upper limit* of the standard error be small, so the projection
  takes both the error, which falls with the square root of the fields, and the margin of the
  upper limit, which narrows with more fields (the chi-square one; the rule's own limit, a
  bootstrap of whole fields, is close to it). A field without a value adds nothing to the
  precision (owner, 22 December 2026, #417): the projection counts the fields holding one, then
  the fields to image at the share of fields that hold one here. A guide, not a promise. Where the
  rule is met, the same projection says how many fields are enough, never more than imaged.
- **From ``MIN_FIELDS`` fields holding a value on** (owner, 27 December 2026): from 2 the number
  is half the real need or less in about 40% of simulated wells, from 5 in 9 to 20%. Below, the
  error now is given alone, with the reason, and the wells without a number are counted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .._style import low_to_high, wrap
from .._wording import count, percent_fine, rate
from ..sampling_unit._fields_text import rounded_fields
from ..sampling_unit._text_bank import section
from ..sampling_unit.contrast_sampling import MIN_FIELDS
from ..sampling_unit.experiment_needs import MOST_FIELDS
from ..statistics import sd_upper_bound_factor
from ..strategies._averaging_cv import BOUND_FIELDS
from ..strategies.scalar_precision import ScalarPrecisionStrategy
from ..sufficiency import rules_on_acquired

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from .setup import Setup

TEXT = section("targets")


def fields_in_all(error: float, fields: int, target: float, filled: int | None = None) -> float:
    """The fewest fields to image at which the upper limit of the standard error reaches
    ``target``, from the ``error`` with ``fields`` now, ``filled`` of them holding a value (all
    without it) and as large a share of the further ones; ``inf`` beyond ``MOST_FIELDS``."""
    filled = fields if filled is None else filled
    spread = error * np.sqrt(filled)
    for n in range(BOUND_FIELDS, MOST_FIELDS * filled // fields + 1):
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
    """Per feature and well: the ``fields`` imaged and how many are ``filled`` (hold a value), the
    standard ``error`` of the mean now, the rule's ``target``, the fields it ``needs`` in all, those
    the mean is ``precise_with`` (fewer than imaged where the rule is met) and the ``unit``
    measured. ``needs`` is NaN where the rule is met, it and ``precise_with`` below ``MIN_FIELDS``
    filled fields, ``error`` and ``filled`` where no error can be estimated; None without the rule
    per field."""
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
        filled = int(mine["fovs_with_objects"]) if np.isfinite(error) else np.nan
        needs = enough = np.nan
        if filled >= MIN_FIELDS:
            enough = fields_in_all(error, fields, rule.target_cv, filled)
            if limit["verdict"] == "stop":
                enough = min(enough, float(fields))
            else:
                needs = enough = max(enough, fields + 1.0)
        rows.append(
            {
                "feature": feature_of[mine["config_id"]],
                "fields": fields,
                "filled": filled,
                "error": error,
                "target": rule.target_cv,
                "needs": needs,
                "precise_with": enough,
                "unit": setup.unit_words,
            }
        )
    return pd.DataFrame(rows)


def _without_number(mine: pd.DataFrame, word: str, fields: str) -> str:
    """How many wells of ``mine`` have no number of fields needed in all, and why; empty when
    every well has one or meets the rule."""
    unestimated = int(mine["error"].isna().sum())
    missing = unestimated + int((mine["filled"] < MIN_FIELDS).sum())
    if not missing:
        return ""
    unit = mine["unit"].iloc[0]
    holding = "" if unit in (fields, "fields", "images") else f" with {unit}"
    why = TEXT.precision["few fields"].format(least=MIN_FIELDS, fields=fields, holding=holding)
    if unestimated == missing:
        why = TEXT.precision["no error"]
    elif unestimated:
        why += TEXT.precision["no error either"].format(unestimated=unestimated)
    where = "The" if len(mine) == 1 else f"For {count(missing, word)} the"
    return TEXT.precision["not given"].format(where=where, fields=fields, why=why)


def now_line(now: Any, feature: str, word: str, fields: str) -> str:
    """``The standard error of the mean is now 4.8% of the mean, with 7 images. If further
    images vary as these do, the rule needs about 16 images in all.``, and the wells
    without such a number (``_without_number``); empty when no well has a standard error."""
    every = now[now["feature"] == feature] if now is not None else pd.DataFrame()
    mine = every.dropna(subset=["error"]) if len(every) else every
    if not len(mine):
        return ""
    one = len(every) == 1
    errors = [percent_fine(e) for e in (mine["error"].min(), mine["error"].max())]
    imaged = sorted({int(n) for n in mine["fields"]})
    whose, per = ("the", "") if one else (f"each {word}’s", f" per {word}")
    where = "" if len(mine) == len(every) else f", in {len(mine)} of {count(len(every), word)}"
    said = TEXT.precision["text"].format(
        whose=whose,
        error=low_to_high(*errors),
        fields_now=low_to_high(str(imaged[0]), str(imaged[-1])),
        fields=fields,
        per=per,
        where=where,
    )
    if ((mine["error"] <= mine["target"]) & mine["needs"].notna()).any():
        said += " " + TEXT.precision["limit"].format(most=rate(mine["target"].iloc[0]))
    return said + _still_needed(mine, every, word, fields)


def _still_needed(mine: pd.DataFrame, every: pd.DataFrame, word: str, fields: str) -> str:
    """The fields the rule still needs, and the wells without a number, as ``now_line`` ends."""
    one = len(every) == 1
    missing = _without_number(every, word, fields)
    open_ = mine["needs"].dropna()
    known = open_[np.isfinite(open_)]
    if not len(open_):
        return missing
    if not len(known):
        return TEXT.precision["too many"].format(most=MOST_FIELDS, fields=fields, missing=missing)
    ends = [rounded_fields(n) for n in (known.min(), known.max())]
    more = " or more" if len(known) < len(open_) else ""
    where = "" if one else f" per {word}"
    still = "" if len(open_) == len(every) else f" in the {count(len(open_), word)} not there yet"
    if missing and still:  # those without a number are not there yet either
        still = f" in {count(len(open_), word)}"
    return " " + TEXT.precision["needed"].format(
        fields=fields,
        needed=low_to_high(str(ends[0]), str(ends[1])),
        more=more,
        where=where,
        still=still,
        missing=missing,
    )


def with_precision_now(
    document: MicroscopistReport, now: Any, setup: Setup, word: str, fields: str
) -> MicroscopistReport:
    """The report with ``now_line`` of the readout at the end of "Did I image enough?"."""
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
