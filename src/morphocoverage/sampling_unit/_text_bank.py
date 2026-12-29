"""The text of the report (private): ``report_text/`` holds one TOML file for each
section, with every sentence that it can show, and those of the text report and the legends
(``tests``, ``sampling``, ``feature_legend``). Python decides which one is shown.

A sentence has places in braces: in capitals a number or word of the rules (``RULES``, filled
here), else the words of what was measured (``words``) and what the caller gives.
"""

from __future__ import annotations

import re
import tomllib
from fractions import Fraction
from functools import cache
from importlib.resources import files
from types import SimpleNamespace
from typing import Any

from .._statistics_roles import REPRODUCIBILITY_ROLE, UNPAIRED_ROLE
from .._too_few import MIN_PER_REPEAT, MIN_VALUES
from .._wording import NOT_CORRECTED, percent, rate
from ..embedding import MIN_FEATURES
from ..separation import K
from ..statistics import ALPHA, POWER
from ..strategies._averaging_cv import BOUND_FIELDS
from . import _condition_similarity, contrast_cells, repeat_plan
from . import result_rules as rules
from .contrast_repeats import TREND_REPEATS

_POWER = Fraction(POWER).limit_denominator(100)
# What a sentence takes from the rules: written once, where the rule is.
RULES = {
    "ALIKE": f"{_condition_similarity.ALIKE:g}",
    "ALPHA": f"{ALPHA:g}",
    "BALANCED_DRAWS": f"{contrast_cells.BALANCED_DRAWS}",
    "BOUND_FIELDS": f"{BOUND_FIELDS}",
    "CHANCE": f"{_POWER.numerator} in {_POWER.denominator}",
    "CLUSTERING": "agglomerative hierarchical clustering, average linkage",
    "FINE_SD": f"{rules.FINE_SD:g}",
    "FOLLOW_SD": f"{rules.FOLLOW_SD:g}",
    "IMBALANCE": percent(contrast_cells.IMBALANCE - 1),
    "MARGIN": f"{repeat_plan.MARGIN:g}",
    "MAX_REPEATS": f"{repeat_plan.MAX_REPEATS}",
    "MIN_BALANCED": f"{contrast_cells.MIN_BALANCED}",
    "MIN_FEATURES": f"{MIN_FEATURES}",
    "MIN_PER_REPEAT": f"{MIN_PER_REPEAT}",
    "MIN_VALUES": f"{MIN_VALUES}",
    "NEAR": percent(rules.NEAR),
    "NEIGHBOURS": f"{K}",
    "NOT_CORRECTED": NOT_CORRECTED,
    "POWER": percent(POWER),
    "RARE_CHANCE": rate(rules.RARE_CHANCE),
    "RARE_FIELDS_IN": f"{1 / rules.RARE_SHARE:g}",
    "REPRODUCIBILITY_ROLE": REPRODUCIBILITY_ROLE,
    "SIMILARITY_FIELDS": f"{_condition_similarity.MIN_FIELDS}",
    "SMALL_D": f"{rules.SMALL_D:g}",
    "STABLE_SD": f"{rules.STABLE_SD:g}",
    "TREND_REPEATS": f"{TREND_REPEATS}",
    "TRUSTED": percent(_condition_similarity.TRUSTED),
    "TYPICAL_BETWEEN": " to ".join(f"{sd:g}" for sd in contrast_cells.TYPICAL_BETWEEN),
    "UNPAIRED_ROLE": UNPAIRED_ROLE,
    **{
        name: str(getattr(rules, name))
        for name in (
            *("MANY_GUIDE", "MIN_FIELDS", "MIN_REPEATS", "NOT_MATCHED", "NO_SHARED"),
            *("OTHER_GELS", "PLANNED_REPEATS", "PRACTICAL", "RARE_FIELDS", "SHARE_WORDS"),
        )
    },
}


def _filled(value: Any) -> Any:
    """``value`` with the places of the rules filled, tables and lists included."""
    if isinstance(value, dict):
        return {key: _filled(held) for key, held in value.items()}
    if isinstance(value, list):
        return tuple(map(_filled, value))
    if not isinstance(value, str):
        return value
    # A long sentence is on several lines of its file.
    text = value.replace("\n", " ").strip() if "\n" in value else value
    return re.sub(r"\{([A-Z_]{2,})\}", lambda place: RULES[place[1]], text)


@cache
def section(name: str) -> SimpleNamespace:
    """The texts of the section ``name``: each key of its file is an attribute."""
    text = files("morphocoverage").joinpath("report_text", f"{name}.toml").read_text("utf-8")
    return SimpleNamespace(**_filled(tomllib.loads(text)))


__all__ = ["RULES", "section"]
