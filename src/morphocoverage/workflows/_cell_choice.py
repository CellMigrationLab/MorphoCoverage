"""Which observations the pictures of the report show (private; ``_cell_pictures``): a written rule,
made from the table alone, before any image is opened.

- **The features**: the best-ranked ones of the report (``FeatureDiscovery.top``): those
  reproducible across repeats first, then the other candidates, the largest difference first. One
  that says nearly the same as a feature already shown is skipped: both are in one group of the
  heatmap's clustered order (``feature_groups``).
- **The conditions**: the control, those the feature is reproducible for, those it is a candidate
  for and the others, each by the size of the difference, up to ``CONDITIONS``; shown in the
  report's order (the control first, then by name), the same for every feature.
- **The repeats**: the first ``REPEATS`` of each condition, and every condition shown in them. In
  an unpaired design each condition has repeats of its own, and all of them are seen.
- **The observations**, in each condition and biological repeat: the ``TYPICAL`` ones with values
  closest to the median of that condition in that repeat, and the one closest to each of the
  ``RANGE`` percentiles, each once: of two observations the low and the high one, one alone is
  the middle. Equal distances: the order of the field's name, then of the outline's number. An
  observation without a value is not counted.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN, sorted_labels
from ..sampling_unit._condition_similarity import feature_groups

# Presets of the page: how much is shown, never what is tested.
FEATURES, CONDITIONS, REPEATS, TYPICAL = 3, 5, 8, 3
RANGE = {"low": 10, "middle": 50, "high": 90}
LABEL, POSITION = "label_id", "position_id"
KEY = (CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN, POSITION)


class Shown(NamedTuple):
    """One feature: its conditions in order, each with its mark (``control``, ``reproducible``,
    ``candidate`` or empty), its repeats, the observations chosen (a row for each picture) and
    what was left out."""

    feature: str
    conditions: dict[Any, str]
    repeats: list[Any]
    cells: pd.DataFrame
    left_out: list[str]


def _closest(values: pd.DataFrame, target: float, n: int) -> pd.DataFrame:
    """The ``n`` rows of ``values`` closest to ``target``, by the module's order."""
    apart = values.assign(aimed_at=target, distance=(values["value"] - target).abs())
    order = ["distance", POSITION, TECHNICAL_REPEAT_COLUMN, LABEL]
    return apart.sort_values(order, kind="stable").head(n)


def chosen_in(values: pd.DataFrame) -> pd.DataFrame:
    """The observations of one condition in one repeat (``value`` and the ``KEY``) that are shown:
    ``view`` (typical or range), ``chosen_as`` and ``order``."""
    left = values = values.reset_index(drop=True)
    parts = [_closest(values, float(values["value"].median()), TYPICAL)]
    parts[0] = parts[0].assign(view="typical", chosen_as="typical")
    for name in {1: ["middle"], 2: ["low", "high"]}.get(len(values), RANGE):
        found = _closest(left, float(np.percentile(values["value"], RANGE[name])), 1)
        parts.append(found.assign(view="range", chosen_as=name))
        left = left.drop(found.index)
    chosen = pd.concat(parts)
    chosen["order"] = chosen.groupby("view").cumcount()
    return chosen.assign(in_group=len(values)).drop(columns="distance")


def _conditions(tests: pd.DataFrame, present: set[Any]) -> dict[Any, str]:
    """The conditions of one feature's ``tests``, the first to show first, each with its mark."""
    marks = np.where(tests["confirmed"].astype(bool), 2, tests["passes"].astype(int))
    ranked = tests.assign(mark=marks, size=tests["d"].abs())
    ranked = ranked.sort_values(["mark", "size"], ascending=False, kind="stable")
    named = {2: "reproducible", 1: "candidate", 0: ""}
    found = dict.fromkeys(tests["control_condition"].dropna(), "control")
    for row in ranked.itertuples():
        found.setdefault(row.condition, named[int(row.mark)])
    return {name: mark for name, mark in found.items() if name in present}


def _features(result: Any, columns: Any) -> tuple[list[str], dict[str, str]]:
    """The features to show, and those skipped, each with the one shown that it nearly repeats."""
    alike, ranked = result.results.get("similarity"), result.discovery
    tree = None if alike is None else alike.tree
    group = {} if tree is None else dict(zip(alike.features, feature_groups(tree), strict=True))
    shown: dict[Any, str] = {}
    skipped = {}
    for name in [f for f in ranked.top(len(ranked.ranking)) if f in columns]:
        if (first := shown.get(group.get(name, name))) is not None:
            skipped[name] = first
        elif len(shown) == FEATURES:
            break
        else:
            shown[group.get(name, name)] = name
    return list(shown.values()), skipped


def choose(
    result: Any, objects: pd.DataFrame, named: pd.DataFrame
) -> tuple[list[Shown], dict[str, str]]:
    """What to show of the report ``result``, and the features skipped (``_features``):
    ``objects`` are its observations, whose folder names lead to the images, ``named`` the same
    rows with the conditions and repeats of the report."""
    if result.discovery is None:
        return [], {}
    features, skipped = _features(result, objects.columns)
    held = pd.DataFrame({key: objects[key].astype(str) for key in KEY if key in objects})
    held = (
        held.reindex(columns=[*KEY])
        .fillna("single")
        .assign(**{LABEL: pd.to_numeric(objects[LABEL]).astype(int)})
    )
    held["shown_condition"] = named[CONDITION_COLUMN].to_numpy()
    held["shown_repeat"] = named[REPEAT_COLUMN].to_numpy()
    return [_shown(result.discovery.tests, held, objects, name) for name in features], skipped


def _shown(tests: pd.DataFrame, held: pd.DataFrame, objects: pd.DataFrame, feature: str) -> Shown:
    """The observations shown for one ``feature``."""
    values = held.assign(value=pd.to_numeric(objects[feature]).to_numpy(float))
    values = values[np.isfinite(values["value"])]
    every = _conditions(tests[tests["feature"] == feature], set(values["shown_condition"]))
    kept = sorted_labels(list(every)[:CONDITIONS])
    conditions = {c: every[c] for c in sorted(kept, key=lambda c: every[c] != "control")}
    values = values[values["shown_condition"].isin(list(conditions))]
    held = [values.loc[values["shown_condition"] == name, "shown_repeat"] for name in conditions]
    mine = [sorted_labels(list(repeats.unique())) for repeats in held]
    repeats = list(dict.fromkeys(name for names in mine for name in names[:REPEATS]))
    others = dict.fromkeys(name for names in mine for name in names if name not in repeats)
    left = [str(name) for name in [*list(every)[CONDITIONS:], *others]]
    values = values[values["shown_repeat"].isin(repeats)]
    groups = values.groupby(["shown_condition", "shown_repeat"], sort=False)
    cells = pd.concat([chosen_in(group) for _, group in groups], ignore_index=True)
    return Shown(feature, conditions, repeats, cells, left)


__all__ = ["CONDITIONS", "FEATURES", "KEY", "LABEL", "RANGE", "REPEATS", "TYPICAL", "Shown"]
__all__ += ["choose", "chosen_in"]
