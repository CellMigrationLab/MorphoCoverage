"""Which observations the pictures of the report show (private; ``_cell_pictures``): a written rule,
made from the table alone, before any image is opened.

- **The features**: the best-ranked ones of the report (``FeatureDiscovery.top``): those
  reproducible across repeats first, then the other candidates, the largest difference first.
- **The conditions**: the control, then those the feature is reproducible for, those it is a
  candidate for and the others, each by the size of the difference.
- **The repeats**: the first ``REPEATS`` of each condition, and every condition shown in them. In
  an unpaired design each condition has repeats of its own, and all of them are seen.
- **The observations**, in each condition and biological repeat: the ``TYPICAL`` ones with values
  closest to the median of that condition in that repeat, and the one closest to each of the
  ``RANGE`` percentiles. Equal distances: the order of the field's name, then of the outline's
  number. An observation without a value is not counted.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN, sorted_labels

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
    parts = [_closest(values, float(values["value"].median()), TYPICAL)]
    parts[0] = parts[0].assign(view="typical", chosen_as="typical")
    for name, percentile in RANGE.items():
        target = float(np.percentile(values["value"], percentile))
        parts.append(_closest(values, target, 1).assign(view="range", chosen_as=name))
    chosen = pd.concat(parts)
    chosen["order"] = chosen.groupby("view").cumcount()
    return chosen.assign(in_group=len(values)).drop(columns="distance")


def _conditions(tests: pd.DataFrame, present: set[Any]) -> dict[Any, str]:
    """The conditions of one feature's ``tests`` in the order shown, each with its mark."""
    marks = np.where(tests["confirmed"].astype(bool), 2, tests["passes"].astype(int))
    ranked = tests.assign(mark=marks, size=tests["d"].abs())
    ranked = ranked.sort_values(["mark", "size"], ascending=False, kind="stable")
    named = {2: "reproducible", 1: "candidate", 0: ""}
    found = dict.fromkeys(tests["control_condition"].dropna(), "control")
    for row in ranked.itertuples():
        found.setdefault(row.condition, named[int(row.mark)])
    return {name: mark for name, mark in found.items() if name in present}


def choose(result: Any, objects: pd.DataFrame, named: pd.DataFrame) -> list[Shown]:
    """What to show of the report ``result``: ``objects`` are its observations, whose folder names
    lead to the images, ``named`` the same rows with the conditions and repeats of the report."""
    discovery = result.discovery
    if discovery is None:
        return []
    ranked = [f for f in discovery.top(len(discovery.ranking)) if f in objects.columns]
    held = pd.DataFrame({key: objects[key].astype(str) for key in KEY if key in objects})
    held = (
        held.reindex(columns=[*KEY])
        .fillna("single")
        .assign(**{LABEL: pd.to_numeric(objects[LABEL]).astype(int)})
    )
    held["shown_condition"] = named[CONDITION_COLUMN].to_numpy()
    held["shown_repeat"] = named[REPEAT_COLUMN].to_numpy()
    return [_shown(discovery.tests, held, objects, name) for name in ranked[:FEATURES]]


def _shown(tests: pd.DataFrame, held: pd.DataFrame, objects: pd.DataFrame, feature: str) -> Shown:
    """The observations shown for one ``feature``."""
    values = held.assign(value=pd.to_numeric(objects[feature]).to_numpy(float))
    values = values[np.isfinite(values["value"])]
    every = _conditions(tests[tests["feature"] == feature], set(values["shown_condition"]))
    conditions = dict(list(every.items())[:CONDITIONS])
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
