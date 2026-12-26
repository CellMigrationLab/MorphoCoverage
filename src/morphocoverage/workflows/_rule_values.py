"""The values a group's rule was fitted on, wherever the rule is applied (private;
``_html_next``, ``_html_plan``).

With ``Setup.normalize``, or when each experiment has its own control (``PopulationsResult.
normalised``), the groups are found on values divided by the mean of their control in the same
repeat: a rule then reads "width > 2.1" for twice the control, never 2.1 of the table's own
units. The share of cells and of fields a rule labels, and the code shown to label them, divide
the values the same way (``Setup.prepared``). A cell with no such value (its repeat has no
control) is unknown, neither in the group nor out of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pandas as pd

from ..normalize import CONTROL_MEAN
from ..sampling_unit._population_rule import terms_code


def rule_labels(table: pd.DataFrame, terms: Sequence[Sequence[Any]]) -> pd.Series:
    """Which rows of ``table`` a rule's terms pick (a missing value is not picked)."""
    picked = pd.Series(True, index=table.index)
    for feature, op, threshold in terms:
        column = pd.to_numeric(table[feature], errors="coerce").astype(float)
        picked &= column > threshold if op == ">" else column <= threshold
    return picked


def dividing_setup(result: Any) -> Any | None:
    """The ``Setup`` that divides the values as the groups' rules read them, or ``None`` when
    the rules read the values as given."""
    if result.setup.normalize is not None:
        return result.setup
    populations = (getattr(result, "results", {}) or {}).get("populations")
    if not getattr(populations, "normalised", False):
        return None
    return replace(result.setup, normalize=CONTROL_MEAN)


def _features(terms: Sequence[Sequence[Any]]) -> list[str]:
    return list(dict.fromkeys(str(feature) for feature, _, _ in terms))


def group_labels(
    result: Any, objects: pd.DataFrame, fovs: pd.DataFrame, terms: Sequence[Sequence[Any]]
) -> pd.Series:
    """Which of ``objects``, the values as given, a group's rule picks, read as the rule was
    fitted; missing where the divided value is (see the module)."""
    setup = dividing_setup(result)
    if setup is None:
        return rule_labels(objects, terms)
    values = setup.prepared(objects, fovs)
    picked = rule_labels(values, terms)
    known = values[_features(terms)].notna().all(axis=1)
    return picked if known.all() else picked.astype("boolean").where(known)


def labels_code(
    result: Any, name: str, terms: Sequence[Sequence[Any]], labels: pd.Series | None
) -> str:
    """The code that gives ``objects`` its column ``name``: the ``labels`` ``group_labels``
    gives (it needs ``replace``, ``result``, ``objects`` and ``fovs``)."""
    if dividing_setup(result) is None:
        return f"objects[{name!r}] = {terms_code(terms, 'objects')}\n"
    declared = result.setup.normalize is not None
    setup = "result.setup" if declared else f"replace(result.setup, normalize={CONTROL_MEAN!r})"
    code = terms_code(terms, "values")
    if (
        labels is not None and labels.isna().any()
    ):  # no control in the repeat: unknown, never "not in the group"
        code = f"({code}).where(values[{_features(terms)!r}].notna().all(axis=1))"
    return (
        "# The rule reads each value divided by the mean of its control in the same repeat.\n"
        f"values = {setup}.prepared(objects, fovs)\n"
        f"objects[{name!r}] = {code}\n"
    )


def live_labels_words(result: Any) -> str:
    """What the acquisition needs to label a field with the rule; empty for values as given."""
    if dividing_setup(result) is None:
        return ""
    units = result.setup.unit_words
    return (
        f" The rule reads each value divided by the mean of the control's {units} in the same "
        f"repeat, so image the control first: a {result.setup.unit_word} with no such value has "
        "no label, and the rule then gives its well no answer."
    )


def live_labels_code(result: Any, name: str, terms: Sequence[Sequence[Any]]) -> str:
    """The commented code that labels one field's cells on the acquisition computer."""
    if dividing_setup(result) is None:
        return f"#   field_objects[{name!r}] = {terms_code(terms, 'field_objects')}\n"
    features = _features(terms)
    return (
        "#   # control_objects: the cells of its control in the same repeat, imaged first\n"
        f"#   values = field_objects[{features!r}] / control_objects[{features!r}].mean()\n"
        '#   # no such value (no control yet): unknown, never "not in the group"\n'
        f"#   labels = {terms_code(terms, 'values')}\n"
        f"#   field_objects[{name!r}] = labels.where(values.notna().all(axis=1))\n"
    )
