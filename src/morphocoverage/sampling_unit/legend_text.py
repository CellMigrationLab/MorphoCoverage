"""What to write in a figure legend for a plotted feature (“Do the features differ between
conditions?”, ``figure_legend``), as a paper gives it (owner, 29 December 2026).

One paragraph per plotted feature, under its figure on the page, from the numbers the report
already holds (no new test), each one the page's table across repeats gives for that feature and
condition. A title; what the plot draws; the observations shown and, apart from them, n, the
biological repeats (counted only where they hold both the condition and the control; per
condition when the conditions are not all compared in the same repeats; wells only when there is
more than one per condition and repeat); the tests of the other panels; then for each condition
the change (the fold change the test compares, or the difference of the means), Cohen's d as the
figure and the heatmap show it, and p. With fewer than 3 biological repeats it says that there is
no test across repeats."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._control import comparison_pairs
from .._unequal_words import sparse
from .._unpaired_declared import SPLIT_FOLDERS_SHORT, declared_unpaired
from .._wording import (
    SPLIT_FOLDERS_KEY,
    change,
    count,
    listing,
    p_value,
    unpaired_code,
    well_words,
)
from ..data_check import validate_input_tables
from ..schema import observation_words
from ._text_bank import section
from .contrast_repeats import FEW_REPEATS, untested_reason
from .repeats_verdict import GELS_APART

TEXT = section("feature_legend")
REPEAT = "biological repeat"
NAMED = 6  # conditions in the title


class Drawn(NamedTuple):
    """What a feature's figure draws: the feature's declared ``scale``; ``by_field``: one point
    per field, the field's share of its observations; ``values``: a key of ``TEXT.drawn``;
    whether Cohen's d is on values ``divided`` by the control, with the ``same`` number of
    observations from each repeat."""

    scale: str | None = None
    by_field: bool = False
    values: str = "raw"
    divided: bool = False
    same: bool = False


RAW = Drawn()


def table_counts(contrast: Any) -> pd.DataFrame:
    """Per condition and repeat, the readout's observations as the readout's ``contrast``
    counted them (``condition``, ``repeat``, ``n``; each control once per repeat): the counts
    a legend uses when it is not given the feature's own (``observation_counts``)."""
    table = contrast.table
    repeat_col = contrast.settings.get("repeat_col")
    repeats = table[repeat_col] if repeat_col in table else pd.Series(None, index=table.index)
    named = comparison_pairs(contrast.settings.get("comparisons") or [])
    conditions = table["condition"].map(lambda c: named[c][0] if c in named else c)
    references = table["condition"].map(lambda c: named[c][1] if c in named else None)
    references = references.where(references.notna(), _control(contrast))
    treated = pd.DataFrame({"condition": conditions, "repeat": repeats, "n": table["observations"]})
    paired = table["control_observations"] > 0
    controls = pd.DataFrame(
        {"condition": references, "repeat": repeats, "n": table["control_observations"]}
    )[paired].drop_duplicates(["condition", "repeat"])
    counts = pd.concat([treated, controls], ignore_index=True)
    return counts.drop_duplicates(["condition", "repeat"]).astype({"n": int})


def compared_pairs(contrast: Any, conditions: list[Any]) -> list[tuple[Any, Any]]:
    """Each ``(condition, reference)`` the contrast compared: its comparisons, or every
    other condition of ``conditions`` with the control."""
    pairs = contrast.settings.get("comparisons") or []
    if pairs:
        return [tuple(pair) for pair in pairs]
    control = _control(contrast)
    return [(c, control) for c in conditions if c != control]


def observation_counts(
    observations: pd.DataFrame, values: pd.Series, condition_col: str, repeat_col: str | None
) -> pd.DataFrame:
    """Per condition and repeat, the observations of one feature that have a value, the
    points its figure draws (``condition``, ``repeat``, ``n``)."""
    shown = observations[np.asarray(pd.notna(values))]
    held = repeat_col is not None and repeat_col in shown
    keys = [condition_col] + ([repeat_col] if held else [])
    sizes = shown.groupby(keys, sort=False, dropna=False).size().reset_index(name="n")
    sizes = sizes.rename(columns={condition_col: "condition"})
    # Compared over the whole table (no repeat column, or repeats not paired): no repeat.
    sizes = sizes.rename(columns={repeat_col: "repeat"}) if held else sizes.assign(repeat=None)
    return sizes[["condition", "repeat", "n"]]


def feature_counts(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    features: list[str],
    contrast: Any,
    common: dict[str, Any],
    by_field: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Each feature's ``observation_counts`` from the report's tables (``common``: the
    validation arguments of its setup); of the feature ``by_field``, whose figure draws one
    point per field (a labelled state's share), the fields holding a value (#556)."""
    data = validate_input_tables(objects, fovs=fovs, feature_cols=features, **common)
    condition_col = contrast.settings.get("condition_col", "condition")
    repeat_col = contrast.settings.get("repeat_col")
    counts = {}
    for feature in features:
        values = pd.Series(data.feature_values(feature), index=data.observations.index)
        if feature == by_field:
            known = data.observations.loc[values.notna(), list(data.fov_key)]
            values = values.loc[known.index[~known.duplicated()]].reindex(values.index)
        counts[feature] = observation_counts(data.observations, values, condition_col, repeat_col)
    return counts


def _control(contrast: Any) -> Any:
    """The control condition's label."""
    control = contrast.settings.get("control") or {}
    return control.get(contrast.settings.get("condition_col", "condition"))


def _wells(contrast: Any) -> str:
    """``3 wells per condition in each repeat``, counted where the control is present; empty
    with one well per condition and repeat, the usual design, and when no well is counted (no
    technical-repeat column: the count is 0, never said as "0 wells")."""
    table = contrast.table
    paired = table[table["control_observations"] > 0]
    wells = pd.concat([paired["technical"], paired["control_technical"]]).astype(int)
    wells = wells[wells > 0]
    if not len(wells) or (wells == 1).all():
        return ""
    low, high = int(wells.min()), int(wells.max())
    spread = f"{low}" if low == high else f"{low} to {high}"
    wells = well_words(contrast.settings.get("unit"))[1]
    return f"{spread} {wells} per condition in each repeat"


def _sides(counts: pd.DataFrame, pairs: list[tuple[Any, Any]]) -> dict[Any, tuple[dict, int]]:
    """Per condition, the references last: its observations in each repeat that holds both
    it and a condition it is compared with (its own control, or a condition compared with
    it), and its observations shown in repeats without one."""
    grouped = counts.groupby("condition", sort=False, dropna=False)
    by = {c: dict(zip(b["repeat"], b["n"], strict=True)) for c, b in grouped}
    partners: dict[Any, set] = {}
    for condition, reference in pairs:
        partners.setdefault(condition, set()).add(reference)
        partners.setdefault(reference, set()).add(condition)
    references = {r for _, r in pairs}
    order = [c for c in by if c not in references] + [c for c in by if c in references]
    sides: dict[Any, tuple[dict, int]] = {}
    for condition in order:
        sizes = by[condition]
        others = [by.get(o, {}) for o in partners.get(condition, ())]
        paired = {r: n for r, n in sizes.items() if n > 0 and any(o.get(r, 0) > 0 for o in others)}
        sides[condition] = (paired, int(sum(sizes.values()) - sum(paired.values())))
    return sides


def n_sentence(
    counts: pd.DataFrame, control: Any, units: str, wells: str = "", pairs: list | None = None
) -> tuple[str, bool]:
    """The legend's n (owner, 2026-10-02: "N is always the number of data points of what is
    shown"; the repeats are what is tested): ``174 cells from n = 3 biological repeats, at least 11
    per condition and repeat``; per condition when the conditions are not all compared in the same
    repeats (``siCCT8#5: 63 cells from n = 3 repeats, at least 17 per repeat``). Repeats count only
    where they hold both the condition and the control, or with ``pairs`` (several controls,
    owner 2026-10-05) a condition and its own reference. Also says whether it is given per
    condition (then a sentence of its own)."""
    shown = int(counts["n"].sum())
    several = pairs is not None
    if pairs is None:
        pairs = [(c, control) for c in dict.fromkeys(counts["condition"]) if c != control]
    sides = _sides(counts, pairs)
    pairs = [frozenset(paired) for paired, _ in sides.values()]
    head = f"{shown} {units}"
    if pairs and len(set(pairs)) == 1 and pairs[0] and not any(u for _, u in sides.values()):
        repeats = len(pairs[0])
        least = min(n for paired, _ in sides.values() for n in paired.values())
        each = "per condition and repeat" if repeats > 1 else "per condition"
        parts = [f"{head} from n = {count(repeats, REPEAT)}", wells]
        return ", ".join(p for p in parts if p) + f", at least {least} {each}", False
    entries = []
    for condition, (paired, unpaired) in sides.items():
        without = "another condition" if condition == control else "the control"
        if several:
            without = "a condition it is compared with"
        if paired:
            entry = f"{condition}: {sum(paired.values())} {units} from n = "
            entry += count(len(paired), "repeat")
            if len(paired) > 1:
                entry += f", at least {min(paired.values())} per repeat"
            if unpaired:
                entry += f", and {unpaired} in repeats without {without}, not compared"
        else:
            entry = f"{condition}: {unpaired} {units}, in repeats without {without}, "
            entry += "not compared"
        entries.append(entry)
    return f"{head}. " + "; ".join(entries) + (f"; {wells}" if wells else ""), True


def _values(rows: pd.DataFrame, scale: str | None = None) -> str:
    """What the paired test compared: the log ratios, the differences (and why: the ``scale``
    declared for the feature, else a value that is not positive, #558), or each where it
    applies."""
    kinds = set(rows["values"])
    if kinds == {"raw"}:
        return TEXT.values["declared" if scale == "difference" else "raw"]
    return TEXT.values["normalised" if kinds == {"normalised"} else "mixed"]


def _condition(row: Any) -> str:
    """``siCCT8#5, ×0.77, d -0.57, p = 0.26``, as the table has them."""
    parts = [change(row.change, row.values)] if pd.notna(row.change) else []
    if pd.notna(row.d):
        parts.append(f"d {row.d:+.2f}")
    if pd.notna(row.p):
        p = p_value(row.p)
        parts.append(f"p {p}" if p.startswith("≤") else f"p = {p}")
    parts += [GELS_APART] if getattr(row, "verdict", "") == GELS_APART else []
    return ", ".join([str(row.condition), *parts])


def figure_legend(
    contrast: Any,
    rows: pd.DataFrame,
    unit_words: str,
    counts: pd.DataFrame | None = None,
    drawn: Drawn = RAW,
) -> str | None:
    """The figure-legend paragraph for one feature (see the module), or ``None`` without a
    contrast or rows. ``rows`` are the feature's rows of the page's table across repeats
    (``feature``, ``condition``, ``repeats``, ``values``, ``change``, ``d``, ``p``,
    ``few_repeats``), so every number is the table's; ``unit_words`` names the observations;
    ``counts`` are the feature's observations shown per condition and repeat
    (``observation_counts``; the readout's ``table_counts`` when not given), or its fields;
    ``drawn``: what the figure draws."""
    if contrast is None or not len(getattr(contrast, "table", ())) or not len(rows):
        return None
    counts = table_counts(contrast) if counts is None else counts
    sized = rows["d"].notna().any()
    said = [_title(rows, counts), _plot(contrast, counts, unit_words, drawn)]
    if sized:
        same = TEXT.same.format(many=unit_words) if drawn.same else ""
        divided = TEXT.divided.format(where=where(contrast.settings)) if drawn.divided else ""
        said.append(TEXT.size.format(many=unit_words, divided=divided, same=same))
    if few := sparse(rows["few_repeats"]):
        said.append(TEXT.few.format(many=unit_words, named=listing(few, 4)))
    said += _across(contrast.settings, rows, "D" if sized else "B", drawn.scale)
    known = rows[rows["change"].notna() | rows["p"].notna()]
    if len(known):
        control = _control(contrast)
        several = contrast.settings.get("comparisons") or control is None
        readings = "; ".join(_condition(row) for row in known.itertuples())
        against = "its control" if several else control
        said.append(TEXT.against.format(control=against, readings=readings))
    return " ".join(said)


def where(settings: Any) -> str:
    """Where the control's mean is taken: in each repeat, or over a table without repeats."""
    return TEXT.where["whole" if settings.get("repeat_col") is None else "repeat"]


def _title(rows: pd.DataFrame, counts: pd.DataFrame) -> str:
    conditions = [str(c) for c in dict.fromkeys(counts["condition"])]
    return TEXT.title.format(feature=rows["feature"].iloc[0], conditions=listing(conditions, NAMED))


def _plot(contrast: Any, counts: pd.DataFrame, unit_words: str, drawn: Drawn) -> str:
    """Panel A: its points, values and lines, and the n."""
    points = TEXT.points["share" if drawn.by_field else "many"].format(many=unit_words)
    several = counts["repeat"].nunique() > 1
    # No line is drawn with one value for each repeat (a blot).
    lines = TEXT.lines_repeats if several else TEXT.lines
    lines = "" if counts["n"].max() <= 1 else lines
    # Each condition with its own reference (owner, 2026-10-05), not one control.
    pairs = compared_pairs(contrast, []) if contrast.settings.get("comparisons") else None
    units = "fields" if drawn.by_field else unit_words
    n, by_condition = n_sentence(counts, _control(contrast), units, _wells(contrast), pairs)
    if counts["n"].eq(1).all() and not by_condition:  # one value for each repeat
        one = observation_words(contrast.settings)[0]
        n = TEXT.one_each.format(one=one, repeats=count(counts["repeat"].nunique(), REPEAT))
    if contrast.settings.get("repeat_col") is None:
        # Compared over the whole table: no repeat is counted, and none is paired.
        n = n.replace(f"from n = {count(1, REPEAT)}", "compared over the whole table")
        n = n.replace(" per condition in each repeat", " per condition")
    return TEXT.plot.format(
        points=points,
        values=TEXT.drawn[drawn.values].format(where=where(contrast.settings)),
        apart=TEXT.apart if several else "",
        lines=lines,
        n=n,
    )


def _across(settings: Any, rows: pd.DataFrame, panel: str, scale: str | None) -> list[str]:
    """The test across the repeats (``panel``: its letter), or why there is none."""
    if settings.get("repeat_col") is None:
        code = unpaired_code(settings)
        kind = "not paired" if code else "no repeats"
        kind = "unpaired" if declared_unpaired(code) else kind
        # Folders that are counted, but are no repeats (#737).
        split = [SPLIT_FOLDERS_SHORT] if settings.get(SPLIT_FOLDERS_KEY) else []
        return [TEXT.absent[kind].format(code=code), *split]
    if rows["p"].notna().any():
        return [TEXT.test.format(panel=panel, values=_values(rows, scale))]
    # Why there is no p comes from the repeats held, not from the p being missing (issue 90).
    # Each condition's own: one of 6 repeats does not lack repeats because another holds 2.
    reasons: dict[str, list[str]] = {}
    for row in rows.itertuples():
        few = untested_reason(int(row.repeats), np.nan) == FEW_REPEATS
        reason = TEXT.absent["few repeats" if few else "no variation"]
        reasons.setdefault(reason, []).append(str(row.condition))
    why = "; ".join(f"{listing(names, 4)}: {reason}" for reason, names in reasons.items())
    why = next(iter(reasons)) if len(reasons) == 1 else why
    return [TEXT.absent["untested"].format(why=why)]


__all__ = [
    "Drawn",
    "compared_pairs",
    "feature_counts",
    "figure_legend",
    "n_sentence",
    "observation_counts",
    "table_counts",
    "where",
]
