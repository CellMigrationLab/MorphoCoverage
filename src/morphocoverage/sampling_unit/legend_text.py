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

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._control import comparison_pairs
from .._figure_layout import SIDE_BY_SIDE
from .._gels import APART_COLUMN, APART_MARK
from .._palette import MARKERS
from .._style import condition_name
from .._unequal_words import sparse
from .._unpaired_declared import SPLIT_FOLDERS_SHORT, declared_unpaired
from .._wording import (
    FOLDER_WORDS,
    SPLIT_FOLDERS_KEY,
    change,
    count,
    listing,
    p_value,
    unpaired_code,
    well_words,
)
from ..data_check import validate_input_tables
from ..metadata import sorted_labels
from ..schema import observation_words
from ..statistics import ALPHA
from ._null_counts import UNRESOLVED
from ._text_bank import section
from .contrast_repeats import FEW_REPEATS, MIN_REPEATS, untested_reason
from .repeats_verdict import GELS_APART

TEXT = section("feature_legend")
REPEAT = "biological repeat"
NAMED = 6  # conditions named one by one


class Drawn(NamedTuple):
    """What a feature's figure draws: the feature's declared ``scale``; ``by_field``: one point
    per field, the field's share of its observations; ``values``: a key of ``TEXT.drawn``;
    whether Cohen's d is on values ``divided`` by the control, with the ``same`` number of
    observations from each repeat (``same_number``); ``first``: the condition drawn first. From
    the figure itself (``of_figures``): the letter of each of its ``panels`` (``None``: not known),
    the ``pairs`` they show, the ``repeats`` it draws or pools and the most ``wells`` of one."""

    scale: str | None = None
    by_field: bool = False
    values: str = "raw"
    divided: bool = False
    same: str = ""
    first: Any = None
    panels: Mapping[str, str] | None = None
    pairs: pd.DataFrame | None = None
    repeats: int | None = None
    wells: int = 0

    def of_figures(self, parts: Sequence[Any]) -> Drawn:
        """With what the figures of the feature hold, in one or several ``parts``."""
        held = [p.pairwise for p in parts if len(getattr(p, "pairwise", ()))]
        letters = [getattr(p, "panels", {}) for p in parts]
        return self._replace(
            panels=max(letters, key=len),
            pairs=pd.concat(held, ignore_index=True) if held else None,
            repeats=max(p.repeats for p in parts),
            wells=max(p.wells for p in parts),
        )


RAW = Drawn()


def same_number(balanced: pd.Series) -> str:
    """The key of ``TEXT.same`` for the comparisons ``balanced`` or not; empty when none is."""
    return "every" if balanced.all() else "some" if balanced.any() else ""


def same_text(same: str, many: str) -> str:
    """That each repeat gives as many observations (``same``: ``same_number``)."""
    return TEXT.same[same].format(many=many) if same else ""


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
    if wells == FOLDER_WORDS[1] and not contrast.settings.get(SPLIT_FOLDERS_KEY):
        wells = f"{REPEAT}s"
    return f"{spread} {wells} per condition in each repeat"


def _sides(
    counts: pd.DataFrame, pairs: list[tuple[Any, Any]], first: Any
) -> dict[Any, tuple[dict, int, bool]]:
    """Per condition, in the order of the figure (``first``, then the others): its observations in
    each repeat that holds both it and a condition it is compared with (its own control, or a
    condition compared with it), its observations shown in repeats without one, and whether
    such a repeat holds another condition."""
    grouped = counts.groupby("condition", sort=False, dropna=False)
    by = {c: dict(zip(b["repeat"], b["n"], strict=True)) for c, b in grouped}
    partners: dict[Any, set] = {}
    for condition, reference in pairs:
        partners.setdefault(condition, set()).add(reference)
        partners.setdefault(reference, set()).add(condition)
    sides: dict[Any, tuple[dict, int, bool]] = {}
    for condition in sorted_labels(by, first):
        sizes = by[condition]
        others = [by.get(o, {}) for o in partners.get(condition, ())]
        paired = {r: n for r, n in sizes.items() if n > 0 and any(o.get(r, 0) > 0 for o in others)}
        left = {r: n for r, n in sizes.items() if n > 0 and r not in paired}
        met = any(b.get(r, 0) > 0 for r in left for c, b in by.items() if c != condition)
        sides[condition] = (paired, int(sum(left.values())), met)
    return sides


def n_sentence(
    counts: pd.DataFrame,
    control: Any,
    units: str,
    wells: str = "",
    pairs: list | None = None,
    divided: bool = False,
    first: Any = None,
) -> tuple[str, bool]:
    """The legend's n (owner, 2026-10-02: "N is always the number of data points of what is
    shown"; the repeats are what is tested): ``n = 3 biological repeats (174 cells in total, at
    least 11 per condition and repeat)``; per condition when the conditions are not all compared
    in the same repeats (the range of n for many conditions). Repeats count only where they hold
    both the condition and the control, or with ``pairs`` (several controls, owner 2026-10-05) a
    condition and its own reference. With values ``divided`` by the control, a condition is not
    drawn in the repeats without its own. ``first``: the condition named first, the control when
    not given. Also says whether it is given per condition."""
    several = pairs is not None
    if pairs is None:
        pairs = [(c, control) for c in dict.fromkeys(counts["condition"]) if c != control]
    sides = _sides(counts, pairs, control if first is None else first)
    absent = set(sides) - {reference for _, reference in pairs} if divided else set()
    drawn = int(counts["n"].sum()) - sum(sides[c][1] for c in absent)
    shown = f"{drawn:,} {units} in total"
    paired = [frozenset(held) for held, *_ in sides.values()]
    wells = f"; {wells}" if wells else ""
    if paired and len(set(paired)) == 1 and paired[0] and not any(u for _, u, _ in sides.values()):
        least = min(n for held, *_ in sides.values() for n in held.values())
        each = "per condition and repeat" if len(paired[0]) > 1 else "per condition"
        repeats = count(len(paired[0]), REPEAT)
        return f"n = {repeats} ({shown}, at least {least:,} {each}{wells})", False
    if len(sides) > NAMED:
        held = [len(repeats) for repeats in paired]
        span = f"{min(held)} to " if min(held) < max(held) else ""
        return f"n = {span}{count(max(held), REPEAT)} per condition ({shown}{wells})", True
    entries = _per_condition(sides, units, None if several else control, absent)
    return f"{shown}{wells}. Biological repeats: {entries}", True


def _per_condition(
    sides: dict[Any, tuple[dict, int, bool]], units: str, control: Any, absent: set[Any]
) -> str:
    """The n of each condition (``_sides``), with what is not compared, or for the conditions
    ``absent`` not drawn; ``control``: the one control, ``None`` with several."""
    entries = []
    for condition, (held, unpaired, met) in sides.items():
        without = "another condition" if condition == control else "the control"
        if control is None:
            without = "a condition it is compared with"
        used = "elsewhere" if met else "compared"
        left = TEXT.left_out["shown" if condition in absent else used]
        entry = left.format(n=f"{unpaired:,}", many=units, without=without)
        if held:
            more = f", at least {min(held.values()):,} per repeat" if len(held) > 1 else ""
            entry = f"; {entry}" if unpaired else ""
            entry = f"n = {len(held)} ({sum(held.values()):,} {units}{more}{entry})"
        entries.append(f"{condition}, {entry}")
    return "; ".join(entries)


def _values(rows: pd.DataFrame, scale: str | None = None) -> str:
    """What the paired test compared: the log ratios, the differences (and why: the ``scale``
    declared for the feature, else a value that is not positive, #558), or each where it
    applies."""
    kinds = set(rows["values"])
    if kinds == {"raw"}:
        return TEXT.values["declared" if scale == "difference" else "raw"]
    return TEXT.values["normalised" if kinds == {"normalised"} else "mixed"]


def _condition(row: Any) -> str:
    """``siCCT8#5, 0.77-fold (d = -0.57, p = 0.26)``, as the table has them."""
    tests = [f"d = {row.d:+z.2f}".replace("-", "−")] if pd.notna(row.d) else []
    if pd.notna(row.p):
        p = p_value(row.p)
        tests.append(f"p {p}" if p.startswith("≤") else f"p = {p}")
    tests += [GELS_APART] if getattr(row, "verdict", "") == GELS_APART else []
    said = f" ({', '.join(tests)})" if tests else ""
    if pd.isna(row.change):
        return f"{row.condition}{said}"
    return f"{row.condition}, {fold(change(row.change, row.values))}{said}"


def fold(said: str) -> str:
    """A change (``_wording.change``) as a paper writes it: ``1.25-fold``; a difference as it is."""
    return f"{said[1:]}-fold" if said.startswith("×") else said.replace("-", "−")


def plain_legend(
    feature: str,
    counts: pd.DataFrame,
    unit_words: str,
    drawn: Drawn = RAW,
) -> str:
    """The paragraph of a figure without a control: what it draws, the n (``counts``, as
    ``figure_legend``) and its panels (``plots_pairwise``)."""
    counts = counts[counts["n"] > 0]
    repeats, units = counts["repeat"].nunique(), _counted(drawn, unit_words)
    n = f"{int(counts['n'].sum()):,} {units} in total"
    if repeats:
        n = f"n = {count(repeats, REPEAT)} ({n}, at least {int(counts['n'].min()):,} per "
        n += "condition and repeat)" if repeats > 1 else "condition)"
    said = [
        TEXT.title.format(feature=feature, conditions=_named(counts, drawn.first)),
        TEXT.plot.format(
            panel="(A) " if drawn.panels else "",
            n=n,
            **_points(counts, unit_words, drawn, TEXT.where["repeat"]),
        ),
        *(_pair_panels(drawn, unit_words) if drawn.pairs is not None else []),
    ]
    return " ".join(said)


def _pair_panels(drawn: Drawn, many: str) -> list[str]:
    """The panels of a figure without a control, from its table of pairs."""
    said, pairs, letters = [], drawn.pairs, drawn.panels or {}
    if "size" in letters:
        column = TEXT.divided["column"].format(where=TEXT.where["repeat"])
        divided = column if pairs["normalised"].all() else ""
        same = same_text(same_number(pairs["balanced"].astype(bool)), many)
        said.append(TEXT.size.format(many=many, divided=divided, same=same))
    if "paired" in letters:
        said.append(_paired_panel(drawn, letters["paired"]))
    else:
        said.append(TEXT.absent["untested"].format(why=TEXT.absent["few repeats"]))
    return [*said, *_marks(drawn), *([TEXT.corrected] if letters else [])]


def _paired_panel(drawn: Drawn, letter: str) -> str:
    """What the panel of the paired test compares, from the pairs it shows."""
    held = drawn.pairs[drawn.pairs["shared_repeats"] >= MIN_REPEATS]
    kinds = held["paired_values"].map({"log ratios": "normalised"}).fillna("raw")
    values = _values(pd.DataFrame({"values": kinds}), drawn.scale)
    return TEXT.test.format(panel=letter, values=values)


def _marks(drawn: Drawn) -> list[str]:
    """What the marks of the panels mean, of those that the figure draws."""
    if drawn.pairs is None or not drawn.panels:
        return []
    pairs, held = drawn.pairs, set()
    panels = {"cells": "p", "paired": "p_paired"}
    green = any(pairs[p].le(ALPHA).any() for key, p in panels.items() if key in drawn.panels)
    if "size" in drawn.panels:
        unresolved = pairs["status"].eq(UNRESOLVED)
        held |= {"†"} if (pairs["shared_repeats"].eq(0) & pairs["d"].notna()).any() else set()
        held |= {"?"} if unresolved.any() else set()
        held |= {"–"} if (pairs["d"].isna() | pairs["p"].isna() & ~unresolved).any() else set()
    if "paired" in drawn.panels:
        few, none = pairs["shared_repeats"] < MIN_REPEATS, pairs["p_paired"].isna()
        held |= {"–"} if few.any() else set()
        held |= {"="} if (none & ~few).any() else set()
        held |= {APART_MARK} if APART_COLUMN in pairs and pairs[APART_COLUMN].any() else set()
    found = [text for mark, text in TEXT.marks.items() if mark in held]
    return [TEXT.green, *found] if green else found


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
    if drawn.panels is None:  # not drawn yet: those of the design
        letters = {"size": "B", "cells": "C", "paired": "D"} if sized else {"paired": "B"}
        apart = declared_unpaired(unpaired_code(contrast.settings))  # without other panels
        drawn = drawn._replace(panels={} if apart else letters)
    said = [
        _title(rows, counts, drawn.first if drawn.first is not None else _control(contrast)),
        _plot(contrast, counts, unit_words, drawn),
    ]
    if sized or "size" in drawn.panels:
        said.append(_size_panels(contrast, counts, unit_words, drawn))
    if few := sparse(rows["few_repeats"]):
        said.append(TEXT.few.format(many=unit_words, named=listing(few, 4)))
    said += _across(contrast.settings, rows, drawn)
    said += _marks(drawn)
    said += [TEXT.own] if "size" in drawn.panels and _own_controls(contrast, drawn) else []
    said += _read_changes(contrast, rows, unit_words)
    return " ".join(said)


def _size_panels(contrast: Any, counts: pd.DataFrame, many: str, drawn: Drawn) -> str:
    """Cohen's d and its p (d alone where the figure has no panels): what the values were
    divided by, the control or, between more than two conditions, the one in the column."""
    apart = "size" not in (drawn.panels or {})
    by = "control" if apart or counts["condition"].nunique() < 3 else "column"
    divided = TEXT.divided[by].format(where=where(contrast.settings)) if drawn.divided else ""
    text = TEXT.alone if apart else TEXT.size
    return text.format(many=many, divided=divided, same=same_text(drawn.same, many))


def _own_controls(contrast: Any, drawn: Drawn) -> bool:
    """Whether the plot divides each condition by its own control, and the panels do not."""
    several = bool(contrast.settings.get("comparisons"))
    return several and drawn.divided and drawn.values == "normalised"


def _read_changes(contrast: Any, rows: pd.DataFrame, many: str) -> list[str]:
    """The change, d and p of each condition; of many, the panels hold the numbers."""
    known = rows[rows["change"].notna() | rows["p"].notna()]
    if not 0 < len(known) <= NAMED:
        return []
    control = _control(contrast)
    several = contrast.settings.get("comparisons") or control is None
    readings = [_condition(row) for row in known.itertuples()]
    folds = sum("-fold" in reading for reading in readings)
    kind = "against" if folds == len(readings) else "both" if folds else "difference"
    which = "several, " if several else "many, " if len(readings) > 1 else ""
    text = TEXT.changes[f"{which}{kind}"]
    # Over the whole table: the mean of the observations, not of the repeats' means.
    of = (
        TEXT.changes["all"].format(many=many) if contrast.settings.get("repeat_col") is None else ""
    )
    return [text.format(control=control, of=of, readings="; ".join(readings))]


def where(settings: Any) -> str:
    """Where the control's mean is taken: in each repeat, or over a table without repeats."""
    return TEXT.where["whole" if settings.get("repeat_col") is None else "repeat"]


def _named(counts: pd.DataFrame, control: Any = None) -> str:
    """The conditions of the title in the order of the figure, the ``control`` first, or how
    many there are."""
    conditions = [condition_name(c) for c in sorted_labels(counts["condition"], control)]
    if len(conditions) > NAMED:
        return TEXT.many_conditions.format(n=len(conditions))
    return listing(conditions, NAMED)


def _title(rows: pd.DataFrame, counts: pd.DataFrame, control: Any) -> str:
    return TEXT.title.format(feature=rows["feature"].iloc[0], conditions=_named(counts, control))


def _counted(drawn: Drawn, unit_words: str) -> str:
    """What the points are counted in: a share is drawn for each field, an image for itself."""
    return "fields" if drawn.by_field and unit_words != "images" else unit_words


def _points(counts: pd.DataFrame, unit_words: str, drawn: Drawn, place: str) -> dict[str, str]:
    """What the plot draws: its points, their values and the lines."""
    share = "share, images" if unit_words in ("images", "fields") else "share"
    repeats = drawn.repeats or counts["repeat"].nunique()
    shapes = "shapes" if drawn.wells <= len(MARKERS) else "many shapes"
    return {
        "points": TEXT.points[share if drawn.by_field else "many"].format(many=unit_words),
        "values": TEXT.drawn[drawn.values].format(where=place),
        "apart": "" if repeats < 2 else TEXT.apart if repeats <= SIDE_BY_SIDE else TEXT.pooled,
        # No line is drawn with one value for each repeat (a blot).
        "lines": TEXT.lines if counts["n"].max() > 1 else "",
        "shapes": getattr(TEXT, shapes).format(n=len(MARKERS)) if drawn.wells > 1 else "",
    }


def _plot(contrast: Any, counts: pd.DataFrame, unit_words: str, drawn: Drawn) -> str:
    """The plot, lettered when the figure has panels: its points, values and lines, and the n."""
    # Each condition with its own reference (owner, 2026-10-05), not one control.
    pairs = compared_pairs(contrast, []) if contrast.settings.get("comparisons") else None
    units = _counted(drawn, unit_words)
    divided = drawn.values == "normalised"
    n, by_condition = n_sentence(
        counts, _control(contrast), units, _wells(contrast), pairs, divided, drawn.first
    )
    if counts["n"].eq(1).all() and not by_condition:  # one value for each repeat
        one = observation_words(contrast.settings)[0]
        repeats = counts["repeat"].nunique()
        text = TEXT.one_each if repeats > 1 else TEXT.one
        n = text.format(one=one, repeats=count(repeats, REPEAT))
    if contrast.settings.get("repeat_col") is None:
        # Compared over the whole table: no repeat is counted, and none is paired.
        n = n.replace(f"n = {count(1, REPEAT)} (", "").removesuffix(")")
    if counts["repeat"].nunique() < 2:
        n = n.replace(" per condition in each repeat", " per condition")
    panel = "(A) " if drawn.panels else ""
    drawn_here = _points(counts, unit_words, drawn, where(contrast.settings))
    return TEXT.plot.format(panel=panel, n=n, **drawn_here)


def without_repeats(settings: Any) -> str:
    """Why nothing is tested across repeats when no repeat is read (no ``repeat_col``)."""
    code = unpaired_code(settings)
    kind = "not paired" if code else "no repeats"
    kind = "unpaired" if declared_unpaired(code) else kind
    return TEXT.absent[kind].format(code=code)


def _across(settings: Any, rows: pd.DataFrame, drawn: Drawn) -> list[str]:
    """The test across the repeats, or why there is none."""
    if settings.get("repeat_col") is None:
        # Folders that are counted, but are no repeats (#737).
        split = [SPLIT_FOLDERS_SHORT] if settings.get(SPLIT_FOLDERS_KEY) else []
        return [without_repeats(settings), *split]
    letter = (drawn.panels or {}).get("paired", "")
    if rows["p"].notna().any():
        return [TEXT.test.format(panel=letter, values=_values(rows, drawn.scale))]
    if letter and drawn.pairs is not None:  # of other pairs than those with a control
        return [_paired_panel(drawn, letter)]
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
    "fold",
    "n_sentence",
    "observation_counts",
    "plain_legend",
    "same_number",
    "same_text",
    "table_counts",
    "where",
]
