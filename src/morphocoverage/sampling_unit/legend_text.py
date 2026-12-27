"""What to write in a figure legend for a plotted feature (“Do the conditions differ?”,
``figure_legend``).

One paragraph per plotted feature, under its figure on the page (owner, 2026-10-02), from
the numbers the report already holds (no new test), each one the page's table across
repeats gives for that feature and condition. First n, the number of data points shown
(owner, 2026-10-02: "N is always the number of data points of what is shown"): ``n = 174
cells shown, from 3 biological repeats, at least 11 per condition and repeat``, given per
condition when the conditions are not all compared in the same repeats, repeats counted
only where they hold both the condition and the control; wells only when there is more
than one per condition and repeat. Then the test behind "reproducible across repeats" with
its correction family counted, what the figure draws, and per condition the change (the
fold change the test compares, or the difference of the means), the mean per-repeat
Cohen's d, the adjusted p and p. With fewer than 3 biological repeats it says that there
is no test across repeats and describes the result as one experiment (owner, 2026-10-01)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._control import comparison_pairs
from .._too_few import not_run
from .._unpaired_declared import SPLIT_FOLDERS_SHORT, declared_unpaired
from .._wording import (
    SPLIT_FOLDERS_KEY,
    change,
    count,
    features_counted,
    listing,
    p_value,
    unpaired_code,
    well_words,
)
from ..data_check import validate_input_tables
from ..schema import observation_words
from ..statistics import repeat_values
from ._experiments import family_noun
from .contrast_cells import ALPHA
from .contrast_repeats import FEW_REPEATS, MIN_REPEATS, untested_reason

_NO_VARIATION = "the repeat effects do not vary or a value is missing"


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
    shown"): ``n = 174 cells shown, from 3 biological repeats, at least 11 per condition and
    repeat``; per condition when the conditions are not all compared in the same repeats
    (``siCCT8#5: n = 63 cells from 3 repeats, at least 17 per repeat``). Repeats count only
    where they hold both the condition and the control, or with ``pairs`` (several controls,
    owner 2026-10-05) a condition and its own reference. Also says whether it is given per
    condition (then a sentence of its own)."""
    shown = int(counts["n"].sum())
    several = pairs is not None
    if pairs is None:
        pairs = [(c, control) for c in dict.fromkeys(counts["condition"]) if c != control]
    sides = _sides(counts, pairs)
    pairs = [frozenset(paired) for paired, _ in sides.values()]
    head = f"n = {shown} {units} shown"
    if pairs and len(set(pairs)) == 1 and pairs[0] and not any(u for _, u in sides.values()):
        repeats = len(pairs[0])
        least = min(n for paired, _ in sides.values() for n in paired.values())
        each = "per condition and repeat" if repeats > 1 else "per condition"
        parts = [head, f"from {count(repeats, 'biological repeat')}", wells]
        return ", ".join(p for p in parts if p) + f", at least {least} {each}", False
    entries = []
    for condition, (paired, unpaired) in sides.items():
        without = "another condition" if condition == control else "the control"
        if several:
            without = "a condition it is compared with"
        if paired:
            entry = f"{condition}: n = {sum(paired.values())} {units} from "
            entry += count(len(paired), "repeat")
            if len(paired) > 1:
                entry += f", at least {min(paired.values())} per repeat"
            if unpaired:
                entry += f", and {unpaired} in repeats without {without}, not compared"
        else:
            entry = f"{condition}: n = {unpaired} {units}, in repeats without {without}, "
            entry += "not compared"
        entries.append(entry)
    return f"{head}. " + "; ".join(entries) + (f"; {wells}" if wells else ""), True


def _families(
    across: pd.DataFrame,
    features: int | None = None,
    share: str | None = None,
    settings: Any = None,
) -> str:
    """The correction family, counted: ``over 2 tests (siCCT8#5 and siCCT8#8 against
    siCTRL)``, or the tests in each sub-experiment; a labelled state's ``share`` among the
    ``features`` counted apart."""
    if features and features > 1:
        return f"over {features_counted(int(features), share, ', ')} and their conditions"
    tested = across[across["p_paired_t_normalised"].notna() | across["p_paired_t"].notna()]
    groups = list(tested.groupby("experiment", sort=False))
    sizes = sorted({len(block) for _, block in groups})
    if len(groups) == 1:
        block = groups[0][1]
        controls = list(dict.fromkeys(block["control_condition"].astype(str)))
        labels = list(block["condition"].astype(str))
        names = listing(labels, 4)
        # A comparison's label names its reference already.
        named = all(
            label.endswith(f" vs {c}") for label, c in zip(labels, block["control_condition"])
        )
        against = f" against {controls[0]}" if len(controls) == 1 and not named else ""
        return f"over {count(len(block), 'test')} ({names}{against})"
    size = f"{sizes[0]}" if len(sizes) == 1 else f"{sizes[0]} to {sizes[-1]}"
    if family_noun(settings) == "experiment":  # declared: one may hold several controls
        return f"{size} tests in each of {len(groups)} experiments as declared"
    return f"{size} tests in each of {len(groups)} sub-experiments, each with its own control"


def _values(rows: pd.DataFrame, scale: str | None = None) -> str:
    """What the paired test compared: the log ratios, the differences (and why: the ``scale``
    declared for the feature, else a value that is not positive, #558), or each where it
    applies."""
    kinds = set(rows["values"])
    if kinds == {"normalised"}:
        return "normalised to each repeat's control, as log ratios"
    if kinds == {"raw"}:
        declared = scale == "difference"
        why = "the scale declared" if declared else "a value not being positive"
        return f"the differences of the repeat means, {why}"
    return (
        "normalised to each repeat's control as log ratios, the differences of the means "
        "where a mean is not positive"
    )


def _condition(row: Any) -> str:
    """``siCCT8#5: change ×0.77, d -0.57, adjusted p 0.26 (p 0.21)``, as the table has them."""
    parts = [f"change {change(row.change, row.values)}"] if pd.notna(row.change) else []
    if pd.notna(row.d_per_repeat_mean):
        parts.append(f"d {row.d_per_repeat_mean:+.2f}")
    if pd.notna(row.adjusted_p):
        parts.append(f"adjusted p {p_value(row.adjusted_p)} (p {p_value(row.p)})")
    return f"{row.condition}: " + ", ".join(parts)


def described_rows(contrast: Any) -> pd.DataFrame:
    """Without a table across repeats (one repeat, one feature): the readout's rows for its
    legend from the per-repeat table, the change and the mean d as the paired test would
    read them, no p."""
    table = getattr(contrast, "table", pd.DataFrame())
    if not len(table) or "mean" not in table:
        return pd.DataFrame()
    repeat_col = contrast.settings.get("repeat_col")
    rows, few = [], not_run(getattr(contrast, "cells", None))
    for condition, block in table.groupby("condition", sort=False):
        block = block[block["mean"].notna() & block["control_mean"].notna()]
        if not len(block):
            continue
        log = contrast.settings.get("log_scale")
        values, _, fold = repeat_values(block["mean"], block["control_mean"], log)
        d = block["d_objects"].to_numpy(float)
        d = d[np.isfinite(d)] if condition not in few else d[:0]
        rows.append(
            {
                "condition": condition,
                "repeats": int(block[repeat_col].nunique()) if repeat_col in block else 1,
                "values": values,
                "change": fold,
                "d_per_repeat_mean": float(d.mean()) if len(d) else np.nan,
                "p": np.nan,
                "adjusted_p": np.nan,
            }
        )
    return pd.DataFrame(rows)


def figure_legend(
    contrast: Any,
    rows: pd.DataFrame,
    unit_words: str,
    counts: pd.DataFrame | None = None,
    *,
    scale: str | None = None,
    by_field: bool = False,
) -> str | None:
    """The figure-legend paragraph for one feature (see the module), or ``None`` without a
    contrast or rows. ``rows`` are the feature's rows of the page's table across repeats
    (``condition``, ``repeats``, ``values``, ``change``, ``d_per_repeat_mean``, ``p``,
    ``adjusted_p``), so every number is the table's; ``unit_words`` names the observations;
    ``counts`` are the feature's observations shown per condition and repeat
    (``observation_counts``; the readout's ``table_counts`` when not given); ``scale``: the
    feature's declared scale; ``by_field``: the figure draws one point per field, the field's
    share of its observations, and ``counts`` are fields."""
    if contrast is None or not len(getattr(contrast, "table", ())) or not len(rows):
        return None
    one = observation_words(getattr(contrast, "settings", {}) or {})[0]
    points, read = unit_words, "means"
    if by_field:
        points = f"fields, each its share of labelled {unit_words}"
        read = f"each repeat's share of all its {unit_words}"
    drawn = (
        f"Points: {points}, coloured by condition; thick line: the median; thin line: the "
        f"middle half of the {'fields' if by_field else unit_words} (quartiles); the tests use "
        f"{read}."
    )
    unit_words = "fields" if by_field else unit_words
    counts = table_counts(contrast) if counts is None else counts
    # Each condition with its own reference (owner, 2026-10-05), not one control.
    several = contrast.settings.get("comparisons") or None
    pairs = compared_pairs(contrast, []) if several else None
    n, by_condition = n_sentence(counts, _control(contrast), unit_words, _wells(contrast), pairs)
    # The n of every condition at once ends in a clause the test follows; n by condition is
    # its own sentence.
    join = ". " if by_condition else "; "
    if contrast.settings.get("repeat_col") is None:
        # Compared over the whole table: no repeat is counted, and none is paired.
        n = n.replace(f"from {count(1, 'biological repeat')}", "compared over the whole table")
        n = n.replace(" per condition in each repeat", " per condition")
        return _whole_legend(rows, f"{n}{join}", (by_condition, drawn, one), contrast.settings)
    if rows["p"].isna().all():
        return _untested_legend(rows, f"{n}{join}", by_condition, drawn, one)
    within, family = _family_words(contrast)
    conditions = "; ".join(_condition(r) for r in rows.itertuples())
    test = (
        f"paired t-test on the repeat means ({_values(rows, scale)}), Benjamini-Hochberg{within}"
        f"{family}; significant at adjusted p ≤ {ALPHA:g}"
    )
    defined = rows["d_per_repeat_mean"].notna().any()  # none with too few values (#788)
    size = " d: Cohen's d, the mean of the per-repeat values." if defined else ""
    return (
        f"{n}{join}{_lead(test, by_condition)}. {drawn}{size} {conditions}. Report the "
        f"change and the adjusted p; the {one}-level screen is exploratory."
    )


def _lead(text: str, by_condition: bool) -> str:
    """``text`` opening its own sentence when the n is given by condition, else as it is."""
    return text[0].upper() + text[1:] if by_condition else text


def _whole_legend(
    rows: pd.DataFrame, opening: str, said: tuple[bool, str, str], settings: Any
) -> str:
    """The legend of a comparison over the whole table (``repeat_col=None``): the n, why no
    test across repeats (no repeat to pair, or repeats that could not be paired: the
    exploratory screen of owner decision 68), the figure and the conditions described."""
    by_condition, drawn, one = said
    readings = [_condition(r) for r in rows.itertuples() if pd.notna(r.change)]
    described = f" Described over the whole table: {'; '.join(readings)}." if readings else ""
    code = unpaired_code(settings)
    absent, then = (
        "no test across repeats (the table holds no biological repeats to pair)",
        "Repeat",
    )
    if code is not None:
        absent = (
            "no test across repeats (the biological repeats could not be paired with the "
            f"control, {code}: the paired test was skipped)"
            if not declared_unpaired(code)
            else "no paired test (the design is declared unpaired)"
        )
        then = "Give the repeat groups, or repeat"
    if settings.get(SPLIT_FOLDERS_KEY):  # its folders are counted, but are no repeats (#737)
        described += f" {SPLIT_FOLDERS_SHORT}"
    if declared_unpaired(code):  # the unpaired test follows (``unpaired_text.unpaired_legend``)
        return f"{opening}{_lead(absent, by_condition)}. {drawn}{described}"
    return (
        f"{opening}{_lead(absent, by_condition)}. {drawn}{described} {then} the experiment "
        f"before testing; the {one}-level screen is exploratory."
    )


def _untested_legend(
    rows: pd.DataFrame, opening: str, by_condition: bool, drawn: str, one: str
) -> str:
    """The legend without a test across repeats: the n (``opening``), why there is no test,
    the figure and the conditions described as one experiment."""
    readings = [_condition(r) for r in rows.itertuples() if pd.notna(r.change)]
    described = f" Described as one experiment: {'; '.join(readings)}." if readings else ""
    # Why there is no p comes from the repeats held, not from the p being missing (issue 90).
    # Each condition's own: one of 6 repeats does not lack repeats because another holds 2.
    reasons: dict[str, list[str]] = {}
    for row in rows.itertuples():
        few = untested_reason(int(row.repeats), np.nan) == FEW_REPEATS
        reason = f"it needs {MIN_REPEATS}" if few else _NO_VARIATION
        reasons.setdefault(reason, []).append(str(row.condition))
    if len(reasons) == 1:
        why = next(iter(reasons))
    else:
        why = "; ".join(f"{listing(names, 4)}: {reason}" for reason, names in reasons.items())
    absent = f"no test across repeats ({why})"
    return (
        f"{opening}{_lead(absent, by_condition)}. {drawn}"
        f"{described} Repeat the experiment before testing; the {one}-level screen is "
        "exploratory."
    )


def _family_words(contrast: Any) -> tuple[str, str]:
    """``(within, family)``: ``within each sub-experiment`` when there are several, and the
    correction family counted, as the test's clause reads them."""
    across = getattr(contrast, "repeats", None)
    features = contrast.settings.get("family_features")
    share = contrast.settings.get("family_share")
    settings = contrast.settings
    families = (
        _families(across, features, share, settings) if across is not None and len(across) else ""
    )
    many = across is not None and "experiment" in across and across["experiment"].nunique() > 1
    within = f" within each {family_noun(settings)}" if many else ""
    if families.startswith("over "):
        family = f"{',' if within else ''} {families}"
    else:
        family = f" ({families})" if families else ""
    return within, family


__all__ = [
    "compared_pairs",
    "described_rows",
    "feature_counts",
    "figure_legend",
    "n_sentence",
    "observation_counts",
    "table_counts",
]
