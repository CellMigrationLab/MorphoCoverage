"""Question 9 in a sentence per condition: what the tests add up to (``condition_readings``).

The contrast gives several answers (the direction in every repeat, the paired t-test across
repeats, the cell-level test, raw and normalised, balanced when the repeats are not, and the
agreement of independent reagents); this module reads them together, condition by condition, so the
reader does not have to. Each condition gets one verdict:

- **significant across repeats**: the paired test across repeats gives q <= 0.05
  (Benjamini-Hochberg within the condition's sub-experiment, ``_experiments``; on normalised values
  when they exist, else raw), with the condition on one side of the control in every repeat;
- **same direction, not significant**: on one side of the control in every repeat, from
  ``TREND_REPEATS`` (6) repeats, and the paired test does not reach q <= 0.05 (a consistent trend,
  not evidence of no effect); with fewer repeats every repeat goes the same way by chance too often
  (25% with 3), so the verdict is **not significant across repeats**, or **not tested across
  repeats** with 2, the directions given as for any condition (owner, 2026-10-06, audit 8);
- **no consistent direction**: lower in some repeats and higher in others;
- **one repeat**: imaged in a single repeat, so only the cell-level test speaks.

Then the evidence: the direction, the mean per-repeat Cohen's d and the change in the feature's own
terms (the geometric mean of the per-repeat ratios to the control, as the normalised paired test
reads them), the paired test's p and q, the cell-level test's p in its most trustworthy version
(balanced and normalised when the repeats are unbalanced, else normalised, else raw) with how often
it gives p <= 0.05 without an effect at the variation between repeats seen (said as such: it is not
the chance that this result is false), and, with a ``target`` column, whether the target's reagents
agree. When the raw pooled test is significant and that version is not, the sentence says what the
raw test does differently (pools the control of repeats the condition was not imaged in, lets the
repeat with most cells weigh more, or keeps a scale shared within each repeat), as a fact about the
tests, not a cause, and gives no number for it (owner, 2026-10-01: a q beside "not valid" is still
read as the result). No new test is run: every p is the contrast's (``contrast_repeats``,
``contrast_cells``, ``reagent_agreement``), and the change in the feature's own terms comes from its
per-repeat means.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._style import low_to_high, wrap
from .._wording import (
    change,
    column_word,
    contrasts_words,
    count,
    listing,
    p_value,
    percent_fine,
    unpaired_code,
)
from ..metadata import REPEAT_COLUMN
from ..schema import observation_words
from ..statistics import repeat_values
from ._experiments import bridges, family_words, left_out, not_compared
from ._reading_cells import _cell_version, _cells, _chance_sentence, chance_words
from .across_text import own_gap_lines
from .contrast_cells import ALPHA
from .contrast_repeats import MIN_REPEATS, TREND_REPEATS

CONFIRMED = "significant across repeats"
CONSISTENT = "same direction in every repeat, not significant"
NOT_SIGNIFICANT = "not significant across repeats"
NOT_TESTED = "not tested across repeats"
# Enough repeats, but the paired test gives no p: every repeat's change is the same, so it has
# no variance to test with (#90). Not assessed, never "not significant".
NOT_ASSESSED = "not assessed across repeats"
MIXED = "no consistent direction"
ONE_REPEAT = "one repeat"
# Compared over the whole table (``repeat_col=None``): no repeat is paired with the control's,
# as in the exploratory screen of tables whose repeats cannot be paired (owner decision 68).
WHOLE_TABLE = "no repeats paired"
_VALUES = {
    None: "values normalised to each repeat's control",
    "ratio": "values normalised to each repeat's control, as declared in the Setup",
    "difference": "the differences from each repeat's control, as declared in the Setup",
}
# With exactly MIN_REPEATS repeats each verdict shows its repeats' contrasts and the t interval
# of the effect, and its section says this once (plan v2, owner, 2026-10-06).
LIMITED_REPLICATION = (
    f"With {MIN_REPEATS} biological repeats, very limited biological replication: each "
    "verdict gives the change in each repeat and the 95% t interval of the change, which is "
    "wide; a change that is not significant is not evidence of no change."
)
VERDICTS = (
    CONFIRMED,
    CONSISTENT,
    NOT_SIGNIFICANT,
    NOT_ASSESSED,
    NOT_TESTED,
    MIXED,
    ONE_REPEAT,
    WHOLE_TABLE,
)
# The status of a contrast whose repeat holds no control field (``condition_contrast``).
NO_CONTROL = "no control group in"


def _by_condition(frame: Any) -> pd.DataFrame:
    if frame is None or len(frame) == 0:
        return pd.DataFrame()
    return frame.drop_duplicates("condition").set_index("condition")


def _repeats_held(contrast: Any) -> tuple[dict[Any, list[Any]], dict[Any, list[Any]]]:
    """Per condition, the biological repeats it is compared with the control in, and those
    it was imaged in without the control (left out of every test)."""
    table = getattr(contrast, "table", None)
    if table is None or not len(table) or "status" not in table:
        return {}, {}
    repeat = REPEAT_COLUMN if REPEAT_COLUMN in table else None
    held: dict[Any, list[Any]] = {}
    without: dict[Any, list[Any]] = {}
    for row in table.to_dict("records"):
        mine = without if str(row["status"]).startswith(NO_CONTROL) else held
        mine.setdefault(row["condition"], []).append(row[repeat] if repeat else 0)
    return held, without


def unpaired_conditions(contrast: Any) -> list[str]:
    """The conditions no biological repeat holds beside the control: never compared."""
    held, without = _repeats_held(contrast)
    return [str(c) for c in without if c not in held]


def _left_out(contrast: Any, condition: Any, control: str, word: str) -> str:
    """``3 of its 4 biological repeats hold ctrl; 2026_01_26 left out``, for a condition
    also imaged in repeats without the control; empty otherwise."""
    held, without = _repeats_held(contrast)
    missing = without.get(condition, [])
    if not missing or condition not in held:
        return ""
    return left_out([str(r) for r in held[condition]], [str(r) for r in missing], control, word)


def _direction_rows(contrast: Any) -> pd.DataFrame:
    """The across-repeat rows, or with one repeat their equivalent from the per-repeat table."""
    across = _by_condition(getattr(contrast, "repeats", None))
    if len(across):
        return across
    table = contrast.table[contrast.table["mean"].notna() & contrast.table["control_mean"].notna()]
    rows = []
    for condition, block in table.groupby("condition", sort=False):
        difference = block["mean"] - block["control_mean"]
        rows.append(
            {
                "condition": condition,
                "control_condition": block["control_condition"].iloc[0],
                "repeats": len(block),
                "lower": int((difference < 0).sum()),
                "higher": int((difference > 0).sum()),
                "d_mean": float(block["d_objects"].mean()),
                "q_paired_t": np.nan,
                "q_paired_t_normalised": np.nan,
            }
        )
    return _by_condition(pd.DataFrame(rows))


def _paired(row: pd.Series, n: int, word: str) -> tuple[bool, str]:
    """``(confirmed, words)`` of the paired test across repeats: its p and its q."""
    q, p, which = row["q_paired_t_normalised"], row.get("p_paired_t_normalised"), "normalised"
    if pd.isna(q):
        q, p, which = row["q_paired_t"], row.get("p_paired_t"), "raw"
    if pd.isna(q) and n >= MIN_REPEATS:  # enough repeats, all equal (``paired_t``): no spread
        return False, f"no paired test: the change is the same in every {word}"
    if pd.isna(q):
        return False, f"the paired test needs {count(MIN_REPEATS, word)}"
    confirmed = bool(q <= ALPHA)
    uncorrected = f"p {p_value(p)}, " if pd.notna(p) else ""
    words = f"paired t-test on the {n} repeat means {uncorrected}q {p_value(q)}"
    words += f" (screen-wide q {p_value(row['q_screen'])})" if pd.notna(row.get("q_screen")) else ""
    words += "" if which == "normalised" else " (raw values)"
    raw = row["q_paired_t"]
    if which == "normalised" and pd.notna(raw) and (raw <= ALPHA) != confirmed:
        words += f"; on raw values q {p_value(raw)}"
    return confirmed, words


def change_words(contrast: Any, condition: Any) -> str:
    """The change in the feature's own terms: the geometric mean of the per-repeat ratios of
    the condition's mean to its control's (what the normalised paired test reads)."""
    table = getattr(contrast, "table", None)
    if table is None or "mean" not in table:
        return ""
    rows = table[table["condition"] == condition]
    rows = rows[rows["mean"].notna() & rows["control_mean"].notna()]
    log = getattr(contrast, "settings", {}).get("log_scale")
    values, _, fold = repeat_values(rows["mean"], rows["control_mean"], log)
    if not len(rows) or values != "normalised":
        return ""
    side = "lower" if fold < 1 else "higher"
    return f"mean {percent_fine(abs(fold - 1))} {side} than the control"


def limited_words(row: Any, values: str) -> str:
    """``change ×0.82, ×0.75 and ×0.91 in the 3 repeats, ×0.83 overall, 95% t interval
    ×0.68 to ×1.01``: a verdict on exactly ``MIN_REPEATS`` repeats (``row`` holds
    ``repeat_contrasts``, ``ci_low``, ``ci_high`` and the change); empty otherwise (plan v2,
    owner, 2026-10-06)."""
    text = row.get("repeat_contrasts")
    if int(row.get("repeats", 0)) != MIN_REPEATS or not isinstance(text, str) or not text:
        return ""
    named = "fold_change" if values == "normalised" else "mean_difference"
    effect = row["change"] if "change" in row else row.get(named)
    interval = (
        ", 95% t interval "
        + low_to_high(change(row["ci_low"], values), change(row["ci_high"], values))
        if pd.notna(row.get("ci_low"))
        else ""
    )
    return (
        f"change {contrasts_words(text, values)} in the {MIN_REPEATS} repeats, "
        f"{change(effect, values)} overall{interval}"
    )


def _reagents(contrast: Any, condition: Any, word: str) -> str:
    targets = getattr(contrast, "targets", None)
    if targets is None or len(targets) == 0:
        return ""
    for row in targets.to_dict("records"):
        if condition in row["reagents"]:
            others = [r for r in row["reagents"] if r != condition]
            verb = "agrees" if len(others) == 1 else "agree"
            if not row["repeats"]:
                return f"{listing(others, 2)} ({row['target']}) not imaged in the same {word}"
            return (
                f"{listing(others, 2)} ({row['target']}) {verb} in {row['agree']} of "
                f"{count(int(row['repeats']), word)}"
            )
    return ""


def condition_readings(contrast: Any) -> pd.DataFrame:
    """One row per condition: ``condition``, ``control_condition``, ``verdict`` (one of
    ``VERDICTS``), ``direction`` (lower, higher or mixed) and ``reading``, the sentence."""
    rows = _direction_rows(contrast)
    columns = ["condition", "control_condition", "verdict", "direction", "reading"]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    cells = _by_condition(getattr(contrast, "cells", None))
    word = column_word(contrast.settings.get("repeat_col"))
    words = observation_words(contrast.settings)
    out = [
        _reading(contrast, condition, row, cells, word, words) for condition, row in rows.iterrows()
    ]
    return pd.DataFrame(out, columns=columns)


def _reading(
    contrast: Any,
    condition: Any,
    row: pd.Series,
    cells: pd.DataFrame,
    word: str,
    words: tuple[str, str],
) -> dict[str, Any]:
    """One condition's reading: its verdict, direction and sentence."""
    n, lower, higher = int(row["repeats"]), int(row["lower"]), int(row["higher"])
    direction = "lower" if lower == n else "higher" if higher == n else "mixed"
    effect = _effect_words(contrast, condition, row, n)
    verdict, parts = _verdict(row, n, direction, effect, word)
    if contrast.settings.get("repeat_col") is None:  # the whole table: no repeat to name
        over = f"{direction} than the control over the whole table"
        verdict, parts = WHOLE_TABLE, [over + (f" ({effect})" if effect else "")]
    left_out = _left_out(contrast, condition, str(row["control_condition"]), word)
    parts[1:1] = [left_out] if left_out else []
    cell = _cells(cells.loc[condition] if condition in cells.index else None, words, n == 1)
    parts += [cell] if cell else []
    reagents = _reagents(contrast, condition, word)
    parts += [reagents] if reagents else []
    return {
        "condition": condition,
        "control_condition": row["control_condition"],
        "verdict": verdict,
        "direction": direction,
        "reading": f"{condition} — {verdict}: " + "; ".join(parts) + ".",
    }


def _effect_words(contrast: Any, condition: Any, row: pd.Series, n: int) -> str:
    """Cohen's d (of the one repeat, else the mean per repeat) and the change, as far as
    they are known."""
    # One repeat has one d: said as the d of that repeat, not as a mean.
    d = (
        ""
        if pd.isna(row["d_mean"])
        else f"Cohen's d {row['d_mean']:+.2f}"
        if n == 1
        else f"Cohen's d per repeat, mean {row['d_mean']:+.2f}"
    )
    change = change_words(contrast, condition)
    return ", ".join(x for x in (d, change) if x)


def _verdict(
    row: pd.Series, n: int, direction: str, effect: str, word: str
) -> tuple[str, list[str]]:
    """The verdict and the reading's first parts: the direction over the repeats, the paired
    test and, with exactly ``MIN_REPEATS`` repeats, the change in each."""
    lower, higher = int(row["lower"]), int(row["higher"])
    if n == 1:
        one = f"{direction} than the control in its one {word}"
        return ONE_REPEAT, [one + (f" ({effect})" if effect else "")]
    confirmed, paired = _paired(row, n, word)
    if direction == "mixed":
        verdict = MIXED
        parts = [f"lower in {lower} and higher in {higher} of {n} {word}s"]
    else:
        trend = CONSISTENT if n >= TREND_REPEATS else NOT_SIGNIFICANT
        unassessed = pd.isna(row["q_paired_t_normalised"]) and pd.isna(row["q_paired_t"])
        trend = NOT_ASSESSED if unassessed else trend  # no p: not a negative result (#90)
        verdict = CONFIRMED if confirmed else trend if n >= MIN_REPEATS else NOT_TESTED
        parts = [f"{direction} in {n} of {n} {word}s" + (f" ({effect})" if effect else "")]
    parts.append(paired)
    values = "normalised" if pd.notna(row.get("fold_change")) else "raw"
    limited = limited_words(row, values)
    parts += [limited] if limited else []
    return verdict, parts


# A control with fewer fields than this in a repeat makes the comparisons with it move together
# (owner, 2026-10-06, audit 8: against a control of 1 field the changes of two conditions of
# 3 fields correlate at 0.66-0.82, of 2 fields at 0.56, of 3 or 5 fields at 0.37-0.39).
FEW_CONTROL_FIELDS = 3


def _together(contrast: Any, discovery: Any) -> dict[Any, dict[str, list[str]]]:
    """Per control: the features (``""`` for the readout alone) on which two or more
    conditions are significant across repeats the same way against it."""
    if discovery is not None and len(getattr(discovery, "tests", ())):
        tests = discovery.tests[discovery.tests["confirmed"].fillna(False).astype(bool)]
        up = tests["higher"] == tests["repeats"]
        rows = tests.assign(direction=np.where(up, "higher", "lower"))
    else:
        readings = condition_readings(contrast)
        rows = readings[readings["verdict"] == CONFIRMED].assign(feature="")
    found: dict[Any, dict[str, list[str]]] = {}
    for (feature, control, _), block in rows.groupby(
        ["feature", "control_condition", "direction"], sort=False
    ):
        if len(block) >= 2:
            names = [str(c) for c in block["condition"]]
            found.setdefault(control, {})[feature] = names
    return found


def shared_control_line(contrast: Any, discovery: Any = None) -> str | None:
    """One line when two or more conditions are significant the same way against a control
    imaged in fewer than ``FEW_CONTROL_FIELDS`` fields in a repeat (owner, 2026-10-06, audit
    8): its own noise moves every comparison with it, so they are not independent
    confirmations; ``None`` otherwise."""
    table = getattr(contrast, "table", None)
    if table is None or "control_fields" not in table or not len(table):
        return None
    fields = table.groupby("control_condition")["control_fields"].agg(["min", "max"])
    parts = []
    for control, by_feature in _together(contrast, discovery).items():
        if control not in fields.index or fields.loc[control, "min"] >= FEW_CONTROL_FIELDS:
            continue
        low, high = (int(v) for v in fields.loc[control])
        held = count(high, "field") if low == high else f"{low} to {count(high, 'field')}"
        for feature, names in list(by_feature.items())[:3]:
            on = f"on {feature}, " if feature else ""
            parts.append(f"{on}{listing(names, 4)} against {control}, {held} in a repeat")
    if not parts:
        return None
    return (
        f"Shared small control: {'; '.join(parts)}. These conditions are significant the same "
        f"way against a control imaged in fewer than {FEW_CONTROL_FIELDS} fields in a repeat: "
        "a control mean off by chance in a repeat moves every comparison with it, so they are "
        "not independent confirmations; more control fields would tell them apart."
    )


def _head(contrast: Any, control: str, screen: str, held: int, word: str) -> str:
    """The heading of the readings: what is read against ``control`` and which test decides,
    over the whole table, with fewer than ``MIN_REPEATS`` repeats, or across the repeats;
    ``screen`` is the sentence on the exploratory screen that ends it."""
    if contrast.settings.get("repeat_col") is None:
        code = unpaired_code(contrast.settings)
        why = (
            "the table holds no biological repeats to pair"
            if code is None
            else f"the biological repeats could not be paired with the control ({code})"
        )
        head = (
            f"Reading, condition by condition, against {control}, over the whole table: the "
            f"direction and Cohen's d; {why}, so whether a difference is reproducible across "
            "repeats is not tested (the paired t-test on the repeat means, which needs "
            f"{MIN_REPEATS} paired repeats). The {screen}"
        )
    elif held < MIN_REPEATS:
        # One or two repeats: no verdict, no trend; only what applies (audit 10, A22, C24).
        where = f"one {word}" if held == 1 else f"{held} {word}s"
        head = (
            f"Reading, condition by condition, against {control}, in {where}: the direction "
            f"and Cohen's d of {'that repeat' if held == 1 else 'each'}; whether a difference "
            f"holds across repeats needs {MIN_REPEATS} of them (the paired t-test on the "
            f"repeat means). The {screen}"
        )
    else:
        # The scale declared said (plan v2); the trend, the 3-repeat clause where they apply.
        values = _VALUES.get(contrast.settings.get("scale"), _VALUES[None])
        few = " (with 3 repeats only large, consistent effects reach it)" if held == 3 else ""
        trend = (
            "Same direction, not significant: on one side of the control in every repeat without "
            "reaching q ≤ 0.05, a consistent trend and not evidence of no effect, said from "
            f"{TREND_REPEATS} repeats"
            if held >= TREND_REPEATS
            else f"No trend is called below {TREND_REPEATS} repeats: every repeat goes the same "
            "way by chance too often (1 experiment in 4 with 3 repeats)"
        )
        head = (
            f"Reading, condition by condition, against {control}. Significant across repeats: "
            f"the paired t-test on the biological repeat means (as SuperPlots; {values}) gives "
            f"q ≤ 0.05 after Benjamini-Hochberg {family_words(contrast.settings, own=True)}: "
            f"this is the result to report{few}. {trend}. Beside it, the {screen}"
        )
    return head


def readings_parts(contrast: Any, indent: int = 2) -> list[str]:
    """The readings under a one-line heading, then the conditions never compared (empty
    without a contrast to read)."""
    readings = condition_readings(contrast)
    unpaired = unpaired_conditions(contrast) if contrast is not None else []
    word = column_word(contrast.settings.get("repeat_col")) if contrast is not None else ""
    if readings.empty:
        if not unpaired:
            return []
        control = " · ".join(str(v) for v in contrast.settings["control"].values())
        return [wrap(not_compared(unpaired, control, word), indent, hang=indent + 2)]
    controls = sorted(set(map(str, readings["control_condition"])))
    control = listing(controls, 3)
    if contrast.settings.get("comparisons"):
        # Every control named, never one hidden behind "and 1 more" (owner, 2026-10-05).
        control = f"its own control, {listing(controls, len(controls))}"
    unit = observation_words(contrast.settings)[0]
    held = int(_direction_rows(contrast)["repeats"].max())
    screen = f"{unit}-level screen (as Plot&Stats, every {unit} an independent draw) is " + (
        "exploratory: it finds candidates, not effects that repeat:"
    )
    head = _head(contrast, control, screen, held, word)
    several = bool(contrast.settings.get("comparisons"))
    design = _design(contrast, "control" if several else control)
    lines = [wrap(design + head, indent, hang=indent + 2)] + [
        wrap(f"- {text}", indent + 2, hang=indent + 4) for text in readings["reading"]
    ]
    if (_direction_rows(contrast)["repeats"] == MIN_REPEATS).any():
        lines.append(wrap(LIMITED_REPLICATION, indent + 2, hang=indent + 2))
    if unpaired:
        lines.append(wrap(not_compared(unpaired, control, word), indent + 2, hang=indent + 4))
    # Main verdicts joining two controls apart in intensity (owner, 2026-10-05).
    return lines + own_gap_lines(contrast, indent + 2)


def _design(contrast: Any, control: str) -> str:
    """The design in one sentence: the sub-experiments (or the declared experiments) and a
    condition that joins sets of repeats into one; empty when neither applies."""
    across = getattr(contrast, "repeats", None)
    if across is None or "experiment" not in across or not len(across):
        return ""
    word = column_word(contrast.settings.get("repeat_col"))
    text = ""
    if across["experiment"].nunique() > 1:
        groups = [
            listing(list(block["condition"].astype(str)), 3)
            for _, block in across.groupby("experiment", sort=False)
        ]
        sizes = sorted({int(n) for n in across["repeats"]})
        held = count(sizes[0], word) if len(sizes) == 1 else f"{sizes[0]} to {sizes[-1]} {word}s"
        declared = contrast.settings.get("declared_experiments")  # may hold several controls
        kind = "experiments as declared, in" if declared else "sub-experiments, each with its own"
        own = f"{held}" if declared else f"{control} in its own {held}"
        text = f"Design: {len(groups)} {kind} {own} ({'; '.join(groups[:6])}"
        text += f"{'; ...' if len(groups) > 6 else ''}). "
    return text + _bridged(contrast, across, word)


def _bridged(contrast: Any, across: pd.DataFrame, word: str) -> str:
    """``bridge, imaged in both sets of biological repeats, joins them into one
    sub-experiment of 25 tests.``: why a sub-experiment is whole (``_experiments.bridges``);
    its tests are its conditions times the features corrected together."""
    held, _ = _repeats_held(contrast)
    joining = bridges({c: r for c, r in held.items() if c in set(across["condition"])})
    if not joining:
        return ""
    features = max(int(contrast.settings.get("family_features") or 1), 1)
    experiment = across.set_index("condition")["experiment"]
    sentences = []
    for condition, sets in list(joining.items())[:3]:
        members = int((across["experiment"] == experiment[condition]).sum())
        both = "both sets" if sets == 2 else f"all {sets} sets"
        sentences.append(
            f"{condition}, imaged in {both} of {word}s, joins them into one sub-experiment of "
            f"{count(members * features, 'test')}."
        )
    return " ".join(sentences) + " "


def readings_headline(contrast: Any) -> str | None:
    """The verdicts in a few words, the readout first: ``Area, 2 conditions across 3
    biological repeats: same direction in every repeat, not significant: siCCT8#5 and
    siCCT8#8 (lower)``; with one repeat ``no conclusion across repeats (n = 1)``; ``None``
    without a contrast."""
    readings = condition_readings(contrast)
    if readings.empty:
        return None
    word = column_word(contrast.settings.get("repeat_col"))
    feature = contrast.settings["feature"]
    held = _direction_rows(contrast)["repeats"].astype(int)
    n_repeats = int(held.max())
    # Each condition's own repeats: one count when they share it, else the range.
    each = (
        count(n_repeats, word)
        if held.min() == n_repeats
        else f"{held.min()} to {count(n_repeats, word)}"
    )
    table = getattr(contrast, "table", pd.DataFrame())
    repeat_col = contrast.settings.get("repeat_col")
    total = int(table[repeat_col].nunique()) if repeat_col in table else n_repeats
    groups = []
    for verdict in VERDICTS:
        block = readings[readings["verdict"] == verdict]
        if block.empty:
            continue
        names = []
        for direction in ("lower", "higher", "mixed"):
            these = list(block.loc[block["direction"] == direction, "condition"].astype(str))
            if these:
                tail = "" if direction == "mixed" else f" ({direction})"
                names.append(f"{listing(these, 8)}{tail}")
        if verdict in (ONE_REPEAT, WHOLE_TABLE):
            groups.append("; ".join(names))
        else:
            groups.append(f"{verdict}: {'; '.join(names)}")
    if repeat_col is None:
        text = (
            f"{feature}, {count(len(readings), 'condition')} over the whole table (no repeats "
            "paired, so no conclusion across repeats): "
        )
    elif n_repeats == 1:
        text = (
            f"{feature}, {count(len(readings), 'condition')} in one {word} (n = 1, so no "
            "conclusion across repeats): "
        )
    else:
        text = f"{feature}, {count(len(readings), 'condition')} " + (
            f"across {each}: "
            if total <= n_repeats
            else f"against the control, each in {each} ({total} in all): "
        )
    text += "; ".join(groups)
    if n_repeats < MIN_REPEATS:
        text += _cells_headline(contrast)
    return text


def _cells_headline(contrast: Any) -> str:
    """Without the paired test the cell-level test is the one that responds: its count and
    false-positive chance, for the headline."""
    cells = _by_condition(getattr(contrast, "cells", None))
    versions = [_cell_version(row) for _, row in cells.iterrows()]
    tested = [v for v in versions if pd.notna(v[2])]
    if not tested:
        return ""
    lows = [v[3] for v in tested if pd.notna(v[3])]
    highs = [v[4] for v in tested if pd.notna(v[4])]
    chance = chance_words(min(lows), max(highs)) if lows and highs else ""
    passing = sum(v[2] <= ALPHA for v in tested)
    single = int(_direction_rows(contrast)["repeats"].max()) == 1
    unit = observation_words(contrast.settings)[0]
    screen = f"; exploratory {unit}-level screen: {passing} of {len(tested)} at q ≤ {ALPHA:g}"
    return screen + (f" ({_chance_sentence(chance, single)})" if chance else "")


__all__ = [
    "CONFIRMED",
    "CONSISTENT",
    "FEW_CONTROL_FIELDS",
    "LIMITED_REPLICATION",
    "MIXED",
    "NOT_ASSESSED",
    "NOT_SIGNIFICANT",
    "NOT_TESTED",
    "NO_CONTROL",
    "ONE_REPEAT",
    "VERDICTS",
    "WHOLE_TABLE",
    "change_words",
    "condition_readings",
    "limited_words",
    "readings_headline",
    "readings_parts",
    "shared_control_line",
    "unpaired_conditions",
]
