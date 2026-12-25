"""The words of "Do the conditions differ, and how confidently?" (question 9), short and full.

``contrast_summary(contrast, detail)`` writes a ``ConditionContrast``:

- **short** (the default): what is compared in one sentence; with biological
  repeats kept apart, one table with a row per condition across the repeats
  (the direction in each repeat, the per-repeat d, the sign-flip and paired
  t-tests on the repeat means, ``contrast_repeats``); one table with a row per
  contrast within a repeat (at most ``SHORT_CONTRASTS`` rows, else a pointer to
  the full form) (fields, observations and technical repeats on each side,
  Cohen's d with observations, fields and technical repeats as the unit, the
  randomization test), one table with the JCS effect size's same-sign shares
  over the draws (the range over the contrasts per sample size), then each
  caveat once: why a contrast has no test, an unstable d, what the test and
  the draws cannot say;
- **full**: the same comparison with every number: the counts and effect
  sizes of each contrast, each test with its unit, assignments and
  Bonferroni factor, the JCS effect size of every draw size with its median
  and interquartile band, and every caveat once, naming the contrasts it
  concerns.

``contrast_parts(contrast, indent)`` gives the short form as ``(lines,
cautions)``, so the report can print the caveats of question 9 once.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._caveats import assumption, caveat_lines
from .._control import control_name, versus
from .._statistics_roles import WITHIN_REPEAT_HEAD, WITHIN_REPEAT_ROLE
from .._style import SINGLE_LEVEL, among, check_detail, low_to_high, span, table, wrap
from .._too_few import none_run
from .._unpaired_declared import ONE_TEST
from .._wording import (
    NO_FIELD_KEY,
    between_words,
    column_word,
    count,
    folder_status,
    folder_unit,
    listing,
    number,
    percent,
    technical_drawn,
    technical_named,
    technical_words,
)
from ..metadata import REPEAT_COLUMN
from ..schema import observation_words
from ..statistics import ALPHA
from ._groups import lacks_control
from ._null_counts import family_rows
from ._units import FIELD, NOT_INDEPENDENT, UNKNOWN_WELLS_ADVICE, opposite_signs
from .across_text import across_parts
from .cells_text import cells_parts
from .object_rules import RANDOM_OBJECTS, WHOLE_FOVS
from .reading_text import readings_parts
from .reagents_text import reagents_parts
from .repeat_plan_text import plan_parts
from .repeats_text import (
    _range,
    _repeat_head,
    _repeat_rows,
    _repeats,
    repeat_cautions,
    single_values,
)

# Units a side at or below which a d on unit means is not computed: from so few means a d
# can be very large by chance, so it could not help.
FEW_UNITS_D = 3
P_ALPHA = ALPHA  # the p-value at which contrasts of opposite signs are flagged
# Per-repeat contrasts printed in the short form when the across-repeat table is there.
SHORT_CONTRASTS = 12
_MEANS_ONLY = (
    "The test and the effect sizes compare means: a difference confined to a subpopulation of "
    "{words} or to the shape of the distribution is not tested (see the unusual {words}{rare})."
)
_DECLARED = (
    "whole fields, treated as independent samples as declared (fields_independent; if they came "
    "from a few wells or dishes, the p-value tests those wells, not the condition)"
)


def _short_statistic(value: float) -> str:
    """As ``statistic``, in a table cell: ``inf`` for a perfect separation."""
    if np.isinf(value):
        return "inf" if value > 0 else "-inf"
    return "–" if np.isnan(value) else f"{value:+.2f}"


def _name(row: dict[str, Any], repeat_col: str | None) -> str:
    """``LATS1 vs MOCK, repeat 1A``: the contrast, and its repeat when repeats are kept
    apart."""
    name = versus(row["condition"], row["control_condition"])
    # CellPatcher's "single" names a folder level the data did not have: no repeat to name.
    if not repeat_col or str(row[REPEAT_COLUMN]) == SINGLE_LEVEL:
        return name
    return f"{name}, repeat {row[REPEAT_COLUMN]}"


def _head(contrast: Any, short: bool) -> str:
    """What is compared: the feature, the control, the repeats, the units."""
    settings = contrast.settings
    control, repeat_col, shared = settings["control"], settings["repeat_col"], settings.get("unit")
    within = f", within each {column_word(repeat_col)}" if repeat_col else ""
    words = observation_words(settings)[1]
    # With comparisons each condition is against its own control, named in its rows.
    against = f"the control ({control_name(control)})" if control else "its own control"
    if short:
        above = technical_words(shared)[1] + ("" if folder_unit(shared) else " (tech.)")
        units = f"{words}, fields and {above}" if shared else f"{words} and fields"
        return (
            f"{settings['feature']}, each condition against {against}{within}; the "
            f"fields of a condition's analysis groups are pooled. Cohen's d with {units} as "
            "the unit:"
        )
    compared = f"Feature {settings['feature']}, each condition against {against}{within}"
    if single_values(contrast):
        return f"{compared}:"
    return (
        f"{compared}. The fields of a condition's analysis groups are pooled for this comparison. "
        f"{words.capitalize()} are compared as Plot&Stats does and, since a "
        "microscope acquires them through fields, with the field as the unit"
        + (
            f" and, where each side has at least two, with the {technical_named(shared, False)} "
            "as the unit."
            if shared
            else "."
        )
    )


def _test_cell(row: dict[str, Any]) -> str:
    if lacks_control(row["status"]):
        return "no control fields"
    if row["status"] != "ok":
        return "no test"
    return f"{row['p_value']:.3g} ({row['p_bonferroni']:.3g})"


def _one_per_field(contrast: Any) -> bool:
    """Whether every compared field holds one observation (fields and observations coincide)."""
    table = contrast.table
    counted = table["fields"] > 0
    return bool(counted.any()) and bool(
        (table.loc[counted, "observations"] == table.loc[counted, "fields"]).all()
        and (
            table.loc[counted, "control_observations"] == table.loc[counted, "control_fields"]
        ).all()
    )


def _contrast_rows(contrast: Any, full: bool) -> tuple[list[list[str]], list[str]]:
    """One row per contrast: counts, effect sizes and (short) the test; and its columns."""
    settings = contrast.settings
    repeat_col, shared = settings["repeat_col"], settings.get("unit")
    words = observation_words(settings)[1]
    with_technical = shared and contrast.table["d_technical"].notna().any()
    # One observation per field: the d on field means is the d on observations.
    by_field = not _one_per_field(contrast)
    technical = "tech. repeats" if full else "tech."
    if folder_unit(shared):
        technical = technical_words(shared)[1].removeprefix("" if full else "repeat ")
    columns = ["contrast", "fields", words, *([technical] if shared else [])]
    columns += [f"d on {words}", *(["d on field means"] if by_field else [])]
    columns += [f"d on {technical} means"] if with_technical else []
    unit = observation_words(settings)[0]
    # The JCS effect size: the difference over the control's SD (Glass's delta).
    columns += [f"over control SD, every {unit}"] if full else ["p (Bonferroni)"]
    rows = []
    for row in contrast.table.to_dict("records"):
        if lacks_control(row["status"]):
            # Nothing was counted without a control: never "0 vs 0" (audit 10, B6 and C7).
            blank = ["–"] * (len(columns) - 2)
            rows.append([_name(row, repeat_col), "no own control in this repeat", *blank])
            continue
        cells = [
            _name(row, repeat_col),
            f"{int(row['fields'])} vs {int(row['control_fields'])}",
            f"{int(row['observations'])} vs {int(row['control_observations'])}",
        ]
        if shared:
            cells.append(f"{int(row['technical'])} vs {int(row['control_technical'])}")
        cells.append(_short_statistic(row["d_objects"]))
        if by_field:
            cells.append(_short_statistic(row["d_fields"]))
        if with_technical:
            cells.append(_short_statistic(row["d_technical"]))
        cells.append(_short_statistic(row["effect_full"]) if full else _test_cell(row))
        rows.append(cells)
    return rows, columns


def across_tested(contrast: Any) -> bool:
    """Whether some condition has a test across the biological repeats."""
    repeats = _repeats(contrast)
    return bool(len(repeats) and repeats["p_paired_t"].notna().any())


# The per-repeat reason that the test across repeats answers: one well or dish a side.
ONE_UNIT = "only one technical repeat"


def design_limited(status: str) -> bool:
    """Whether a contrast is untested because of the design (one or few technical repeats or
    fields a side), not because something is missing."""
    why = (ONE_UNIT, "fewer than 2 fields", "too few technical repeats", ONE_TEST)
    return status.startswith(why)


def _untested(contrast: Any) -> list[str]:
    """Why contrasts have no test, once per reason, with the contrasts it concerns. A test the
    design cannot run (one or few technical repeats a side) is a note, not a caution: it is
    the usual design, and the test across repeats, when there is one, answers the question."""
    repeat_col = contrast.settings["repeat_col"]
    table_ = contrast.table
    # A repeat without the control is said once, in the readings ("left out", "Not
    # compared"), with the conditions it concerns; the others are counted among the rest.
    table_ = table_[~table_["status"].map(lacks_control).astype(bool)]
    n = len(table_)
    lines: list[str] = []
    untested = table_[table_["status"] != "ok"]
    limited = untested["status"].map(design_limited).astype(bool)
    if limited.any() and across_tested(contrast):
        lines.append(
            assumption(
                "Within a repeat the conditions are described by their effect sizes; they are "
                "tested across repeats (the first table)."
            )
        )
    for status, rows in untested.groupby("status", sort=False):
        names = [_name(r, repeat_col) for r in rows.to_dict("records")]
        which = among(len(rows), n, "contrast")
        named = "" if len(rows) == n else f" ({listing(names, 3)})"
        text = f"no well-level test within a repeat in {which}{named}: {status}"
        unit = contrast.settings.get("unit")
        if folder_unit(unit):
            over = f"whole {technical_words(unit)[1]}"
            text = f"no test over {over} in {which}{named}: {folder_status(status, unit)}"
        if status == ONE_TEST:  # the declared unpaired design: no second test beside Welch's
            text = f"no randomization test of the conditions: {status}"
        if design_limited(status):
            if not across_tested(contrast):
                lines.append(assumption(f"{text[0].upper()}{text[1:]}."))
            continue
        # Unknown wells: the advice says it once, with what to do (audit 10, C23).
        lines.append(UNKNOWN_WELLS_ADVICE if status == NOT_INDEPENDENT else text)
    return lines


def _cautions(contrast: Any) -> list[str]:
    """Every caveat of the contrast, once each (see the module)."""
    settings = contrast.settings
    words = observation_words(settings)[1]
    cautions = _untested(contrast)
    sizes = contrast.table[["d_objects", "d_fields", "d_technical"]].to_numpy(dtype=float)
    if np.isinf(sizes).any():
        cautions.append("an infinite d is a perfect separation: no variation within either side")
    if ((contrast.table["permutation_unit"] == FIELD) & contrast.table["p_value"].notna()).any():
        cautions.append(assumption(f"the tests over {_DECLARED}"))
    note = settings.get("unit_note")
    if note:
        cautions.append(f"Note: {note}")
    passing = contrast.table[contrast.table["p_value"] <= P_ALPHA]
    cautions += opposite_signs(
        passing,
        ["condition"],
        settings["repeat_col"],
        lambda key: f"{key[0]} differs from the control at p <= {P_ALPHA:g}",
    )
    # The rare label named only when one is declared (audit 10, C24).
    rare = " and the rare label" if contrast.settings.get("family_share") else ""
    cautions.append(assumption(_MEANS_ONLY.format(words=words, rare=rare)))
    if not contrast.effects.empty:
        whole = contrast.effects[contrast.effects["sampling"] == WHOLE_FOVS]["resampled"]
        resampled = whole.dropna().unique().tolist()
        if resampled:
            partly = (
                "; where a side has fewer than two, they resample its fields only"
                if whole.isna().any()
                else ""
            )
            cautions.append(
                assumption(
                    f"The whole-field draws take the fields of {technical_drawn(resampled)} "
                    "drawn with replacement, so their same-sign share includes "
                    f"{between_words(resampled)} variation{partly}; the random-object draws treat "
                    f"{words} as independent, so their same-sign share is not a confidence "
                    "in the effect."
                )
            )
        else:
            cautions.append(
                assumption(
                    f"The draws resample these fields and {words}, not wells or repeats: a "
                    "same-sign share describes these fields and is not a confidence in the "
                    "effect."
                )
            )
    return cautions


def _draws_short(contrast: Any, indent: int) -> list[str]:
    """The JCS effect size over the contrasts, and its same-sign shares per draw size."""
    words = observation_words(contrast.settings)[1]
    full = contrast.table["effect_full"].astype(float)
    full = full[np.isfinite(full)]
    if full.empty:
        return []
    n = len(contrast.table)
    head = (
        # Named for its paper, so said what it is (audit 10, A22).
        f"JCS effect size (Marcotti et al. 2026: treated mean minus control mean, over the "
        "control SD) from every "
        f"{observation_words(contrast.settings)[0]}: {_range(full)}"
        + (f" over the {n} contrasts" if n > 1 else "")
    )
    effects = contrast.effects
    if effects.empty:
        return [wrap(f"{head}.", indent, hang=indent + 2)]
    head += f"; in draws of a fixed number of {words}, the share of draws with that sign" + (
        " (lowest to highest contrast):" if n > 1 else ":"
    )
    rows = []
    for size, block in effects.groupby("n_objects", sort=True):
        by = {s: b for s, b in block.groupby("sampling")}
        cells = [str(int(size))]
        for sampling in (RANDOM_OBJECTS, WHOLE_FOVS):
            shares = by[sampling]["same_sign"].dropna() if sampling in by else pd.Series([])
            cells.append(span(shares, "percent") if len(shares) else "–")
        taken = by[WHOLE_FOVS]["fields_treated"].dropna() if WHOLE_FOVS in by else []
        cells.append(f"{span(taken)} fields" if len(taken) else "–")
        rows.append(cells)
    columns = [words, f"random {words}", "whole fields", "whole fields took"]
    return [wrap(head, indent, hang=indent + 2), table(rows, columns, indent=indent + 2)]


def _no_within_test(contrast: Any) -> str:
    """Why no contrast within a repeat has a test, from their statuses (audit 10: never "each
    condition has one well" when only the control has one, or when wells are not recorded)."""
    table_ = contrast.table
    reasons = []
    one = table_[table_["status"].astype(str).str.startswith(ONE_UNIT)]
    if len(one):
        lone_control = (one["control_technical"] == 1).all()
        lone_treated = (one["technical"] == 1).all()
        reasons.append(
            "each condition and its control have one well in each repeat"
            if lone_control and lone_treated
            else "the control has one well in each repeat"
            if lone_control
            else "each condition has one well in each repeat"
            if lone_treated
            else "one side has one well in each repeat"
        )
        reasons[-1] += ", no within-repeat technical replication"
    others = table_.loc[~table_.index.isin(one.index), "status"].astype(str)
    for status in dict.fromkeys(others):
        if status == NOT_INDEPENDENT:
            reasons.append("no well recorded, so treated as one well per condition and repeat")
        elif status.startswith("too few technical repeats"):
            reasons.append("too few wells a side for the test to reach p ≤ 0.05")
        elif not lacks_control(status):
            reasons.append(status)
    if any(map(lacks_control, others)):
        reasons.append("some repeats hold no own control")
    return "; ".join(reasons)


def contrast_parts(contrast: Any, indent: int = 0) -> tuple[list[str], list[str]]:
    """The short form of the contrast under ``indent``, and its caveats (see the module)."""
    lines = [wrap(_head(contrast, short=True), indent, hang=indent + 2)]
    if contrast.table.empty:
        reason = contrast.settings.get("reason", "No condition to compare with the control.")
        return [*lines, wrap(reason, indent, hang=indent + 2)], []
    across = not _repeats(contrast).empty
    cell_lines, cell_notes = cells_parts(contrast, indent)
    reading = readings_parts(contrast, indent)
    if not across:
        # A pilot (one repeat): the cell-level test is the one that responds, so it leads.
        lines = reading + cell_lines + lines
    else:
        lines = [*reading, wrap(_repeat_head(contrast), indent, hang=indent + 2)]
        rows, columns = _repeat_rows(contrast)
        lines.append(table(rows, columns, indent=indent + 2))
        lines += reagents_parts(contrast, indent)[0] + cell_lines
        lines.append(
            wrap(f"{WITHIN_REPEAT_HEAD}: {_head(contrast, short=True)}", indent, hang=indent + 2)
        )
    rows, columns = _contrast_rows(contrast, full=False)
    within_untested = bool((contrast.table["status"] != "ok").all())
    if across and within_untested:
        unit, units = observation_words(contrast.settings)
        every = "Every number is in the full report (report_full.txt)."
        where = (
            every  # without a field, question 2 is not assessed
            if contrast.settings.get(NO_FIELD_KEY)
            else "The per-repeat d are in question 2, and every number in the full report "
            "(report_full.txt)."
        )
        text = f"No test within a single repeat: {_no_within_test(contrast)}. "
        text += (
            every
            if none_run(contrast.cells)  # no screen above, no d
            else f"The {units} of one well share its conditions: the {unit}-level "
            "screen above is exploratory, and whether a difference is reproducible is tested on "
            f"the biological repeats. {where}"
        )
        lines[-1] = wrap(text, indent, hang=indent + 2)
    elif across and len(rows) > SHORT_CONTRASTS:
        lines[-1] = wrap(
            f"{WITHIN_REPEAT_HEAD}: {count(len(rows), 'contrast')}, one per condition and "
            "repeat, with Cohen's d on observations and on fields and the randomization test, "
            "are in the full report (report_full.txt).",
            indent,
            hang=indent + 2,
        )
    else:
        lines.append(table(rows, columns, indent=indent + 2))
    tests = _tests_short(contrast)
    lines += [wrap(tests, indent, hang=indent + 2)] if tests else []
    # Across repeats the reading and the tables answer; the JCS draws stay in the full report.
    lines += [] if across else _draws_short(contrast, indent)
    planned, plan_notes = plan_parts(contrast, indent)
    lines += planned + across_parts(contrast, indent)
    side_notes = (reagents_parts(contrast, indent)[1] if across else []) + cell_notes
    return lines, [
        *repeat_cautions(contrast, full=False),
        *side_notes,
        *_cautions(contrast),
        *plan_notes,
    ]


def _tests_short(contrast: Any) -> str | None:
    """How the tested contrasts were tested, in one sentence: the unit shuffled, the fewest
    distinct assignments, exact or shuffled, the Bonferroni factor."""
    tested = contrast.table[contrast.table["status"] == "ok"]
    if tested.empty:
        return None
    units = sorted(set(tested["permutation_unit"]))
    over = listing(
        [
            "whole fields (declared independent)"
            if unit == FIELD
            else f"whole {technical_named(unit)}"
            for unit in units
        ]
    )
    by_unit = tested[tested["permutation_unit"] != FIELD]
    fewest = (
        f", as few as {int(by_unit['distinct_assignments'].min())} distinct assignments"
        if len(by_unit)
        else ""
    )
    exact = (
        "every assignment enumerated"
        if tested["p_exact"].all()
        else (f"{contrast.settings['n_permutations']} shuffles where the assignments are more")
    )
    n = int(family_rows(contrast.table, "p_value").sum())
    return (
        f"Randomization tests over {over}{fewest} ({exact}); p Bonferroni-corrected over "
        f"{count(n, 'comparison')}; {WITHIN_REPEAT_ROLE}."
    )


def _test_sentence(contrast: Any, row: dict[str, Any], n_contrasts: int) -> str:
    """The randomization-test sentence of one tested contrast."""
    if row["permutation_unit"] == FIELD:
        shuffled = _DECLARED
    else:
        shuffled = (
            f"whole {technical_words(row['permutation_unit'])[1]} ("
            + ("" if folder_unit(row["permutation_unit"]) else f"{row['permutation_unit']}; ")
            + f"only {int(row['distinct_assignments'])} distinct assignments exist)"
        )
    how = (
        "every assignment of the condition labels enumerated, so p is exact"
        if row["p_exact"]
        else f"{contrast.settings['n_permutations']} shuffles of the condition labels"
    )
    return (
        f"{_name(row, contrast.settings['repeat_col'])}: randomization test over {shuffled}, "
        f"{how}: p = {row['p_value']:.3g} (Bonferroni over "
        f"{count(n_contrasts, 'comparison')}: {row['p_bonferroni']:.3g})."
    )


def _draw_cells(
    row: dict[str, Any], size: Any, block: pd.DataFrame, repeat_col: Any, resampled: bool
) -> list[str]:
    """One contrast's table row at one draw size: each sampling's median (IQR) and
    same-sign share, the fields taken and, when any draw resampled, the unit resampled."""
    by = block.set_index("sampling")
    cells = [_name(row, repeat_col), str(int(size))]
    for sampling in (RANDOM_OBJECTS, WHOLE_FOVS):
        if sampling not in by.index:
            cells.append("–")
            continue
        r = by.loc[sampling]
        quartiles = low_to_high(format(r["q25"], ".2f"), format(r["q75"], ".2f"))
        cell = f"{r['median']:.2f} ({quartiles})"
        if not pd.isna(r["same_sign"]):
            cell += f", {percent(r['same_sign'])}"
        cells.append(cell)
    whole = by.loc[WHOLE_FOVS] if WHOLE_FOVS in by.index else None
    taken = None if whole is None else whole["fields_treated"]
    cells.append("–" if taken is None or pd.isna(taken) else f"about {number(taken)}")
    if resampled:
        unit = None if whole is None else whole["resampled"]
        named = technical_words(unit)[1] if folder_unit(unit) else unit
        cells.append(named if isinstance(unit, str) else "fields only")
    return cells


def _draw_rows(contrast: Any) -> tuple[list[list[str]], list[str]]:
    """Per contrast and draw size: the median (IQR) and same-sign share of each sampling."""
    words = observation_words(contrast.settings)[1]
    repeat_col = contrast.settings["repeat_col"]
    effects = contrast.effects
    resampled = effects["resampled"].notna().any() if "resampled" in effects else False
    rows = []
    for row in contrast.table.to_dict("records"):
        same = (
            effects[REPEAT_COLUMN].isna()
            if pd.isna(row[REPEAT_COLUMN])
            else effects[REPEAT_COLUMN] == row[REPEAT_COLUMN]
        )
        own = effects[same & (effects["condition"] == row["condition"])]
        for size, block in own.groupby("n_objects", sort=True):
            rows.append(_draw_cells(row, size, block, repeat_col, resampled))
    columns = ["contrast", words, f"random {words}", "whole fields", "fields"]
    return rows, [*columns, *(["resampled"] if resampled else [])]


def _full(contrast: Any) -> str:
    """Every number of the contrast, its tests and its draws (see the module)."""
    lines = [wrap(_head(contrast, short=False), 0, hang=2)]
    if contrast.table.empty:
        lines.append(contrast.settings.get("reason", "No condition to compare with the control."))
        return "\n".join(lines)
    lines += readings_parts(contrast, 0)
    if not _repeats(contrast).empty:
        rows, columns = _repeat_rows(contrast, full=True)
        lines += [wrap(_repeat_head(contrast), 0, hang=2), table(rows, columns)]
        lines += reagents_parts(contrast, 0)[0]
        lines += cells_parts(contrast, 0, full=True)[0]
        lines.append(wrap(f"{WITHIN_REPEAT_HEAD}:", 0, hang=2))
    else:
        lines += cells_parts(contrast, 0, full=True)[0]
    rows, columns = _contrast_rows(contrast, full=True)
    lines.append(table(rows, columns))
    tested = contrast.table[contrast.table["status"] == "ok"]
    n_contrasts = int(family_rows(contrast.table, "p_value").sum())
    lines += [
        wrap(_test_sentence(contrast, row, n_contrasts), 2, hang=4)
        for row in tested.to_dict("records")
    ]
    if len(tested):
        lines.append(wrap(f"These tests within a repeat are {WITHIN_REPEAT_ROLE}.", 2, hang=4))
    if not contrast.effects.empty:
        words = observation_words(contrast.settings)[1]
        lines.append(
            wrap(
                "JCS effect size (Marcotti et al. 2026: treated mean minus control mean, over "
                "the control SD) from "
                f"draws of {words}: median (IQR), and the share of draws with the sign of the "
                f"effect from every {observation_words(contrast.settings)[0]}; fields: the mean "
                "number of acquired fields the whole-field draws took on the treated side.",
                0,
                hang=2,
            )
        )
        draws, names = _draw_rows(contrast)
        lines.append(table(draws, names))
    planned, plan_notes = plan_parts(contrast, 0, full=True)
    lines += planned + across_parts(contrast, 0)
    agree_notes = reagents_parts(contrast, 0)[1]
    cell_notes = cells_parts(contrast, 0, full=True)[1]
    cautions = [
        *repeat_cautions(contrast),
        *agree_notes,
        *cell_notes,
        *_cautions(contrast),
        *plan_notes,
    ]
    lines += caveat_lines(cautions, indent=0, detail="full")
    return "\n".join(lines)


def contrast_summary(contrast: Any, detail: str = "short") -> str:
    """The contrast in a table per contrast and per draw size (short) or with every number
    (full); see the module."""
    if check_detail(detail) == "full":
        return _full(contrast)
    lines, cautions = contrast_parts(contrast)
    return "\n".join([*lines, *caveat_lines(cautions, indent=0)])


__all__ = [
    "FEW_UNITS_D",
    "P_ALPHA",
    "SHORT_CONTRASTS",
    "across_tested",
    "contrast_parts",
    "contrast_summary",
    "design_limited",
    "repeat_cautions",
]
