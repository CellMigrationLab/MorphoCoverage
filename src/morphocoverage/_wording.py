"""Shared wording of the summaries (private): percentages, counts, fields and groups.

Every summary formats numbers through these helpers, so the same number is
written the same way everywhere.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._checks import is_integer

# Benjamini-Hochberg bounds the false discovery rate of each family it corrects, never of the
# report as a whole (plan v2, owner, 2026-10-06): said once where the families are listed.
WITHIN_FAMILY = "The false discovery rate is controlled within each family, not across the report."


def percent(value: float) -> str:
    """A share as a short percentage: ``37%``, ``0.3%``, ``99.5%``; ``undefined`` for NaN.

    Whole percentages round half up (12.5% reads ``13%``). A share that is not
    0 or 1 never reads ``0%`` or ``100%``: below 1% and above 99% it keeps the
    digits that tell it apart (1 in 5000 is ``0.02%``, 199 in 200 ``99.5%``),
    however close to 1 (1 - 1e-12 reads ``99.9999999999%``).
    """
    value = float(value)
    if math.isnan(value):
        return "undefined"
    if value in (0.0, 1.0):
        return f"{100 * value:.0f}%"
    share = 100 * value
    if 0 < share < 1:
        return f"{share:.1g}%"
    if share > 99 and value < 1:
        # The gap to 1 (exact this close to 1) to the digits a float holds of it, at most 9
        # (its error is the spacing of floats at 1): 99.9 must not read 99.90, nor
        # 1 - 1e-12 read 99.99999999990, from rounding error; never rounded to 0 (#555).
        gap = 1 - value
        held = min(9, max(1, math.floor(math.log10(gap / sys.float_info.epsilon))))
        missing = float(f"{100 * gap:.{held}g}")
        digits = max(1, -math.floor(math.log10(missing)))
        text = f"{share:.{digits}f}"
        # A share below 1 never reads 100%, should its digits round up (#555).
        return f"{text}%" if float(text) < 100 else "<100%"
    return f"{math.floor(share + 0.5):.0f}%"


def percent_fine(value: float) -> str:
    """A share with one decimal below 10% (``6.8%``, ``1.8%``), else as ``percent``: for small
    shares set side by side, which whole percentages would read alike."""
    value = float(value)
    if not math.isnan(value) and 0.01 <= value < 0.1:
        return f"{100 * value:.1f}%"
    return percent(value)


def rate(value: float) -> str:
    """A declared rate as it was set: ``2.5%``, ``5%``, ``95%``, ``0.1%`` (never rounded).

    For settings (a tolerance, a confidence level, a target prevalence), which
    ``percent`` would round (2.5% would read ``3%``). Measured shares go
    through ``percent``.
    """
    return f"{100 * float(value):.10g}%"


def p_value(value: float) -> str:
    """A p- or q-value in a sentence: ``< 0.001``, two significant digits below 0.01, four
    decimals from 0.045 to 0.055 (so a value either side of 0.05 never reads 0.050), three
    below 0.1, else two;
    ``–`` for NaN. The figures' cells write it the same way (``plots_pairwise.format_p``)."""
    value = float(value)
    if math.isnan(value):
        return "–"
    if value < 0.001:
        return "< 0.001"
    if 0.045 <= value < 0.055:
        # Either side of 0.05 at four decimals, so a value that misses never reads 0.050.
        return f"{value:.4f}"
    return f"{value:.2g}" if value < 0.01 else f"{value:.3f}" if value < 0.1 else f"{value:.2f}"


def change(value: float, values: str = "normalised") -> str:
    """The change against the control the paired t-test compares: a fold change of the means
    (``×1.25``; three decimals within 10% of no change and five digits within 0.1%, so a tiny
    change never reads ``×1.00``), or with raw ``values`` the difference of the means (``+3.2``);
    ``–`` for NaN."""
    value = float(value)
    if math.isnan(value):
        return "–"
    if values != "normalised":
        return f"{value:+.3g}"
    off = abs(value - 1)
    return f"×{value:.2f}" if off >= 0.1 else f"×{value:.3f}" if off >= 0.001 else f"×{value:.5g}"


def contrasts_words(text: str, values: str) -> str:
    """``×0.82, ×0.75 and ×0.91``: each repeat's contrast of a ``repeat_contrasts`` text
    (``statistics.contrasts_text``, ``R1: 0.82; ...``), written as ``change`` writes one."""
    shown = [change(float(item.rsplit(": ", 1)[1]), values) for item in text.split("; ") if item]
    return listing(shown, len(shown))


def number(value: float) -> str:
    """A count or median as a person reads it: ``7``, ``7.5``, ``1234567``; one decimal at most."""
    value = round(float(value), 1)
    return f"{value:.0f}" if value.is_integer() else f"{value:.1f}"


def count(n: float, word: str, plural: str | None = None) -> str:
    """``1 field``, ``3 fields``, ``2.5 fields`` (``plural`` defaults to ``plural(word)``)."""
    many = plural if plural is not None else _plural(word)
    written = number(n)  # singular when the number as written is 1 (1.04 reads "1 field")
    return f"{written} {word if written == '1' else many}"


def features_counted(
    names: Sequence[Any] | int, share: str | None = None, join: str = " and "
) -> str:
    """``5 features``, or with a labelled state's ``share`` among ``names`` (a number counts
    it), ``4 features and the mitotic share`` (``join`` between them: ``, `` before "and
    their conditions") and ``the mitotic share`` alone: the share is tested with the
    features, in their families, and counted apart (owner, 2026-10-06)."""
    counted = is_integer(names)
    n = int(names) if counted else len(names)
    if not share or not (counted or share in set(names)):
        return count(n, "feature")
    return f"{count(n - 1, 'feature')}{join}the {share}" if n > 1 else f"the {share}"


# Plurals that do not follow the English rules below, for the words this package prints.
_PLURALS = {
    "nucleus": "nuclei",
    "mouse": "mice",
    "fov_summary": "field summaries",
    "field summary": "field summaries",
    "index": "indices",
    "stratum": "strata",
    "leaf": "leaves",
    "fish": "fish",
    "larva": "larvae",
    "person": "people",
}


def plural(word: str) -> str:
    """The plural of a unit's name: ``nuclei``, ``patches``, ``colonies``, ``wells``.

    Known irregular words first, then English rules. A word already ending in
    ``s`` is taken as plural (``organoids``), since observation labels this
    package does not know are kept as the caller wrote them.
    """
    if word in _PLURALS:
        return _PLURALS[word]
    if word.endswith("s"):
        return word
    if word.endswith(("x", "z", "ch", "sh")):
        return f"{word}es"
    if len(word) > 1 and word.endswith("y") and word[-2] not in "aeiou":
        return f"{word[:-1]}ies"
    return f"{word}s"


_plural = plural


def listing(items: Sequence[object], limit: int = 5) -> str:
    """``a, b and c``, or ``a, b, c, d, e and 3 more`` beyond ``limit`` items."""
    names = [str(item) for item in items]
    if len(names) > limit:
        return f"{', '.join(names[:limit])} and {len(names) - limit} more"
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def joined_clauses(clauses: Sequence[str]) -> str:
    """``a``, ``a, and b``, ``a, b, and c``: the clauses hold "and" of their own."""
    if len(clauses) == 1:
        return clauses[0]
    return f"{', '.join(clauses[:-1])}, and {clauses[-1]}"


def fields(n: float) -> str:
    """``1 field``, ``12 fields``, ``2.5 fields``."""
    return count(n, "field")


def duration(seconds: float) -> str:
    """``45 s``, ``12 min``, ``1.5 h``: never ``0 min`` for a short time."""
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    return f"{number(seconds / 3600)} h"


def ordinal(n: int) -> str:
    """``1st``, ``2nd``, ``3rd``, ``11th``, ``22nd``."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def shortened(name: object, most: int = 30) -> str:
    """``name`` as a label of at most ``most`` characters, cut in the middle with an ellipsis
    (its start and its end kept); the full name goes where the label is hovered and in the
    CSV."""
    text = str(name)
    if len(text) <= most:
        return text
    # Cut in the middle: names of a series often differ only at their end (siRNA lots, wells).
    head = (most - 1) * 3 // 5
    tail = most - 1 - head
    return text[:head].rstrip() + "…" + text[len(text) - tail :].lstrip()


# The key of a comparing result's settings that holds why its repeats were not paired (the
# refusal's code): the result is the exploratory screen of unpaired tables (owner decision 68).
UNPAIRED_KEY = "repeats_unpaired"
# The code of a result under the declared unpaired design (Spec ADR 0017, UD6): no control of
# the same biological repeat to read, whatever else may refuse the design's own test.
NEEDS_PAIRED_DESIGN = "needs_paired_design"


def unpaired_code(settings: Mapping[str, Any] | None) -> str | None:
    """The code of the pairing refused under a screen's result (``UNPAIRED_KEY``), else
    ``None``; ``NEEDS_PAIRED_DESIGN`` whenever the design is declared unpaired, so that no place
    says the repeats should be paired because their groups could not be read."""
    code = (settings or {}).get(UNPAIRED_KEY)
    if isinstance(code, str) and (settings or {}).get("design") == "unpaired":
        return NEEDS_PAIRED_DESIGN
    return code if isinstance(code, str) else None


# The column the exploratory screen of unpaired tables reads the repeat folders from: their
# label moved out of ``biological_repeat``, an analysis group that is no repeat to pair. Its
# name is never printed: the unit it names is the repeat folder.
UNPAIRED_COLUMN = "repeat_folder"
# A contrast's setting: a biological repeat is in several of its folders, so they are not
# independent (#737); ``_unpaired_declared.SPLIT_FOLDERS`` says what that changes.
SPLIT_FOLDERS_KEY = "split_folders"
# The setting of a screen on rows that each are their own sampling unit: no field was recorded.
NO_FIELD_KEY = "no_field_recorded"
FOLDER_WORDS = ("repeat folder", "repeat folders")
# The same under a declared unpaired design whose ``repeat_group`` is valid: each is a confirmed
# biological repeat, and is called one.
UNPAIRED_REPEAT_COLUMN = "unpaired_biological_repeat"
_ABOVE_FIELD = {
    UNPAIRED_COLUMN: FOLDER_WORDS,
    UNPAIRED_REPEAT_COLUMN: ("biological repeat", "biological repeats"),
}


def folder_unit(unit: object) -> bool:
    """Whether the unit a comparison shuffles and resamples (``settings["unit"]``, a
    ``permutation_unit``) is the repeat folder of an unpaired table, or its confirmed biological
    repeat under a declared unpaired design."""
    return isinstance(unit, str) and unit in _ABOVE_FIELD


def technical_words(unit: object) -> tuple[str, str]:
    """The unit above the field, one and several: the technical repeat, or the repeat folder
    or biological repeat of an unpaired table (never called a technical repeat)."""
    return _ABOVE_FIELD.get(str(unit), ("technical repeat", "technical repeats"))


def well_words(unit: object) -> tuple[str, str]:
    """The same unit in lab words: the well, or the unit of an unpaired table."""
    return technical_words(unit) if folder_unit(unit) else ("well", "wells")


def technical_named(unit: object, plural: bool = True) -> str:
    """The unit with its column, ``technical repeats (well_id)``; the repeat folder alone."""
    word = technical_words(unit)[int(plural)]
    return word if folder_unit(unit) else f"{word} ({unit})"


def technical_drawn(units: Sequence[object]) -> str:
    """The units whole-field draws take, named: ``technical repeats (well_id)`` with their
    columns, the repeat folders of an unpaired table."""
    if all(folder_unit(unit) for unit in units):
        return listing([technical_words(unit)[1] for unit in units])
    return f"technical repeats ({listing([str(u) for u in units])})"


def between_words(units: Sequence[object]) -> str:
    """The variation between those units: ``well-to-well``, or ``folder-to-folder``
    (``repeat-to-repeat`` for confirmed biological repeats)."""
    if all(unit == UNPAIRED_REPEAT_COLUMN for unit in units):
        return "repeat-to-repeat"
    return "folder-to-folder" if all(folder_unit(u) for u in units) else "well-to-well"


def folder_status(status: str, unit: object = UNPAIRED_COLUMN) -> str:
    """A status of the randomization test, its unit said as the repeat folder (unpaired
    tables: the folder is the unit, never a technical repeat) or as ``unit`` is called."""
    one, several = technical_words(unit)
    return status.replace("technical repeats", several).replace("technical repeat", one)


def column_word(column: object) -> str:
    """A column's own name as a word: ``plate``, ``biological repeat`` (underscores as spaces)."""
    return str(column).replace("_", " ")


def where(group: Mapping[str, Any]) -> str:
    """``condition=MOCK, biological_repeat=1A``, or a pooled label for an empty group."""
    return ", ".join(f"{k}={v}" for k, v in group.items()) or "all FOVs (pooled)"


def rows_of(frame: pd.DataFrame, group: Mapping[str, Any]) -> pd.DataFrame:
    """The rows of ``frame`` belonging to ``group`` (a missing value matches a missing one)."""
    mask = pd.Series(True, index=frame.index)
    for column, value in group.items():
        missing = value is None or (isinstance(value, float) and np.isnan(value))
        mask &= frame[column].isna() if missing else frame[column].eq(value)
    return frame.loc[mask]


__all__ = [
    "FOLDER_WORDS",
    "NEEDS_PAIRED_DESIGN",
    "NO_FIELD_KEY",
    "SPLIT_FOLDERS_KEY",
    "UNPAIRED_COLUMN",
    "UNPAIRED_KEY",
    "UNPAIRED_REPEAT_COLUMN",
    "WITHIN_FAMILY",
    "between_words",
    "change",
    "column_word",
    "contrasts_words",
    "count",
    "duration",
    "features_counted",
    "fields",
    "folder_status",
    "folder_unit",
    "joined_clauses",
    "listing",
    "number",
    "ordinal",
    "p_value",
    "percent",
    "percent_fine",
    "plural",
    "rate",
    "rows_of",
    "shortened",
    "technical_drawn",
    "technical_named",
    "technical_words",
    "unpaired_code",
    "well_words",
    "where",
]
