"""The whole-table test in the report (private; ``retrospective``, ``_document``, the page).

Every other feature table is also tested whole, beside the per-feature tests of the
named features (owner, 2026-10-06; ``sampling_unit.whole_table``): for each condition
against its own control, does its centre in the table move away from the control's, the same
way in every biological repeat? In a report without named features it is the only
test of "Do the features differ between conditions?". Here:

- ``table_pairs``: the comparisons tested, each condition against its own control: the main
  rows of the contrast table with several controls; its rows across experiments are tested
  feature by feature only, each kind's reason said once (``across_reason``): a difference of
  log ratios has no meaning in an embedding; the controls against the master are not a
  condition against its own control;
- ``whole_table_in_report``: the tests, ``None`` without other tables or a comparison;
- ``parts_in_report``: the same test on each channel alone, of a table whose columns name one
  (``table_parts``): where the difference is;
- ``whole_table_lines``: the words, a block per table, a line per comparison;
- ``with_whole_table``: the block in "Do the features differ between conditions?", of the text
report;
- ``save_whole_table``: the tests as ``WHOLE_CSV``, for the page.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._control import ACROSS, MASTER_RAW, VS
from .._style import wrap
from .._wording import count, p_value
from ..feature_tables import prefixed
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit._text_bank import section
from ..sampling_unit.whole_table import (
    FEW_CONTROL,
    NO_VARIATION,
    ONE_EACH,
    WholeTable,
    whole_table_tests,
)
from ._missing_features import read_together

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from .setup import Setup

TEXT = section("tables")

WHOLE_CSV = "tests_whole_table.csv"

# Why each kind of row across experiments is not tested on a whole table, its own reason
# (audit 10, owner, 2026-10-06: the log-ratio reason did not fit the master rows).
ACROSS_REASONS = {
    ACROSS: TEXT.whole["ratios"],
    MASTER_RAW: TEXT.whole["masters"],
}


def across_reason(kinds: Any, features: bool) -> str:
    """Why the rows across experiments of the ``kinds`` present are not tested whole, each
    kind's own reason; ``features``: whether named features test them instead."""
    reasons = [ACROSS_REASONS[k] for k in ACROSS_REASONS if k in set(kinds)]
    if not reasons:
        return ""
    # Without named features, nothing tests those rows (audit 8B).
    said = TEXT.whole["across, by feature" if features else "across, not tested"]
    return said.format(why="; ".join(reasons))


def table_pairs(setup: Setup, fovs: pd.DataFrame) -> list[tuple[Any, Any]]:
    """Each condition and its own control, as the main verdicts compare them."""
    if setup.comparisons is not None:
        return [tuple(pair) for pair in setup.comparisons]
    control = (setup.single_control or {}).get(CONDITION_COLUMN)
    if control is None or CONDITION_COLUMN not in fovs:
        return []
    conditions = [c for c in dict.fromkeys(fovs[CONDITION_COLUMN]) if c != control]
    return [(condition, control) for condition in conditions]


def whole_table_in_report(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup
) -> WholeTable | None:
    """The whole-table tests of every other table (see the module), on the raw values (a
    table is never divided by a control); ``None`` without tables, repeats or a comparison."""
    read = read_together(setup).feature_tables  # without the columns often missing
    if not read or REPEAT_COLUMN not in fovs:
        return None
    pairs = table_pairs(setup, fovs)
    if not pairs:
        return None
    result = whole_table_tests(
        objects,
        fovs,
        tables=dict(read),
        pairs=pairs,
        random_state=setup.random_state,
        **setup.common,
    )
    table = setup.contrast_table
    kinds = [] if table is None else list(table["kind"])
    reason = across_reason(kinds, bool(setup.columns))
    return replace(result, settings={**result.settings, "across_not_tested": reason})


# The number that ends the name of an embedding's column: ``DNA__Cells__dinov2_vits14_017``.
_NUMBER = re.compile(r"_\d+$")
# Between a part's table and its name, in the tests of the parts.
PART = ": "


def table_parts(columns: Sequence[Any]) -> dict[str, list[Any]]:
    """The columns of each part of a table, by its name: a channel (``DNA``), for a model that
    reads one channel at a time (``DNA__Cells__model_000``). Read in the names alone, never in the
    model's: empty for one embedding of the whole image (RGB, or a model that takes the channels
    together: one block of columns), and where a column's name does not end in its number."""
    blocks: dict[tuple[str, ...], list[Any]] = {}
    for column in columns:
        if not _NUMBER.search(str(column)):
            return {}
        blocks.setdefault(tuple(_NUMBER.sub("", str(column)).split("__")), []).append(column)
    if len(blocks) < 2 or min(map(len, blocks.values())) < 2 or len(set(map(len, blocks))) > 1:
        return {}
    differ = [i for i, words in enumerate(zip(*blocks, strict=True)) if len(set(words)) > 1]
    return {", ".join(name[i] for i in differ): held for name, held in blocks.items()}


def rows_of_tables(setup: Setup) -> dict[str, list[Any]]:
    """The columns of each other table, then of each of its parts (``table: part``), as the page
    lists them. A column's name begins with its table's when another has a column of that name."""
    rows = {}
    for name, columns in (read_together(setup).feature_tables or {}).items():
        rows[name] = list(columns)
        own = {str(c).removeprefix(prefixed(name, "")): c for c in columns}
        for part, held in table_parts(list(own)).items():
            rows[f"{name}{PART}{part}"] = [own[c] for c in held]
    return rows


def parts_in_report(objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup) -> WholeTable | None:
    """The whole-table test of each part of each other table alone, across the repeats only (one
    permutation: no exploratory p); ``None`` without parts, repeats or a comparison."""
    pairs = table_pairs(setup, fovs) if REPEAT_COLUMN in fovs else []
    own = setup.feature_tables or {}
    tables = {name: held for name, held in rows_of_tables(setup).items() if name not in own}
    if not tables or not pairs:
        return None
    return whole_table_tests(
        objects, fovs, tables=tables, pairs=pairs, permutations=1, **setup.common
    )


def _parts_lines(parts: WholeTable, indent: int) -> list[str]:
    """A line for each comparison and table: how far apart it is in each of its parts."""
    tests = parts.tests.assign(whole=parts.tests["table"].str.partition(PART)[0])
    seen = set(parts.significant().index)
    lines = [wrap(TEXT.whole["parts"], indent, hang=indent + 2)]
    for (name, condition, control), rows in tests.groupby(
        ["whole", "condition", "control"], sort=False
    ):
        said = ", ".join(
            f"{row.table.partition(PART)[2]} {row.effect:.2f}{' ✓' if row.Index in seen else ''}"
            for row in rows.itertuples()
            if pd.notna(row.effect)
        )
        if said:
            line = f"- {name}, {condition}{VS}{control}: {said}."
            lines.append(wrap(line, indent, hang=indent + 2))
    return lines


def _floor_repeats(floor: float, repeats: int) -> str:
    """The repeats behind an exact sign-flip floor of ``2^(1-n)``: only those that show a shift."""
    shifted = round(1 - math.log2(floor))
    if shifted == repeats:
        return count(repeats, "repeat")
    return f"the {count(shifted, 'repeat')} that show{'s' if shifted == 1 else ''} a shift"


def _line(row: Any) -> str:
    """One comparison in words (see the module)."""
    name = f"{row.condition}{VS}{row.control}"
    if row.status != "tested" and not row.repeats:
        return TEXT.whole["no repeat"].format(name=name)
    if row.status == ONE_EACH:
        return TEXT.whole["one each"].format(name=name)
    if row.status == "tested":
        # Beside the verdict, the exact sign-flip floor and the repeats whose control holds
        # few fields (audit 10, owner, 2026-10-06).
        floor = getattr(row, "sign_floor", float("nan"))
        verdict = TEXT.whole["shifted"].format(
            same=row.same_way, repeats=count(row.repeats, "repeat"), p=p_value(row.p_repeats)
        )
        if pd.notna(floor):
            verdict += TEXT.whole["exact"].format(
                floor=floor, repeats=_floor_repeats(floor, row.repeats)
            )
        few = getattr(row, "few_control", "")
        if isinstance(few, str) and few:
            verdict += TEXT.whole["few fields"].format(least=FEW_CONTROL, repeats=few)
    else:
        why = TEXT.whole["no variation"] if row.status == NO_VARIATION else ""
        verdict = f"not tested across repeats, {count(row.repeats, 'repeat')}{why}"
    apart = TEXT.whole["apart"].format(distance=row.effect) if pd.notna(row.effect) else ""
    return f"- {name}: {verdict}{apart}."


def _shuffled(result: WholeTable) -> str:
    """The units the exploratory p shuffles, in words: ``fields``, ``technical repeats``."""
    names = [str(n) for n in dict.fromkeys(result.tests["shuffled"].dropna())] or ["field"]
    words = {"field": "fields", "technical_repeat": "technical repeats"}
    return " or ".join(words.get(n, f"{n} groups") for n in names)


def whole_table_lines(result: WholeTable, indent: int = 2) -> list[str]:
    """A block per table, a line per comparison, then how the tests read (see the module)."""
    tests = result.tests
    lines = [
        wrap(
            TEXT.whole["title"],
            indent,
            hang=indent + 2,
        )
    ]
    for name, rows in tests.groupby("table", sort=False):
        columns = result.settings["tables"][name]
        left = result.settings["left_out"].get(name, 0)
        head = f"{name} ({count(columns, 'column')}"
        head += f"; {count(left, 'observation')} with a missing value left out):" if left else "):"
        lines.append(wrap(head, indent))
        lines += [wrap(_line(row), indent, hang=indent + 2) for row in rows.itertuples()]
    permutations = int(result.settings["permutations"])
    how = TEXT.whole["how"].format(shuffled=_shuffled(result), permutations=permutations)
    lines.append(wrap(how, indent, hang=indent + 2))
    if result.settings.get("across_not_tested"):
        lines.append(wrap(result.settings["across_not_tested"], indent, hang=indent + 2))
    return lines


def with_whole_table(
    document: MicroscopistReport, results: Mapping[str, Any]
) -> MicroscopistReport:
    """``results``' whole-table tests added to "Do the features differ between conditions?"."""
    result = results.get("whole_table")
    if result is None or not len(result.tests):
        return document
    from ._document import with_text

    lines = whole_table_lines(result)
    if (parts := results.get("whole_parts")) is not None:
        lines += _parts_lines(parts, 2)
    text = "\n".join(line.removeprefix("  ") for line in lines)
    return with_text(document, "conditions", text, short_text="\n".join(lines))


def save_whole_table(
    result: WholeTable | None, folder: Path, parts: WholeTable | None = None
) -> str:
    """The CSV of the tests, then those of the ``parts``, written in ``folder``: its name, empty
    without tests."""
    if result is None or not len(result.tests):
        return ""
    path = folder / WHOLE_CSV
    tests = [result.tests]
    if parts is not None:  # they have no exploratory p
        held = [c for c in parts.tests if c not in ("p_shuffle", "permutations")]
        tests.append(parts.tests[held])
    pd.concat(tests, ignore_index=True).to_csv(
        path, index=False, float_format="%.6g", lineterminator="\n"
    )
    return WHOLE_CSV
