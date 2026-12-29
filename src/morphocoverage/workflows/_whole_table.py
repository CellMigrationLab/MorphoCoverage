"""The whole-table test in the report (private; ``retrospective``, ``_document``, the page).

Every other feature table is also tested whole, beside the per-feature tests of the
explainable features (owner, 2026-10-06; ``sampling_unit.whole_table``): for each condition
against its own control, does its centre in the table move away from the control's, the same
way in every biological repeat? In a report without explainable features it is the only
test of "Do the features differ between conditions?". Here:

- ``table_pairs``: the comparisons tested, each condition against its own control: the main
  rows of the contrast table with several controls; its rows across experiments are tested
  feature by feature only, each kind's reason said once (``across_reason``): a difference of
  log ratios has no meaning in an embedding; the controls against the master are not a
  condition against its own control;
- ``whole_table_in_report``: the tests, ``None`` without other tables or a comparison;
- ``whole_table_lines``: the words, a block per table, a line per comparison;
- ``with_whole_table``: the block in "Do the features differ between conditions?", of the text
report;
- ``save_whole_table``: the tests as ``WHOLE_CSV``, for the page.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._control import ACROSS, MASTER_RAW, VS
from .._style import wrap
from .._wording import count, p_value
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
    kind's own reason; ``features``: whether explainable features test them instead."""
    reasons = [ACROSS_REASONS[k] for k in ACROSS_REASONS if k in set(kinds)]
    if not reasons:
        return ""
    # Without explainable features, nothing tests those rows (audit 8B).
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
    text = "\n".join(line.removeprefix("  ") for line in lines)
    return with_text(document, "conditions", text, short_text="\n".join(lines))


def save_whole_table(result: WholeTable | None, folder: Path) -> str:
    """The CSV of the tests written in ``folder``: its name, empty without tests."""
    if result is None or not len(result.tests):
        return ""
    path = folder / WHOLE_CSV
    result.tests.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    return WHOLE_CSV
