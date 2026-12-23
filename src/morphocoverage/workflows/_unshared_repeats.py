"""The exploratory screen of the conditions that share no repeat with their control (private;
``_report_steps``, the page).

In a paired design, a condition imaged in no biological repeat of its control is in no test
across repeats. Its observations may still be compared with the control's, as an exploratory
screen (owner decision of 23 December 2026, #794; the answer given for a design that pairs
nothing, ``_unpaired_screen``). Each such condition is compared with its own control over every
repeat of either: Cohen's d and the randomization test on the observations
(``feature_discovery`` on the tables ``_pairing.screen_inputs`` gives), corrected in a family
of its own. What the conditions sharing a repeat with their control get is not touched. The
difference between the repeats is part of the result and cannot be told from the condition's
effect: that is said beside the numbers, and nothing here is ever called reproducible.

Shared-private: used by ``_report_steps`` and ``html_report``.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._condition_ids import PairingRefused
from .._control import comparison_pairs
from .._observation_units import observation_words
from .._statistics_roles import EVIDENCE_COLUMN, EXPLORATORY_SCREEN, NOT_A_CANDIDATE
from .._style import table, wrap
from .._unpaired import UNPAIRED, UNPAIRED_WHY
from .._wording import count, listing, p_value
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit.discovery import feature_discovery
from ..sampling_unit.reading_text import NO_CONTROL
from ..statistics import ALPHA, benjamini_hochberg
from ._document import with_text
from ._feature_space import with_table
from ._html_data import data_buttons, write_csv
from ._pairing import Paired, screen_inputs
from ._rare_share import compared_columns, with_share
from ._setup_parts import report_jobs

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from .setup import Setup

CSV = "tests_without_shared_repeats.csv"
HEAD = "Compared without a shared repeat (exploratory)"
DESCRIBED_ONLY = "described only"  # a row without a test
SHOWN = 12  # the rows the report prints; the page's CSV holds every one


@dataclass(frozen=True)
class UnsharedScreen:
    """One row per condition and feature (``tests``: d, p, q over these rows alone, the
    repeats of each side; ``status``, why a row has no test), largest |d| first, and what the
    observations are called."""

    tests: pd.DataFrame
    units: str


def unshared_pairs(contrast: Any) -> dict[Any, tuple[Any, Any]]:
    """Per label of ``contrast``, the condition and its control, for the conditions that no
    biological repeat holds beside their control; empty when every condition is one (an
    unpaired design, screened by ``_unpaired_screen``) or none is."""
    rows = getattr(contrast, "table", None)
    if rows is None or not len(rows) or REPEAT_COLUMN not in rows:
        return {}
    alone = rows["status"].astype(str).str.startswith(NO_CONTROL)
    held = set(rows.loc[~alone, "condition"])
    labels = [c for c in rows["condition"].drop_duplicates() if c not in held]
    if not held or not labels:
        return {}
    pairs = comparison_pairs(contrast.settings.get("comparisons") or [])
    control = contrast.settings["control"].get(CONDITION_COLUMN)
    return {label: pairs.get(label, (label, control)) for label in labels}


def unshared_in_report(
    paired: Paired | None, contrast: Any, objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup
) -> UnsharedScreen | None:
    """The screen (see the module) from the ``contrast`` and the tables the report compared;
    ``None`` when every condition shares a repeat with its control, or the repeats were not
    paired."""
    if paired is None or paired.refused is not None or not (pairs := unshared_pairs(contrast)):
        return None
    alone = paired._replace(refused=PairingRefused(UNPAIRED, UNPAIRED_WHY))
    screen = screen_inputs(alone, with_share(objects, setup), fovs, setup)
    if screen is None:
        return None
    read = screen[2]
    single = read.control or {}
    # A control named by its condition alone: only these pairs are tested. Else every condition
    # is, on the same tables, and these rows are kept.
    named = read.single_control is None or (
        set(single) == {CONDITION_COLUMN} and not isinstance(single[CONDITION_COLUMN], tuple)
    )
    found = feature_discovery(
        screen[0],
        screen[1],
        features=compared_columns(setup),
        random_state=setup.random_state,
        n_jobs=report_jobs(setup),
        scales=setup.scales,
        **({"comparisons": list(pairs.values())} if named else {"control": single}),
        **read.common,
    )
    tests = found.tests
    if not named:
        tests = tests[tests["condition"].isin(list(pairs))]
    held = fovs.groupby(CONDITION_COLUMN, sort=False)[REPEAT_COLUMN].nunique()
    sides = list(pairs.values())
    of = dict(zip([*comparison_pairs(sides), *pairs], [*sides, *sides], strict=True))
    q = benjamini_hochberg(tests["p_cells"].to_numpy(dtype=float))
    rows = pd.DataFrame(
        {
            "feature": tests["feature"],
            "condition": [of[c][0] for c in tests["condition"]],
            "control_condition": [of[c][1] for c in tests["condition"]],
            "observations": tests["observations"],
            "control_observations": tests["control_observations"],
            "repeats": [held.get(of[c][0]) for c in tests["condition"]],
            "control_repeats": [held.get(of[c][1]) for c in tests["condition"]],
            "repeats_shared": 0,  # by definition of the screen, said beside each p
            "d": tests["d"],
            "p_cells": tests["p_cells"],
            "q_cells": q,
            EVIDENCE_COLUMN: [_level(v) for v in q],
            "status": tests["status"],
        }
    )
    rows = rows.sort_values("d", key=lambda d: d.abs(), ascending=False, kind="stable")
    units = observation_words(contrast.settings)[1]
    return UnsharedScreen(with_table(rows.reset_index(drop=True), setup), units)


def _level(q: float) -> str:
    """The evidence label of one row; a row without a test has no result to label."""
    if pd.isna(q):
        return DESCRIBED_ONLY
    return EXPLORATORY_SCREEN if q <= ALPHA else NOT_A_CANDIDATE


def _head(result: UnsharedScreen) -> str:
    """What was compared, and what the numbers cannot tell apart; when nothing was tested,
    only that."""
    tests = result.tests
    names = [str(c) for c in tests["condition"].drop_duplicates()]
    was = "was" if len(names) == 1 else "were"
    tested = int(tests["p_cells"].notna().sum())
    if not tested:
        return (
            f"{HEAD}: {listing(names, len(names))} {was} imaged in no biological repeat of the "
            "control, and could not be compared with it over the repeats of each either"
        )
    return (
        f"{HEAD}: {listing(names, len(names))} {was} imaged in no biological repeat of the "
        f"control, so the {result.units} are compared with the control's over every repeat. The "
        "difference between the repeats is part of these numbers and cannot be told from the "
        "effect of the condition: use them to find candidates, never as a reproducible "
        f"difference. Cohen's d on the {result.units}, randomization test, q after "
        f"Benjamini-Hochberg over {'this test' if tested == 1 else f'these {tested} tests'} alone"
    )


COLUMNS = ("condition", "feature", "d", "p", "q", "repeats (condition, control)", "repeats shared")


def _cells(result: UnsharedScreen) -> list[list[str]]:
    """The rows of the table, every one."""
    return [
        [
            f"{r.condition} vs {r.control_condition}",
            str(r.feature),
            "-" if pd.isna(r.d) else f"{r.d:+.2f}",
            "-" if pd.isna(r.p_cells) else p_value(r.p_cells),
            "-" if pd.isna(r.q_cells) else p_value(r.q_cells),
            f"{r.repeats}, {r.control_repeats}",
            "none",
        ]
        for r in result.tests.itertuples()
    ]


def _not_tested(result: UnsharedScreen) -> str:
    """The rows without a test, by the reason (their numbers are a dash); empty without one."""
    left = result.tests[result.tests["p_cells"].isna()]
    said = [
        f"{reason} ({listing([f'{r.condition}, {r.feature}' for r in rows.itertuples()], 6)})"
        for reason, rows in left.groupby("status", sort=False)
    ]
    return f"Not tested: {'; '.join(said)}." if said else ""


def _more(result: UnsharedScreen) -> str:
    """The rows not printed, and where they are."""
    left = len(result.tests) - SHOWN
    return f"{count(left, 'smaller difference')} not shown; the page's {CSV} holds every one."


def with_unshared(
    document: MicroscopistReport, result: UnsharedScreen | None
) -> MicroscopistReport:
    """The document with the screen after question 9's answer, whose status and headline stay;
    unchanged without one."""
    if result is None:
        return document
    rows = table(_cells(result)[:SHOWN], COLUMNS, indent=2)
    more = [wrap(_more(result), 2, hang=2)] if len(result.tests) > SHOWN else []
    why = [wrap(said, 2, hang=2)] if (said := _not_tested(result)) else []
    if result.tests["p_cells"].notna().any():
        text = "\n".join([wrap(f"{_head(result)}:", 0, hang=2), rows, *why, *more])
    else:
        text = "\n".join([wrap(f"{_head(result)}.", 0, hang=2), *why])
    return with_text(document, "conditions", text, status=document.statuses["conditions"])


def unshared_html(result: UnsharedScreen | None, folder: Path) -> str:
    """The page's block, with every row as ``CSV`` (empty without a screen)."""
    if result is None:
        return ""
    cells = [
        f"<tr>{''.join(f'<td>{html.escape(c)}</td>' for c in row)}</tr>"
        for row in _cells(result)[:SHOWN]
    ]
    heads = "".join(f"<th>{html.escape(c)}</th>" for c in COLUMNS)
    more = f"<p>{html.escape(_more(result))}</p>" if len(result.tests) > SHOWN else ""
    more = f"<p>{html.escape(said)}</p>{more}" if (said := _not_tested(result)) else more
    saved = data_buttons([(write_csv(result.tests, folder, CSV), "Data (CSV)")])
    drawn = (
        f'<table class="rows"><thead><tr>{heads}</tr></thead><tbody>{"".join(cells)}</tbody>'
        "</table>"
        if result.tests["p_cells"].notna().any()
        else ""
    )
    return (
        f"<h3>{HEAD}</h3><p>{html.escape(_head(result).removeprefix(f'{HEAD}: '))}.</p>"
        f'{drawn}{more}<p class="tools">{saved}</p>'
    )


__all__ = [
    "CSV",
    "HEAD",
    "UnsharedScreen",
    "unshared_html",
    "unshared_in_report",
    "unshared_pairs",
    "with_unshared",
]
