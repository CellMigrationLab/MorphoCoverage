"""The declared unpaired design in the report (private; ``_report_steps``, ``_document``, the
page): MorphoBricks-Spec ADR 0017.

With ``Setup(design="unpaired")`` the report pairs nothing (``_pairing.paired_inputs``): the
exploratory screen runs as on any tables without paired repeats, and question 9 answers with
Welch's t-test on the biological-repeat means. Here:

- ``unpaired_in_report``: the test of every explainable feature, or, when the biological repeats
  cannot be counted, why it was not run;
- ``with_unpaired_evidence``: ``feature_discovery.csv``'s ``evidence_level`` and
  ``evidence_note`` read that test beside the screen;
- ``with_unpaired``: question 9 of the document, the test first, then the screen;
- ``unpaired_html``: the page's block, with the tests and the repeat means as CSV files.

Shared-private: used by ``_report_steps``, ``_document`` and ``html_report``.
"""

from __future__ import annotations

import html
from collections.abc import MutableMapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._statistics_roles import unpaired_evidence
from .._unpaired_declared import NEEDS_PAIRED_DESIGN, UNPAIRED_DESIGN
from ..sampling_unit.contrast_unpaired import (
    MEAN_COLUMNS,
    TEST_COLUMNS,
    UnpairedContrast,
    unpaired_contrast,
)
from ..sampling_unit.unpaired_text import (
    COLUMNS,
    head,
    reading,
    table_rows,
    tested_rows,
    unpaired_answer,
    unpaired_parts,
    untested_lines,
)
from ._html_data import data_buttons, write_csv

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from ._pairing import Paired
    from .setup import Setup

TESTS_CSV, MEANS_CSV = "tests_unpaired.csv", "repeat_means.csv"


def unpaired_in_report(
    paired: Paired | None, objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup
) -> UnpairedContrast | None:
    """Each condition against its own control by Welch's t-test on the biological-repeat
    means, from the tables paired by repeat group (``setup``: the report's, every explainable
    table attached); ``None`` unless the Setup given declares the unpaired design and compares
    conditions. Without repeats to count, a result without rows that says why."""
    if paired is None or paired.refused is None or not paired.given.compares:
        return None
    given = paired.given
    if given.design != UNPAIRED_DESIGN:
        return None
    if paired.refused.code != NEEDS_PAIRED_DESIGN:
        said = {"design": UNPAIRED_DESIGN, "refused": paired.refused.code}
        empty = (pd.DataFrame(columns=TEST_COLUMNS), pd.DataFrame(columns=MEAN_COLUMNS))
        return UnpairedContrast(*empty, {**said, "why": str(paired.refused)})
    single = given.single_control
    found = unpaired_contrast(
        objects,
        fovs,
        features=setup.columns,
        control=single,
        contrasts=given.contrast_table if single is None else None,
        scales=given.scales,
        families=given.families(fovs),
        **setup.common,
    )
    tables = {"whole_tables": list(setup.feature_tables or {})}
    return replace(found, settings={**found.settings, **tables})


def with_unpaired_evidence(results: MutableMapping[str, Any]) -> None:
    """The discovery's ``evidence_level`` and ``evidence_note`` from the screen and the
    unpaired test (in place); unchanged without either."""
    unpaired, discovery = results.get("unpaired"), results.get("discovery")
    if unpaired is None or discovery is None or not len(discovery.tests):
        return
    tests = unpaired_evidence(discovery.tests, unpaired.tests, unpaired.settings.get("refused"))
    results["discovery"] = replace(discovery, tests=tests)


def with_unpaired(
    document: MicroscopistReport, result: UnpairedContrast | None
) -> MicroscopistReport:
    """The document with the unpaired test first in question 9, then what it said; its answer
    at a glance and its status are the test's (unchanged without a declared unpaired design)."""
    if result is None:
        return document
    short, sections = dict(document.short), dict(document.sections)
    for detail, texts in (("short", short), ("full", sections)):
        before = texts.get("conditions", "")
        said = unpaired_parts(result, detail)
        texts["conditions"] = f"{said}\n\n{before}" if before else said
    status, text = unpaired_answer(result)
    screen = document.headlines.get("conditions", "")
    statuses, headlines = dict(document.statuses), dict(document.headlines)
    # The test's status alone: the exploratory screen's candidates are hypotheses, no answer.
    statuses["conditions"] = status
    said = bool(screen) and not screen.startswith("not assessed")
    headlines["conditions"] = f"{text}; {screen}" if said else text
    return replace(
        document,
        short=short,
        sections=sections,
        statuses=statuses,
        headlines=headlines,
        inputs={**document.inputs, "conditions": "given"},
    )


def unpaired_html(result: UnpairedContrast | None, folder: Path) -> str:
    """The page's block on the unpaired test: what was compared, the table, what is not
    assessed, and the two CSV files (``""`` without a declared unpaired design)."""
    if result is None:
        return ""
    rows = table_rows(tested_rows(result))
    cells = [f"<tr>{''.join(f'<td>{html.escape(c)}</td>' for c in row)}</tr>" for row in rows]
    heads = "".join(f"<th>{html.escape(c)}</th>" for c in COLUMNS)
    grid = (
        f'<table class="rows"><thead><tr>{heads}</tr></thead>'
        f"<tbody>{''.join(cells)}</tbody></table>"
        if rows
        else ""
    )
    said = [line for line in (reading(result), *untested_lines(result)) if line]
    files = [
        (write_csv(result.tests, folder, TESTS_CSV), "Data (CSV)"),
        (write_csv(result.means, folder, MEANS_CSV), "Biological repeat means (CSV)"),
    ]
    return (
        f"<h3>Unpaired design, declared</h3><p>{html.escape(head(result))}</p>{grid}"
        + "".join(f"<p>{html.escape(line)}</p>" for line in said)
        + (f'<p class="tools">{data_buttons(files)}</p>' if len(result.tests) else "")
    )


__all__ = [
    "MEANS_CSV",
    "TESTS_CSV",
    "unpaired_html",
    "unpaired_in_report",
    "with_unpaired",
    "with_unpaired_evidence",
]
