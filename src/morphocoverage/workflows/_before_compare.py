"""The box "Before you compare": what preprocessing asks to solve before conditions are compared
(private; owner, 25 December 2026).

preprocessing writes the list "solve these first" of its report page as ``report_findings.json``
(its contract §9.5), and MorphoFeature passes the file on unchanged in the feature output. It is
read in one place (``_entry_export.read_findings``) with preprocessing's own ``parse_findings``:
no second format, and nothing is judged again. A feature table that lies in the output of the
program that measured it brings the file of that output (``_entry_input.table_findings``). Without
the file, "The data" says that what preprocessing found is not known, unless the table has no
fields (a blot, any table of single values); nothing else changes.

- **The box** lists every finding by its title, what preprocessing did not check in its own
  words, and where to read what to do. An empty list is never shown as "nothing is wrong".
- **The answers.** A finding *concerns* the comparison when it names a condition that is compared,
  controls included. Then "Do the conditions differ?" is never a green tick (⚠️ "Differs, but
  check first", the finding said first). A finding about the whole
  run (``conditions`` None) or about the light or the repeats (``RUN_WIDE``, whichever conditions
  it names) is common and is only listed. "The data" is never "Clean" with anything to solve
  first (owner, 26 December 2026: it was green beside "Solve first" for a finding about the
  whole run).
- **A single condition.** The box then speaks of the numbers, not of a comparison.

No test, number or other marker changes.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

from .._style import Status, wrap
from .._wording import count
from ._html_render import CHECK_FIRST, chip
from ._sampling_unit import UNIT_KEY, no_field

if TYPE_CHECKING:
    from ._results import Report

TITLE = "Before you compare"
# With a single condition there is nothing to compare (owner, 26 December 2026).
TITLE_ALONE = "Before you read the results"
OUTLINES = (
    "Only these signs of wrong outlines were looked for: open some images with their outlines to "
    "see whether they fit."
)
RUN_WIDE = frozenset({"uneven_light", "repeat_intensity_shift"})


@dataclass(frozen=True)
class Findings:
    """preprocessing's findings: each one's title with the conditions it concerns (none: it is
    only listed), the texts on what was not ``unchecked``, and the ``page`` that says more
    (None when the feature output does not name its preprocessing run); ``unknown``: why they
    are not known, when no file could be read; ``compared``: whether the report holds several
    conditions."""

    listed: tuple[tuple[str, frozenset[str]], ...]
    unchecked: tuple[str, ...]
    page: str | None = None
    unknown: str | None = None
    compared: bool = True

    def about(self, conditions: Sequence[object]) -> list[str]:
        """The titles of the findings that name one of ``conditions``."""
        names = {str(c) for c in conditions}
        return [title for title, concerned in self.listed if concerned & names]


NOT_KNOWN = "what preprocessing found is not known"
NOT_PASSED_ON = Findings((), (), unknown="no report_findings.json was read with the measurements")


def not_known_note(findings: Findings | None) -> str:
    """The line of "The data" when preprocessing's findings are not known, else empty."""
    if findings is None or findings.unknown is None:
        return ""
    said = f"{NOT_KNOWN[:1].upper()}{NOT_KNOWN[1:]}: {findings.unknown}, so its warnings"
    return f'<p class="note">{html.escape(said)} cannot be shown here.</p>'


def findings_of(found: Any, run_folder: str | None) -> Findings:
    """What preprocessing's ``ReportFindings`` say, for the box, with the page of ``run_folder``."""
    listed = tuple(
        (f.title, frozenset(() if f.code in RUN_WIDE else f.conditions or ()))
        for f in found.findings
    )
    page = None if run_folder is None else f"{PurePath(run_folder).name}/report.html"
    return Findings(listed, found.not_checked, page)


def _lines(findings: Findings) -> tuple[str, list[str], list[str]]:
    """The box in words: its opening, the findings' titles, and the closing lines."""
    n = len(findings.listed)
    if n:
        each = "It" if n == 1 else "Each"
        opening = (
            f"Preprocessing found {count(n, 'thing')} to solve before the conditions are "
            f"compared. {each} can look like a difference between conditions, or hide one:"
            if findings.compared
            else f"Preprocessing found {count(n, 'thing')} to solve first. {each} can change the "
            "numbers below:"
        )
    else:
        opening = (
            "Preprocessing found nothing to solve first in what it checked. This does not say "
            "that nothing is wrong:"
        )
    closing = _unchecked(findings)
    if n and findings.page is not None:
        what = "What to do" if n == 1 else "What to do for each"
        closing.append(f"{what} is on preprocessing's page: {findings.page}")
    return opening, [title for title, _ in findings.listed], closing


def _unchecked(findings: Findings) -> list[str]:
    """What preprocessing did not look at. A finding about the outlines rests on signs in the
    numbers (cells without an outline, an outline that misses the signal): the sentence that the
    outlines were not looked at would deny it, so it says what is left to do instead."""
    if not any("outline" in title.lower() for title, _ in findings.listed):
        return list(findings.unchecked)
    return [OUTLINES if "outline" in line.lower() else line for line in findings.unchecked]


def _title(findings: Findings) -> str:
    return TITLE if findings.compared else TITLE_ALONE


def _nothing(findings: Findings | None) -> bool:
    return findings is None or not (findings.listed or findings.unchecked)


def findings_text(findings: Findings | None) -> list[str]:
    """The box for the text reports, as their first paragraph (none without findings)."""
    if findings is None or _nothing(findings):
        return []
    opening, titles, closing = _lines(findings)
    marker = f"{Status.CAUTION.marker} " if titles else ""
    rows = [f"{marker}{_title(findings)}", wrap(opening, "  ")]
    rows += [wrap(f"- {title}", "  ", hang=4) for title in titles]
    return ["\n".join([*rows, *(wrap(line, "  ") for line in closing)])]


def findings_card(findings: Findings | None) -> list[str]:
    """The box as the page's first card (none without findings)."""
    if findings is None or _nothing(findings):
        return []
    opening, titles, closing = _lines(findings)
    mark = f"{chip(Status.CAUTION, word='Solve first')} " if titles else ""
    rows = "".join(f"<li>{html.escape(title)}</li>" for title in titles)
    body = f"<p>{html.escape(opening)}</p>" + (f"<ul>{rows}</ul>" if rows else "")
    body += "".join(f"<p>{html.escape(line)}</p>" for line in closing)
    return [
        '<section class="card" id="before-compare">'
        + f"<h2>{mark}{_title(findings)}</h2>{body}</section>"
    ]


def _compared(results: Mapping[str, Any]) -> list[object]:
    """The conditions compared, controls included; without a comparison, those of the tables."""
    contrast, overview = results.get("contrast"), results.get("overview")
    if contrast is not None and len(contrast.table):
        table = contrast.table
        return [*table["condition"].unique(), *table["control_condition"].unique()]
    column = None if overview is None else overview.settings["condition_col"]
    return [] if column is None else list(overview.layout[column].unique())


def with_findings(result: Report, findings: Findings | None) -> Report:
    """``result`` holding ``findings`` for the page (``results["findings"]``), with no green
    answer on the data or on the conditions when one concerns a condition compared (see the
    module); findings not known are said in the answer on the data, whose marker stays, but not of
    a table without fields (a blot): no image was measured. Unchanged without findings."""
    if findings is None:
        return result
    if findings.unknown is not None and no_field((result.settings or {}).get(UNIT_KEY)):
        return result
    conditions = _compared(result.results)
    findings = replace(findings, compared=len(conditions) > 1)
    result = replace(result, results={**result.results, "findings": findings})
    if findings.unknown is not None:
        headlines = dict(result.document.headlines)
        headlines["overview"] = "; ".join(p for p in (headlines.get("overview"), NOT_KNOWN) if p)
        return replace(result, document=replace(result.document, headlines=headlines))
    if not findings.listed:
        return result
    about = findings.about(conditions)
    document = result.document
    statuses, headlines = dict(document.statuses), dict(document.headlines)
    others = len(findings.listed) - 1
    if about and statuses.get("conditions") is Status.OK:
        more = f", and {others} more {'thing' if others == 1 else 'things'} to solve first"
        said = f"{about[0]}{more if others else ''} {CHECK_FIRST}: the difference may come from "
        said += "them" if others else "it"
        statuses["conditions"] = Status.CAUTION
        headlines["conditions"] = f"{said}. {headlines.get('conditions', '')}"
    if statuses.get("overview") is Status.OK:
        things = count(len(findings.listed), "thing")
        said = f"preprocessing: {things} to solve first{f' {CHECK_FIRST}' if about else ''}"
        statuses["overview"] = Status.CAUTION
        headlines["overview"] = "; ".join(p for p in (headlines.get("overview"), said) if p)
    return replace(result, document=replace(document, statuses=statuses, headlines=headlines))


__all__ = [
    "NOT_KNOWN",
    "NOT_PASSED_ON",
    "Findings",
    "findings_card",
    "findings_of",
    "findings_text",
    "not_known_note",
    "with_findings",
]
