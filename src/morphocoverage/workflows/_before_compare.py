"""The box "Before you compare": what preprocessing asks to solve before conditions are compared
(private; owner, 25 December 2026).

preprocessing writes the list "solve these first" of its report page as ``report_findings.json``
(its contract §9.5), and MorphoFeature passes the file on unchanged in the feature output. It is
read here only, with preprocessing's own ``parse_findings``: no second format, and nothing is
judged again. A feature output without the file, and a feature table, give the report as before.

- **The box** lists every finding by its title, what preprocessing did not check in its own
  words, and where to read what to do. An empty list is never shown as "nothing is wrong".
- **The answers.** A finding *concerns* the comparison when it names a condition that is compared,
  controls included. Then "Do the conditions differ?" is never a green tick (⚠️ "Differs, but
  check first", the finding said first), and "The data" never "Clean". A finding about the whole
  run (``conditions`` None) or about the light or the repeats (``RUN_WIDE``, whichever conditions
  it names) is common and is only listed.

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
from ._entry_export import FINDINGS_FILE, FeatureOutput, verified_read
from ._html_render import CHECK_FIRST, chip

if TYPE_CHECKING:
    from ._results import Report

TITLE = "Before you compare"
RUN_WIDE = frozenset({"uneven_light", "repeat_intensity_shift"})


@dataclass(frozen=True)
class Findings:
    """preprocessing's findings: each one's title with the conditions it concerns (none: it is
    only listed), the texts on what was not ``unchecked``, and the ``page`` that says more
    (None when the feature output does not name its preprocessing run)."""

    listed: tuple[tuple[str, frozenset[str]], ...]
    unchecked: tuple[str, ...]
    page: str | None = None

    def about(self, conditions: Sequence[object]) -> list[str]:
        """The titles of the findings that name one of ``conditions``."""
        names = {str(c) for c in conditions}
        return [title for title, concerned in self.listed if concerned & names]


def read_findings(output: FeatureOutput) -> tuple[Findings | None, dict[str, str]]:
    """The findings a feature output passes on, and the digest of the file read, by its name
    (nothing when its record lists no such file). A file that is not the one recorded, or not as
    preprocessing writes it, is refused as every file of the output is (``verified_read``)."""
    if FINDINGS_FILE not in output.digests:
        return None, {}
    from morphobricks_preprocessing.report_findings import parse_findings

    path, what = output.path / FINDINGS_FILE, "findings of preprocessing"
    (_, found), digest = verified_read(output, path, what, lambda h: parse_findings(h.read()))
    listed = tuple(
        (f.title, frozenset(() if f.code in RUN_WIDE else f.conditions or ()))
        for f in found.findings
    )
    folder = output.producer.run_folder
    page = None if folder is None else f"{PurePath(folder).name}/report.html"
    return Findings(listed, found.not_checked, page), {FINDINGS_FILE: digest}


def _lines(findings: Findings) -> tuple[str, list[str], list[str]]:
    """The box in words: its opening, the findings' titles, and the closing lines."""
    n = len(findings.listed)
    if n:
        each = "It" if n == 1 else "Each"
        opening = (
            f"Preprocessing found {count(n, 'thing')} to solve before the conditions are "
            f"compared. {each} can look like a difference between conditions, or hide one:"
        )
    else:
        opening = (
            "Preprocessing found nothing to solve first in what it checked. This does not say "
            "that nothing is wrong:"
        )
    closing = list(findings.unchecked)
    if n and findings.page is not None:
        what = "What to do" if n == 1 else "What to do for each"
        closing.append(f"{what} is on preprocessing's page: {findings.page}")
    return opening, [title for title, _ in findings.listed], closing


def _nothing(findings: Findings | None) -> bool:
    return findings is None or not (findings.listed or findings.unchecked)


def findings_text(findings: Findings | None) -> list[str]:
    """The box for the text reports, as their first paragraph (none without findings)."""
    if findings is None or _nothing(findings):
        return []
    opening, titles, closing = _lines(findings)
    marker = f"{Status.CAUTION.marker} " if titles else ""
    rows = [f"{marker}{TITLE}", wrap(opening, "  ")]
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
    return [f'<section class="card" id="before-compare"><h2>{mark}{TITLE}</h2>{body}</section>']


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
    module); unchanged without findings."""
    if findings is None:
        return result
    result = replace(result, results={**result.results, "findings": findings})
    about = findings.about(_compared(result.results))
    if not about:
        return result
    document = result.document
    statuses, headlines = dict(document.statuses), dict(document.headlines)
    others = len(findings.listed) - 1
    if statuses.get("conditions") is Status.OK:
        more = f", and {others} more {'thing' if others == 1 else 'things'} to solve first"
        said = f"{about[0]}{more if others else ''} {CHECK_FIRST}: the difference may come from "
        said += "them" if others else "it"
        statuses["conditions"] = Status.CAUTION
        headlines["conditions"] = f"{said}. {headlines.get('conditions', '')}"
    if statuses.get("overview") is Status.OK:
        things = count(len(findings.listed), "thing")
        said = f"preprocessing: {things} to solve first {CHECK_FIRST}"
        statuses["overview"] = Status.CAUTION
        headlines["overview"] = "; ".join(p for p in (headlines.get("overview"), said) if p)
    return replace(result, document=replace(document, statuses=statuses, headlines=headlines))


__all__ = ["Findings", "findings_card", "findings_text", "read_findings", "with_findings"]
