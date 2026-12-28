"""The card "Check first": what preprocessing asks to solve before conditions are compared, and
what the checks of the tables found (private; owner, 25 and 27 December 2026).

preprocessing writes the list "solve these first" of its report page as ``report_findings.json``
(its contract §9.5), and MorphoFeature passes the file on unchanged in the feature output. It is
read in one place (``_entry_export.read_findings``) with preprocessing's own ``parse_findings``:
no second format, and nothing is judged again. A feature table that lies in the output of the
program that measured it brings the file of that output (``_entry_input.table_findings``). Without
the file, the card says that what preprocessing found is not known, unless the table has no
fields (a blot, any table of single values); nothing else changes.

- **The card** (``first_card``) holds what preprocessing found and nothing else: a row for every
  kind of finding, with where and what to do; without its results, how to run it (owner, 28
  December 2026). A table without fields of view has no such card. What the checks of the tables
  found opens the card on the measurements (``checked_tables``).
- **The text report** opens with the findings (``findings_text``), when there are any.
- **The answers.** A finding *concerns* the comparison when it names a condition that is compared,
  controls included. Then "Do the conditions differ?" is never a green tick (⚠️ "Differs, but
  check first", the finding said first). A finding about the whole
  run (``conditions`` None) or about the light or the repeats (``RUN_WIDE``, whichever conditions
  it names) is common and is only listed. The answer on the data is never a green tick with
  anything to solve first (owner, 26 December 2026).
- **A single condition.** The text then speaks of the numbers, not of a comparison.

No test, number or other marker changes.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, NamedTuple

from .._style import Status, wrap
from .._wording import count, listing
from ._html_render import CHECK_FIRST, frame, in_units
from ._sampling_unit import UNIT_KEY, no_field

if TYPE_CHECKING:
    from ._results import Report

TITLE = "Any issues with your images?"
OUTLINES = (
    "Only these signs of wrong outlines were looked for: open some images with their outlines to "
    "see whether they fit."
)
RUN_WIDE = frozenset({"uneven_light", "repeat_intensity_shift"})


class Listed(NamedTuple):
    """One finding: its ``title``, the conditions it is ``about`` (none: it is only listed), its
    ``code``, ``where`` it is (conditions, masks and channels in words) and its ``images``."""

    title: str
    about: frozenset[str]
    code: str = ""
    where: str = ""
    images: tuple[str, ...] = ()


@dataclass(frozen=True)
class Findings:
    """preprocessing's findings (``listed``), its texts on what it did not check (``unchecked``)
    and the ``page`` that says more (None when the feature output does not name its
    preprocessing run); ``unknown``: why they are not known, when no file could be read;
    ``compared``: whether the report holds several conditions."""

    listed: tuple[Listed, ...]
    unchecked: tuple[str, ...]
    page: str | None = None
    unknown: str | None = None
    compared: bool = True

    def about(self, conditions: Sequence[object]) -> list[str]:
        """The titles of the findings that name one of ``conditions``."""
        names = {str(c) for c in conditions}
        return [found.title for found in self.listed if found.about & names]

    def images(self) -> list[str]:
        """The names of the images that the findings name, without folder and ending."""
        paths = [image for found in self.listed for image in found.images]
        return list(dict.fromkeys(PurePath(path).stem for path in paths))


NOT_KNOWN = "what preprocessing found is not known"
NOT_PASSED_ON = Findings((), (), unknown="no report_findings.json was read with the measurements")


def findings_of(found: Any, run_folder: str | None) -> Findings:
    """What preprocessing's ``ReportFindings`` say, for the box, with the page of ``run_folder``."""
    listed = tuple(
        Listed(
            f.title,
            frozenset(() if f.code in RUN_WIDE else f.conditions or ()),
            f.code,
            _where(f.conditions or (), (*f.masks, *f.channels)),
            tuple(f.images),
        )
        for f in found.findings
    )
    page = None if run_folder is None else f"{PurePath(run_folder).name}/report.html"
    return Findings(listed, found.not_checked, page)


def _where(conditions: Sequence[str], parts: Sequence[str]) -> str:
    """Where a finding is: ``drug (nuclei)``; empty when it names nothing."""
    named, held = listing(list(conditions), 6), listing(list(parts), 6)
    return f"{named} ({held})" if named and held else named or held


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
    return opening, [title for title, *_ in findings.listed], closing


def _unchecked(findings: Findings) -> list[str]:
    """What preprocessing did not look at. A finding about the outlines rests on signs in the
    numbers (cells without an outline, an outline that misses the signal): the sentence that the
    outlines were not looked at would deny it, so it says what is left to do instead."""
    if not any("outline" in title.lower() for title, *_ in findings.listed):
        return list(findings.unchecked)
    return [OUTLINES if "outline" in line.lower() else line for line in findings.unchecked]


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


# What each code of preprocessing (its contract) may mean and what to do, in the page's words; a
# code not listed is named by its own title.
_OUTLINE = "Open some images with their outlines. If outlines are wrong, repeat the segmentation."
_BRIGHTNESS = (
    "Check the staining and the exposure. Compare the conditions inside each repeat: choose "
    "“Normalised” in the figures."
)
_WRONG = {
    "outlines_missing": (
        "Cells without an outline",
        (
            "Open some images with their outlines. If many outlines are missing, repeat the "
            "segmentation."
        ),
    ),
    "mask_without_outline": ("Images without any outline", _OUTLINE),
    "outlines_may_not_match": (
        "Outlines that do not match the image",
        (
            "Open the image with its outlines. If they are wrong, use the right outline "
            "file or repeat the segmentation."
        ),
    ),
    "uneven_light": (
        "Uneven light or a fixed shadow: some parts of the image are darker",
        (
            "Look at the pattern in the preprocessing report. If it comes from the light, "
            "correct it before you measure brightness (flat-field correction)."
        ),
    ),
    "repeat_intensity_shift": ("Brightness differs between repeats", _BRIGHTNESS),
    "different_sizes": (
        "The images do not all have the same size",
        "Check that every image was taken with the same settings.",
    ),
    "different_pixel_sizes": (
        "The images do not all have the same pixel size",
        "Check the magnification. Sizes in pixels cannot be compared between these images.",
    ),
    "missing_pixel_size": (
        "Images without a pixel size",
        "Give the pixel size to preprocessing. Without it, sizes stay in pixels.",
    ),
    "same_image_twice": (
        "The same image is there twice",
        "Keep one copy, then measure again. A copy counts as a second field.",
    ),
}
_SEE = "The preprocessing report says what to do."
IMAGES_SHOWN = 6


def _rows(findings: Findings, units: str, one: str) -> list[tuple[str, str, str]]:
    """The findings as the card's rows (what may be wrong, where, what to do), those of one code
    in one row."""
    by_code: dict[str, list[Listed]] = {}
    for found in findings.listed:
        known = found.code in _WRONG
        by_code.setdefault(found.code if known else found.title, []).append(found)
    rows = []
    for code, held in by_code.items():
        what, todo = _WRONG.get(code, (held[0].title, _SEE))
        said = [_place(found) for found in held]
        if code not in _WRONG:
            said = [_place(found) if found.images else found.where for found in held]
        where = "<br>".join(html.escape(s) for s in dict.fromkeys(s for s in said if s))
        rows.append((html.escape(in_units(what, units, one)), where or "–", html.escape(todo)))
    return rows


def _place(found: Listed) -> str:
    """Where one finding is: its images when it names some, its place, else its own title (a
    finding on the light or the repeats says there which)."""
    if found.images:
        names = [PurePath(path).name for path in found.images]
        first = (
            f"{count(len(names), 'image')}. Open these first: " if len(names) > IMAGES_SHOWN else ""
        )
        return f"{first}{', '.join(names[:IMAGES_SHOWN])}"
    return found.title if found.code in RUN_WIDE or not found.where else found.where


def _said_first(findings: Findings, found: int) -> str:
    """The card's answer: how many things to check are ``found`` and what they can do."""
    if not found:
        return "Preprocessing found nothing to check in the images and their outlines."
    each = "It" if found == 1 else "Each problem"
    effect = (
        "can create a false difference between conditions, or hide a real one."
        if findings.compared
        else "can change the numbers below."
    )
    return f"<strong>Please check {count(found, 'thing')}.</strong> {each} {effect}"


_RUN_IT = (
    "Run morphobricks-preprocessing on the images before you measure them. It checks focus, light, "
    "empty images and outlines:",
    "morphobricks-preprocessing run EXPERIMENT --output OUTPUT",
    "EXPERIMENT is the folder of your images, OUTPUT a new folder. Then measure the images of "
    "OUTPUT and run this report again: it finds the results of preprocessing by itself.",
    "https://github.com/CellMigrationLab/morphobricks-preprocessing",
)


def _run_it() -> str:
    """How to run preprocessing, for the Details of a card without its results."""
    why, command, then, link = (html.escape(part) for part in _RUN_IT)
    return (
        f"<h3>How to check the images</h3><p>{why}</p><pre>{command}</pre><p>{then}</p>"
        f'<p><a href="{link}">Guide of morphobricks-preprocessing</a></p>'
    )


def first_card(
    findings: Findings | None, units: str, one: str, assumes: str
) -> tuple[Status, str, int]:
    """The card on the images: its status, its body and how many things to check it lists,
    from what preprocessing found and nothing else (owner, 28 December 2026)."""
    if findings is None or findings.unknown is not None:
        said = (
            "<strong>Not known.</strong> Preprocessing checks the images and their outlines. Its "
            "results were not found. Run it first: see Details."
        )
        return Status.NOT_ASSESSED, frame(said, "", "", _run_it()), 0
    rows = _rows(findings, units, one)
    view = _table(rows) if rows else ""
    if rows and findings.page is not None:
        view += (
            "<p>The images and their outlines are in the preprocessing report: "
            f"{html.escape(findings.page)}</p>"
        )
    details = _not_checked(_unchecked(findings))
    body = frame(_said_first(findings, len(rows)), view, assumes, details)
    return Status.CAUTION if rows else Status.OK, body, len(rows)


def checked_tables(checks: Checks) -> tuple[str, str, str]:
    """What the checks of the tables found, for the card on the measurements: the answer, the
    table of what to check, and what was not checked (Details)."""
    rows = [(html.escape(what), html.escape(said), _todo(said)) for what, said in checks.problems]
    said = f"<strong>Please check {count(len(rows), 'thing')} in the tables.</strong>"
    fine = f"Also checked: {html.escape(listing(checks.fine, 6))}. No problem found."
    view = (_table(rows) if rows else "") + (f"<p>{fine}</p>" if checks.fine else "")
    return said if rows else "", view, _not_checked(checks.unchecked)


def _not_checked(unchecked: Sequence[str]) -> str:
    """What was not checked, and why, for the Details of a card."""
    details = "".join(f"<p>{html.escape(line)}</p>" for line in unchecked)
    return f"<h3>What was not checked</h3>{details}" if details else ""


_EMPTY = "Normal if nothing was there. If not, check the images and their outlines."
_UNPAIRED = "Image the control in every repeat."
_TABLES = "Look at the table. Correct it and run the report again if this is an error."


def _todo(said: str) -> str:
    """What to do about one warning of the tables, by its words."""
    if "hold no obs" in said:
        return _EMPTY
    return _UNPAIRED if "pairs nothing" in said else _TABLES


def _table(rows: Sequence[tuple[str, str, str]]) -> str:
    body = "".join(f"<tr>{''.join(f'<td>{cell}</td>' for cell in row)}</tr>" for row in rows)
    return (
        '<div class="table-wrap"><table class="findings"><thead><tr><th>What may be wrong</th>'
        f"<th>Where</th><th>What to do</th></tr></thead><tbody>{body}</tbody></table></div>"
    )


class Checks(NamedTuple):
    """What the checks of the tables found (``_html_cards.table_checks``): ``problems`` (what,
    where), what is ``fine`` and what was ``unchecked``, in words."""

    problems: tuple[tuple[str, str], ...] = ()
    fine: tuple[str, ...] = ()
    unchecked: tuple[str, ...] = ()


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
    "Checks",
    "Findings",
    "Listed",
    "checked_tables",
    "findings_of",
    "findings_text",
    "first_card",
    "with_findings",
]
