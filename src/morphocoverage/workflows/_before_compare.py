"""What preprocessing asks to check before conditions are compared (private; owner, 25 to 28
December 2026): the card "Any issues with your images?" and the opening of the text report.

preprocessing writes the list "solve these first" of its report page as ``report_findings.json``
(its contract §9.5), and MorphoFeature passes the file on unchanged in the feature output. It is
read in one place (``_entry_export.read_findings``) with preprocessing's own ``parse_findings``:
no second format, and nothing is judged again. A feature table that lies in the output of the
program that measured it brings the file of that output (``_entry_input.table_findings``).

The card holds a row for every kind of finding, with where and what to do; the page's other notes,
which cannot look like a difference between conditions, are named in its Details and never counted.
Without the file, the card says how to run preprocessing. The answer is ``answers.images``'. No
test, number or marker changes. Pixel sizes that differ or are missing are said again beside the
numbers they enter (``size_note``).
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import PurePath
from typing import Any, NamedTuple

from .._style import CAUTION, wrap
from .._wording import count, listing
from ._sampling_unit import UNIT_KEY, no_field
from .answers.images import TEXT, answer
from .answers.words import Words

OUTLINES = TEXT.said["outlines"]
SIZE_CODES = ("different_pixel_sizes", "missing_pixel_size")
RUN_WIDE = frozenset({"uneven_light", "repeat_intensity_shift"})


class Listed(NamedTuple):
    """One finding: its ``title``, its ``code``, ``where`` it is (conditions, masks and channels
    in words) and its ``images``."""

    title: str
    code: str = ""
    where: str = ""
    images: tuple[str, ...] = ()


@dataclass(frozen=True)
class Findings:
    """preprocessing's findings to solve first (``listed``), its other findings and notes
    (``others``), its texts on what it did not check (``unchecked``)
    and the ``page`` that says more (None when the feature output does not name its
    preprocessing run); ``unknown``: why they are not known, when no file could be read."""

    listed: tuple[Listed, ...]
    unchecked: tuple[str, ...]
    page: str | None = None
    unknown: str | None = None
    others: tuple[Listed, ...] = ()

    @property
    def lost(self) -> tuple[str, ...]:
        """The warning that a list of findings was made and cannot be used (empty otherwise): the
        one sentence of the page, the text reports and the terminal."""
        return () if self.unknown in (None, TEXT.said["no file"]) else (TEXT.said["lost"],)

    def images(self) -> list[str]:
        """The names of the images that the findings name, without folder and ending."""
        paths = [image for found in self.listed for image in found.images]
        return list(dict.fromkeys(PurePath(path).stem for path in paths))


NOT_PASSED_ON = Findings((), (), unknown=TEXT.said["no file"])


def parsed_findings(data: bytes, run_folder: str | None) -> Findings:
    """The findings in a ``report_findings.json``; one of another version is not known, with why."""
    from morphobricks_preprocessing import parse_findings

    try:
        _, found = parse_findings(data)
    except ValueError as error:  # fallback: said as not known
        return Findings((), (), unknown=TEXT.said["not read"].format(why=error))
    return findings_of(found, run_folder)


def findings_of(found: Any, run_folder: str | None) -> Findings:
    """What preprocessing's ``ReportFindings`` say, for the box, with the page of ``run_folder``."""
    listed, others = (
        tuple(
            Listed(
                f.title,
                f.code,
                _where(f.conditions or (), (*f.masks, *f.channels)),
                tuple(f.images),
            )
            for f in held
        )
        for held in (found.findings, found.others)
    )
    page = None if run_folder is None else f"{PurePath(run_folder).name}/report.html"
    return Findings(listed, found.not_checked, page, others=others)


def _where(conditions: Sequence[str], parts: Sequence[str]) -> str:
    """Where a finding is: ``drug (nuclei)``; empty when it names nothing."""
    named, held = listing(list(conditions), 6), listing(list(parts), 6)
    return f"{named} ({held})" if named and held else named or held


def unchecked_images(findings: Findings) -> list[str]:
    """What preprocessing did not look at. A finding about the outlines rests on signs in the
    numbers: the sentence that the outlines were not looked at would deny it, so it says what is
    left to do instead."""
    if not any("outline" in found.title.lower() for found in findings.listed):
        return list(findings.unchecked)
    return [OUTLINES if "outline" in line.lower() else line for line in findings.unchecked]


def findings_text(findings: Findings | None, words: Words) -> list[str]:
    """What preprocessing found, as the text report's first paragraph (none without its file), or
    the warning that its file cannot be used."""
    if findings is None or findings.unknown is not None:
        lost = () if findings is None else findings.lost
        return [f"{CAUTION} {TEXT.title}\n{wrap(said, '  ')}" for said in lost]
    rows, unchecked = finding_rows(findings, words), unchecked_images(findings)
    status, said = answer(words, len(rows), bool(unchecked))
    lines = [f"{status.marker} {TEXT.title}", wrap(said, "  ")]
    for what, where, todo in rows:
        lines.append(wrap(f"- {_with_place(what, where)}. {todo}", "  ", hang=4))
    lines += [wrap(line, "  ") for line in unchecked]
    if notes := other_notes(findings, words):
        lines.append(f"  {TEXT.said['notes']}:")
        lines += [wrap(f"- {note}", "  ", hang=4) for note in notes]
    return ["\n".join(lines)]


def other_notes(findings: Findings, words: Words) -> list[str]:
    """The other notes of preprocessing's page, a line each: named, never counted."""
    rows = finding_rows(replace(findings, listed=findings.others), words)
    return [_with_place(what, where) for what, where, _ in rows]


def _with_place(what: str, where: Sequence[str]) -> str:
    """What was found, and where when it is known."""
    return f"{what} ({'; '.join(where)})" if where else what


# A unit that a pixel size enters: ``um``, ``um^2``, ``px^2``, ``1/um``.
_SIZE_UNIT = re.compile(r"\b(um|px)\b")


def size_note(findings: Findings | None, setup: Any, feature: Any = None) -> str:
    """The warning beside the numbers that a pixel size enters (owner, 30 December 2026), when
    preprocessing found pixel sizes that differ or are missing: of one ``feature``, or of all of
    them, named by their units. Without units, only the one for all, which names none."""
    codes = dict.fromkeys(f.code for f in getattr(findings, "listed", ()))
    found = [TEXT.sizes[code] for code in SIZE_CODES if code in codes]
    units = setup.units or {}
    names = [c for c in setup.columns if _SIZE_UNIT.search(units.get(c, ""))]
    if feature is not None:
        names = [name for name in names if name == feature]
    elif not units:
        names = [TEXT.sizes["unnamed"]]
    if not (found and names):
        return ""
    said = TEXT.sizes["note"].format(
        names=listing(names, 6), found=" ".join(found), title=TEXT.title
    )
    return f'<p class="note">{CAUTION} {html.escape(said)}</p>'


IMAGES_SHOWN = 6


def finding_rows(findings: Findings, words: Words) -> list[tuple[str, list[str], str]]:
    """The findings as the card's rows (what may be wrong, where, what to do), those of one code
    in one row."""
    by_code: dict[str, list[Listed]] = {}
    for found in findings.listed:
        known = found.code in TEXT.problems
        by_code.setdefault(found.code if known else found.title, []).append(found)
    rows = []
    for code, held in by_code.items():
        images = {image for found in held for image in found.images}
        todo = TEXT.said["see" if not images else "open" if len(images) > 1 else "open one"]
        what, todo = TEXT.problems.get(code, (held[0].title, todo))
        said = [_place(found) for found in held]
        if code not in TEXT.problems:
            said = [_place(found) if found.images else found.where for found in held]
        what = words(what) if code in TEXT.problems else what
        rows.append((what, list(dict.fromkeys(s for s in said if s)), todo))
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


def with_findings(result: Any, findings: Findings | None) -> Any:
    """The report ``result`` holding ``findings`` (``results["findings"]``); unchanged without
    them, or when they are not known of a table without fields (a blot): no image was measured."""
    known = findings is not None and findings.unknown is None
    if findings is None or (not known and no_field((result.settings or {}).get(UNIT_KEY))):
        return result
    return replace(result, results={**result.results, "findings": findings})


__all__ = [
    "NOT_PASSED_ON",
    "Findings",
    "Listed",
    "finding_rows",
    "findings_of",
    "findings_text",
    "other_notes",
    "parsed_findings",
    "size_note",
    "unchecked_images",
    "with_findings",
]
