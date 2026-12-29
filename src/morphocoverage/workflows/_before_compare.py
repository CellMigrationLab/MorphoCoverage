"""What preprocessing asks to check before conditions are compared (private; owner, 25 to 28
December 2026): the card "Any issues with your images?" and the opening of the text report.

preprocessing writes the list "solve these first" of its report page as ``report_findings.json``
(its contract §9.5), and MorphoFeature passes the file on unchanged in the feature output. It is
read in one place (``_entry_export.read_findings``) with preprocessing's own ``parse_findings``:
no second format, and nothing is judged again. A feature table that lies in the output of the
program that measured it brings the file of that output (``_entry_input.table_findings``).

The card holds a row for every kind of finding, with where and what to do; without the file, how
to run preprocessing. The answer is ``answers.images``'. No test, number or marker changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import PurePath
from typing import Any, NamedTuple

from .._style import wrap
from .._wording import count, listing
from ._sampling_unit import UNIT_KEY, no_field
from .answers.images import TEXT, answer
from .answers.words import Words

OUTLINES = (
    "Only these signs of wrong outlines were looked for: open some images with their outlines to "
    "see whether they fit."
)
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
    """preprocessing's findings (``listed``), its texts on what it did not check (``unchecked``)
    and the ``page`` that says more (None when the feature output does not name its
    preprocessing run); ``unknown``: why they are not known, when no file could be read."""

    listed: tuple[Listed, ...]
    unchecked: tuple[str, ...]
    page: str | None = None
    unknown: str | None = None

    def images(self) -> list[str]:
        """The names of the images that the findings name, without folder and ending."""
        paths = [image for found in self.listed for image in found.images]
        return list(dict.fromkeys(PurePath(path).stem for path in paths))


NOT_PASSED_ON = Findings((), (), unknown="no report_findings.json was read with the measurements")


def findings_of(found: Any, run_folder: str | None) -> Findings:
    """What preprocessing's ``ReportFindings`` say, for the box, with the page of ``run_folder``."""
    listed = tuple(
        Listed(
            f.title,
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


def unchecked_images(findings: Findings) -> list[str]:
    """What preprocessing did not look at. A finding about the outlines rests on signs in the
    numbers: the sentence that the outlines were not looked at would deny it, so it says what is
    left to do instead."""
    if not any("outline" in found.title.lower() for found in findings.listed):
        return list(findings.unchecked)
    return [OUTLINES if "outline" in line.lower() else line for line in findings.unchecked]


def findings_text(findings: Findings | None, words: Words) -> list[str]:
    """What preprocessing found, as the text report's first paragraph (none without its file)."""
    if findings is None or findings.unknown is not None:
        return []
    rows, unchecked = finding_rows(findings, words), unchecked_images(findings)
    status, said = answer(words, len(rows), bool(unchecked))
    lines = [f"{status.marker} {TEXT.title}", wrap(said, "  ")]
    for what, where, todo in rows:
        place = f" ({'; '.join(where)})" if where else ""
        lines.append(wrap(f"- {what}{place}. {todo}", "  ", hang=4))
    return ["\n".join([*lines, *(wrap(line, "  ") for line in unchecked)])]


# What each code of preprocessing (its contract) may mean and what to do, in the page's words; a
# code not listed is named by its own title.
_OUTLINE = "Open some images with their outlines. If outlines are wrong, repeat the segmentation."
_BRIGHTNESS = (
    "Check the staining and the exposure. Compare the conditions inside each repeat: choose "
    "“Normalised” in the figures."
)
_WRONG = {
    "outlines_missing": (
        "{Many} without an outline",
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
_OPEN = "Open these images and compare them with the others. The preprocessing report says more."
IMAGES_SHOWN = 6


def finding_rows(findings: Findings, words: Words) -> list[tuple[str, list[str], str]]:
    """The findings as the card's rows (what may be wrong, where, what to do), those of one code
    in one row."""
    by_code: dict[str, list[Listed]] = {}
    for found in findings.listed:
        known = found.code in _WRONG
        by_code.setdefault(found.code if known else found.title, []).append(found)
    rows = []
    for code, held in by_code.items():
        what, todo = _WRONG.get(code, (held[0].title, _OPEN if held[0].images else _SEE))
        said = [_place(found) for found in held]
        if code not in _WRONG:
            said = [_place(found) if found.images else found.where for found in held]
        what = words(what) if code in _WRONG else what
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
    "unchecked_images",
    "with_findings",
]
