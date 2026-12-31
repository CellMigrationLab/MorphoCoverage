"""The HTML report's pieces (private; ``html_report``): the page's style and script, the
report's plain text as HTML, and the status chips.

The text of every answer is the same as ``Report.summary``: ``text_html`` turns its lines
into paragraphs (a wrapped sentence joined again), status lines (the marker as a chip with
its word), list items, muted assumptions and tables (lines whose columns are aligned by two
or more spaces become a sortable table). Nothing is reworded.
"""

from __future__ import annotations

import html
import re

from .._statistics_roles import said_of_individuals
from .._style import MARKER_LINE, MARKERS, Status, indent_width, without_provenance
from ..glossary import (
    PHRASES,
    Term,
    glossary_terms,
    of_whole_wells,
    slug,
    without_its_field,
)
from .answers.words import Words

STATUS_WORDS = {
    Status.OK: ("ok", "Answered"),
    Status.CAUTION: ("caution", "Caution"),
    Status.PROBLEM: ("problem", "Check the data first"),
    Status.NOT_ASSESSED: ("na", "Not assessed"),
}
_COLUMNS = re.compile(r"\S {2,}\S")
_SPLIT = re.compile(r" {2,}")
_NUMBER = re.compile(r"^[−+-]?[<>≤≥]?\d[\d.,]*%?$")


def breakable(text: str) -> str:
    """``text`` as HTML in which a long name can break after a ``_``, not inside a word."""
    return re.sub(r"(_+)(?=[^_])", r"\1<wbr>", html.escape(text))


def in_units(text: str, units: str, one: str) -> str:
    """``text``, written of cells, in the words of the report's observations (``units``,
    ``one``: ``patches``, ``patch``), capitals kept; "cell-level" names the test for them
    (``patch-level``), and patches and tiles are not called individuals
    (``said_of_individuals``)."""

    text = without_its_field(text) if one in ("field", "well") else text
    text = of_whole_wells(text) if one == "well" else text

    def word(match: re.Match) -> str:
        found = match.group(0)
        written = units if found.lower() == "cells" else one
        return written[:1].upper() + written[1:] if found[:1].isupper() else written

    return said_of_individuals(re.sub(r"\b[Cc]ells?\b", word, text), units)


class Terms:
    """The glossary's phrases in the report's text, each linked to its entry with its meaning
    as a tooltip: only the first mention of a term in each section (``annotate``), never inside
    a link or a table, so the text stays readable."""

    def __init__(self) -> None:
        self.use(Words())

    def use(self, words: Words, unpaired: bool = False) -> None:
        """Link the phrases as the page writes them for its observations (``in_units``:
        "patch-level test" as well as "cell-level test"); ``unpaired``: the page's design is
        declared unpaired, so "reproducible" is defined by Welch's t-test."""
        units, one = words.many, words.one
        self.units, self.one = units, one
        self.glossary = glossary_terms(unpaired, words.fields)
        by_name = {term.name: term for term in self.glossary}
        self.lookup: dict[str, Term] = {}
        for name, phrases in ((n, p) for n, p in PHRASES.items() if n in by_name):
            for phrase in phrases:
                for written in {phrase, in_units(phrase, units, one)}:
                    self.lookup[html.escape(written).lower()] = by_name[name]
        alternatives = sorted(self.lookup, key=len, reverse=True)
        self.pattern = re.compile(
            r"(?<![\w-])(" + "|".join(re.escape(a) for a in alternatives) + r")(?![\w-])",
            re.IGNORECASE,
        )

    def words(self, text: str) -> str:
        """``text``, written of cells, in the words of the page's observations."""
        return in_units(text, self.units, self.one)

    def _link(self, match: re.Match, seen: set[str]) -> str:
        term = self.lookup[match.group(1).lower()]
        if term.name in seen:
            return match.group(0)
        seen.add(term.name)
        return (
            f'<a class="term" href="#{slug(term)}">{match.group(0)}'
            f'<span class="tip" role="tooltip">'
            f"{html.escape(in_units(term.meaning, self.units, self.one))}</span></a>"
        )

    def annotate(self, markup: str) -> str:
        """``markup`` with the first mention of each term linked (its text, not its tags)."""
        seen: set[str] = set()
        out, in_link, in_table, in_paper = [], 0, 0, False
        for piece in re.split(r"(<[^>]+>)", markup):
            if piece.startswith("<"):
                if re.match(r"<a[\s>]", piece):
                    in_link += 1
                elif piece.startswith("</a"):
                    in_link = max(0, in_link - 1)
                elif re.match(r"<(table|pre|select|svg|button)[\s>]", piece):
                    in_table += 1
                elif re.match(r"</(table|pre|select|svg|button)>", piece):
                    in_table = max(0, in_table - 1)
                in_paper = piece == PAPER or (in_paper and piece != "</p>")
                out.append(piece)
            # A table scrolls sideways, which would clip a tooltip, and a figure has no room for
            # one: their words are explained around them. Code, options and tabs are not linked, nor
            # the text for a figure legend, which is copied.
            elif in_link or in_table or in_paper or not piece.strip():
                out.append(piece)
            else:
                out.append(self.pattern.sub(lambda m: self._link(m, seen), piece))
        return "".join(out)


# The paragraph of a text for a figure legend.
PAPER = '<p class="paper">'
_TEXT_NODE = re.compile(r">([^<]+)<")


_SCRIPT = re.compile(r"(<script\b.*?</script>)", re.DOTALL)


# The screen on every observation: the text report names it for the observations
# ("patch-level screen", the discovery table's "p patch level"); the page's own labels that
# are written of cells (the glossary, the tab "Cell-level screen") are named here for them
# too (owner, 2026-10-02, "cells could be the default"). A unit's own word never matches, so
# nothing is converted twice.
_SCREEN = re.compile(r"\b([Cc])ell([- ])level\b")


def screen_named(markup: str, one: str = "cell") -> str:
    """``markup`` with the cell-level screen named for the report's observations (``one``);
    its scripts (the figures' data) left as they are."""

    def screen(match: re.Match) -> str:
        word = one.capitalize() if match.group(1) == "C" else one
        return f"{word}{match.group(2)}level"

    def fix(match: re.Match) -> str:
        text = match.group(1)
        return f">{_SCREEN.sub(screen, text)}<"

    parts = _SCRIPT.split(markup)
    return "".join(
        part if part.startswith("<script") else _TEXT_NODE.sub(fix, part) for part in parts
    )


def chip(status: Status, word: str) -> str:
    """The badge of an answer: its colour, its icon and its ``word`` (never colour alone)."""
    icon = f'<span aria-hidden="true">{status.marker}</span>'
    return f'<span class="chip {STATUS_WORDS[status][0]}">{icon} {word}</span>'


def _table(rows: list[str]) -> str:
    cells = [_SPLIT.split(row.strip()) for row in rows]
    width = len(cells[0])
    if width < 2 or any(len(row) != width for row in cells):
        return "<pre>" + html.escape("\n".join(r.strip() for r in rows)) + "</pre>"
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cells[0])
    body = []
    for row in cells[1:]:
        tds = "".join(
            f'<td class="{"num" if _NUMBER.match(c) else ""}">{html.escape(c)}</td>' for c in row
        )
        body.append(f"<tr>{tds}</tr>")
    return (
        '<div class="table-wrap"><table class="sortable"><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _paragraph(text: str, level: int) -> str:
    style = f' style="margin-left:{min(level, 4) * 1.1:.1f}em"' if level else ""
    marker = MARKER_LINE.match(text)
    if marker:
        status = MARKERS[marker.group(1)]
        kind, word = STATUS_WORDS[status]
        # Inline, the sentence says what the marker found; the icon keeps its word for readers
        # that cannot see it.
        icon = f'<span class="mark {kind}" role="img" aria-label="{word}">{status.marker}</span>'
        return f'<p class="status-line"{style}>{icon} {html.escape(marker.group(2))}</p>'
    if text.startswith("- "):
        return f'<p class="item"{style}>{html.escape(text[2:])}</p>'
    if text.startswith("Assumptions:"):
        body = html.escape(text[len("Assumptions:") :].strip())
        return f'<p class="assumptions"{style}><strong>Assumptions</strong> {body}</p>'
    return f"<p{style}>{html.escape(text)}</p>"


def _starts_own(lines: list[str], index: int, hang: int | None) -> bool:
    """Whether the line at ``index``, at the paragraph's continuation indent ``hang``, is
    rather an item of its own: the line after it hangs deeper, as its own continuation."""
    if hang is None or indent_width(lines[index]) != hang or index + 1 >= len(lines):
        return False
    after = lines[index + 1]
    return bool(after.strip()) and indent_width(after) > hang and not _COLUMNS.search(after.strip())


def text_html(text: str) -> str:
    """The report's text as HTML (see the module), without the rules' provenance, which only
    the full text report keeps (owner, 2026-10-06)."""
    lines = without_provenance(text).splitlines()
    out: list[str] = []
    i = 0
    base = min((indent_width(line) for line in lines if line.strip()), default=0)
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if _COLUMNS.search(line.strip()):
            block = _column_block(lines, i)
            if len(block) >= 2:
                out.append(_table(block))
                i += len(block)
                continue
        parts, i = _joined(lines, i)
        out.append(_paragraph(" ".join(parts), (indent_width(line) - base) // 2))
        i += 1
    return "\n".join(out)


def _column_block(lines: list[str], start: int) -> list[str]:
    """The line at ``start`` and the non-blank lines after it whose columns are aligned."""
    end = start + 1
    while end < len(lines) and lines[end].strip() and _COLUMNS.search(lines[end].strip()):
        end += 1
    return lines[start:end]


def _joined(lines: list[str], i: int) -> tuple[list[str], int]:
    """The paragraph starting at line ``i``: its stripped lines (a wrapped sentence's
    continuation lines with it) and the index of its last line."""
    first = indent_width(lines[i])
    parts = [lines[i].strip()]
    hang = None
    while _continues(lines, i + 1, first, hang):
        i += 1
        hang = indent_width(lines[i]) if hang is None else hang
        parts.append(lines[i].strip())
    return parts, i


def _continues(lines: list[str], index: int, first: int, hang: int | None) -> bool:
    """Whether the line at ``index`` continues the paragraph whose first line is indented by
    ``first``: deeper, and not a status line, an item, a table row or an item of its own."""
    if index >= len(lines):
        return False
    stripped = lines[index].strip()
    return (
        bool(stripped)
        and indent_width(lines[index]) > first
        and not MARKER_LINE.match(stripped)
        and not stripped.startswith("- ")
        and not _COLUMNS.search(stripped)
        and not _starts_own(lines, index, hang)
    )


def legend_line(symbol: str, text: str) -> str:
    """One line of a legend box: the ``symbol`` on the left, its ``text`` (markup) beside it."""
    return f'<p class="vl"><span class="vs">{symbol}</span> <span>{text}</span></p>'


def legend_box(*sections: tuple[str, str], more: str = "") -> str:
    """The legend of a figure or a table as a box, closed at first: for each of ``sections`` its
    question and its lines (``legend_line``), then ``more`` (markup)."""
    body = "".join(
        (f'<p class="vh"><strong>{question}</strong></p>' if question else "") + lines
        for question, lines in sections
    )
    return f'<details class="vignette"><summary>Legend</summary>{body}{more}</details>'
