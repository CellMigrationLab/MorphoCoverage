"""One card of the page and the words of this page (private; ``html_report``).

A page speaks of its own observations (tracks, patches, lanes): ``use_words`` sets its words and
its glossary once, before the first card; every card then says its texts through ``say``.
"""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any

from .._style import Status
from .._unpaired import UNPAIRED
from .._unpaired_declared import declared_unpaired
from .._wording import unpaired_code
from ._html_render import Terms, chip, text_html
from ._html_sections import page_titles
from .answers.sections import SECTIONS
from .answers.words import Words

if TYPE_CHECKING:
    from .retrospective import Report

TERMS = Terms()


class _Page:
    """The words of the page being written (``use_words``)."""

    words = Words()


def use_words(result: Report) -> Words:
    """Set, and return, this page's words for its observations."""
    settings = result.settings or {}
    words = _Page.words = result.said.words
    TERMS.use(words, declared_unpaired(unpaired_code(settings)))
    return words


def say(text: str, **values: Any) -> str:
    """``text`` in the words of this page, as markup."""
    return html.escape(_Page.words(text, **values))


def title_of(key: str) -> str:
    """The question of section ``key``, in the words of this page."""
    return _Page.words(SECTIONS[key].title)


def text_markup(text: str) -> str:
    """The report's text as HTML, under this page's titles, its terms linked."""
    return TERMS.annotate(page_titles(text_html(text), _Page.words))


def without_code(page: str) -> str:
    """The ``page`` without the code of tables that pair nothing: the text report and the CSV
    files have it."""
    page = page.replace(f"({UNPAIRED}, ", "(").replace(f" ({UNPAIRED})", "")
    return page.replace(f", {UNPAIRED}", "")


def general(text: str) -> str:
    """What a figure or a table shows and how to read it."""
    return f'<p class="general">{TERMS.annotate(say(text))}</p>'


def uses(text: str) -> str:
    """Which kinds of feature tables a section reads; empty without a text."""
    return f'<p class="uses">{html.escape(text)}</p>' if text else ""


def part(
    title: str,
    answer: str = "",
    view: str = "",
    details: str = "",
    *,
    about: str = "",
    level: int = 3,
    read: str = "",
) -> str:
    """One question inside a card, with its own Details: what the figure shows (``about``), then
    the ``answer`` directly above it (``view``, markup), and the tables it ``read``; empty without
    either."""
    if not answer and not view:
        return ""
    parts = [
        f'<div class="part"><h{level}>{say(title)}</h{level}>',
        uses(read),
        general(about) if about and view else "",
        f'<p class="answer">{TERMS.annotate(html.escape(answer))}</p>' if answer else "",
        view,
        f"<details><summary>Details</summary>{details}</details>" if details.strip() else "",
    ]
    return "".join([*parts, "</div>"])


def card(
    key: str,
    answer: str = "",
    view: str = "",
    details: str = "",
    *,
    status: Status | None = None,
    assumes: str | None = None,
    about: str = "",
    badge: str = "",
    read: str = "",
) -> str:
    """The card of a section, the same for every one: its badge (``badge``: in other words) and its
    question, the ``answer`` (text), the general text (``about`` in its place, when these data need
    another), what shows the answer (``view``, markup), what it assumes and the rest folded
    (``details``, markup); ``read``: the tables it reads."""
    section = SECTIONS[key]
    said = badge or section.badges.get(status) if status else ""
    badge = f"{chip(status, said)} " if status and said else ""
    parts = [
        f'<section class="card" id="{key}"><h2>{badge}{html.escape(title_of(key))}</h2>',
        uses(read),
        f'<p class="answer">{TERMS.annotate(html.escape(answer))}</p>' if answer else "",
        general(about or section.general) if about or section.general else "",
        view,
    ]
    if assumed := section.assumes if assumes is None else assumes:
        parts.append(f'<p class="assumes"><strong>This assumes:</strong> {say(assumed)}</p>')
    if details.strip():
        parts.append(f"<details><summary>Details</summary>{details}</details>")
    return "".join([*parts, "</section>"])
