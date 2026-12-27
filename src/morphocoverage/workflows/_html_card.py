"""One card of the page and the words of this page (private; ``html_report``).

A page speaks of its own observations (tracks, patches, lanes) and its own number of repeats:
``use_words`` sets its titles, "?" help, assumptions, chip words and terms once, before the first
card; every card then reads them here.
"""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING, Any

from .._unpaired_declared import declared_unpaired
from .._wording import unpaired_code
from ._html_cards import chip_words, help_icon
from ._html_enough import repeats_seen
from ._html_fields import NEW_STATES, NEW_STATES_HELP, NEW_STATES_TITLE
from ._html_render import Terms, chip, frame, in_units, text_html
from ._html_sections import assumes_for, intros_for, page_titles, titles_for
from ._sampling_unit import UNIT_KEY, no_field

if TYPE_CHECKING:
    from .retrospective import Report

TERMS = Terms()
# The titles, "?" help and "This assumes" of this page, the chip words the results decide
# (``chip_words``) and the words for its observations, set per page (``use_words``).
TITLES: dict[str, str] = {}
INTROS: dict[str, str] = {}
ASSUMES: dict[str, str] = {}
WORDS: dict[str, str] = {}
UNITS: dict[str, Any] = {"words": "cells", "one": "cell", "in_fields": True}


def own_titles(markup: str) -> str:
    """``page_titles`` in this page's words for its observations."""
    return page_titles(markup, UNITS["words"], UNITS["one"], UNITS["in_fields"])


def text_markup(text: str) -> str:
    """The report's text as HTML, under this page's titles, its terms linked."""
    return TERMS.annotate(own_titles(text_html(text)))


def card(key: str, body: str, chip_html: str = "") -> str:
    """A section: its chip, its title with its "?" help, and its body."""
    return (
        f'<section class="card" id="{key}"><h2>{chip_html} {html.escape(TITLES[key])}'
        f"{help_icon(INTROS.get(key))}</h2>{body}</section>"
    )


def said_answer(answer: str | None) -> str:
    """A headline of the text report as a card's answer: a sentence, its terms linked."""
    if not answer:
        return ""
    return TERMS.annotate(own_titles(html.escape(answer[:1].upper() + answer[1:]))) + "."


def chip_of(result: Report, key: str) -> str:
    """The chip of the section ``key``: what its answer found."""
    doc = result.document
    return chip(doc.statuses.get(key), key, doc.headlines.get(key) or "", WORDS.get(key))


def _warnings(markup: str) -> int:
    """How many warnings stand in ``markup``."""
    return markup.count('class="mark caution"') + markup.count('class="mark problem"')


def answered(answer: str, view: str, key: str, details: str) -> str:
    """``frame`` with the section's assumption and the warnings counted."""
    return frame(answer, view, ASSUMES.get(key, ""), details, _warnings(details))


def own_units(markup: str) -> str:
    """``markup`` in the words of the report's observations: its text, never its tags."""
    named = UNITS["words"], UNITS["one"]
    parts = re.split(r"(<[^>]*>)", markup)
    return "".join(p if p.startswith("<") else in_units(p, *named) for p in parts)


def repeats_of(result: Report) -> int:
    """The most biological repeats one condition shares with its control; without a comparison,
    those of the tables."""
    contrast, overview = result.results.get("contrast"), result.results.get("overview")
    if contrast is not None and len(contrast.table):
        return repeats_seen(contrast)
    return 0 if overview is None else int(overview.counts.get("repeats") or 0)


def use_words(result: Report) -> None:
    """Set this page's titles, "?" help, assumptions, chip words and terms in the report's words
    for its observations (tracks, patches)."""
    units, one = result.setup.unit_words, result.setup.unit_word
    in_fields = not no_field((result.settings or {}).get(UNIT_KEY))
    UNITS.update(words=units, one=one, in_fields=in_fields)
    named = {NEW_STATES: in_units(NEW_STATES_TITLE, units, one)}
    for held, new in (
        (TITLES, titles_for(units, one, in_fields) | named),
        (INTROS, intros_for(units, one) | {NEW_STATES: NEW_STATES_HELP}),
        (
            ASSUMES,
            assumes_for(units, one, repeats_of(result), in_fields, bool(result.setup.columns)),
        ),
        (WORDS, chip_words(result)),
    ):
        held.clear()
        held.update(new)
    TERMS.use(units, one, declared_unpaired(unpaired_code(result.settings)), in_fields)
