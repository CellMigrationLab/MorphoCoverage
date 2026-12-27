"""The frame of the HTML report's page (private; ``html_report``): the sections shown, the
menu, the glossary drawer, the texts carried as files, and the page around the cards with its
scripts.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from .._style import Status
from ..glossary import PHRASES, slug
from ._document import report_settings
from ._html_data import LINKED, json_island
from ._html_fields import NEW_STATES
from ._html_map_highlight import HIGHLIGHT_SCRIPT
from ._html_plotly import plotly_js
from ._html_plotly_script import PLOTLY_SCRIPT
from ._html_render import Terms
from ._html_script import SCRIPT
from ._html_sections import ORDER, hidden
from ._html_style import CSS
from ._result_answers import ANSWERS_CSV
from .retrospective import Report


def shown_sections(doc: Any, maps: bool, extra: Sequence[str] = ()) -> list[str]:
    """The sections on the page, in its order: the data, those the report answers, less those
    this design cannot answer (``hidden``), the maps when drawn (``maps``) and the ``extra``
    ones, whose content the caller holds."""
    held = {"overview", *extra, *(("dataset",) if maps else ())}
    statuses, headlines = doc.statuses, doc.headlines
    held |= {k for k in doc.sections if not hidden(statuses.get(k), headlines.get(k, ""))}
    return [key for key in ORDER if key in held]


# The cards every page has: two after the first section, two after the last.
FIRST, LAST = ("glance", "before-compare"), ("limits", "files")


def navigation(
    shown: Sequence[str],
    titles: Mapping[str, str],
    statuses: Mapping[str, Status | None],
    new_states: bool,
) -> str:
    """The menu: every section shown in the page's order, each with its marker, and the
    glossary; ``new_states``: their card follows the fields'."""
    keys = [k for key in shown for k in ((key, *FIRST) if key == "overview" else (key,))]
    if new_states:
        keys.insert(keys.index("inspect") + 1, NEW_STATES)
    links = {**titles, "glossary": "Glossary", NEW_STATES: "New kinds of cells?"}
    nav = ['<nav class="toc" aria-label="Sections"><h2>Report</h2>']
    for key in [*keys, LAST[0], "glossary", LAST[1]]:
        status = statuses.get(key)
        icon = "" if status is None else status.marker
        nav.append(
            f'<a href="#{key}"><span class="icon" aria-hidden="true">{icon}</span>'
            f"<span>{html.escape(links[key])}</span></a>"
        )
    return "".join([*nav, "</nav>"])


def _on_page(term: Any, text: str, terms: Terms) -> bool:
    """Whether the page's ``text`` (lower case, without tags) uses ``term``: its name or one
    of its phrases, whole."""
    names = (re.sub(r"\s*\(.*\)$", "", term.name), *PHRASES.get(term.name, ()))
    words = {word.lower() for n in names for word in (n, terms.words(n))}
    # "in" first: it rules most phrases out far sooner than the pattern.
    return any(w in text and re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", text) for w in words)


def glossary_drawer(page: str, terms: Terms, titled: Callable[[str], str]) -> str:
    """The glossary as a drawer on the side (opened by its tab, the sidebar and every
    underlined term), with a search; printed at the end of the page. Only the terms the
    page uses (``page``, its markup) are in it, their places under this page's titles
    (``titled``)."""
    # Not read: the tooltips (the glossary's own words) and a map's data (31 MB of numbers).
    page = re.sub(r'(?s)<span class="tip"[^>]*>.*?</span>|<script.*?</script>', " ", page)
    text = html.unescape(re.sub(r"<[^>]+>", " ", page)).lower()
    parts = [
        (
            '<button type="button" class="glossary-tab" aria-controls="glossary">Glossary'
            '</button><aside class="drawer" id="glossary" aria-label="Glossary" '
            'aria-hidden="true"><header><button type="button" class="close" '
            'aria-label="Close the glossary">×</button><h2>Glossary</h2><input type="search" '
            'placeholder="Search the terms" aria-label="Search the glossary"></header>'
            '<div class="drawer-body">'
        )
    ]
    section = None
    for term in (t for t in terms.glossary if _on_page(t, text, terms)):
        if term.section != section:
            if section is not None:
                parts.append("</dl>")
            section = term.section
            parts.append(f'<h3>{html.escape(section)}</h3><dl class="glossary">')
        refs = "; ".join(
            f'<a href="{html.escape(r.url)}" target="_blank" rel="noopener">'
            f"{html.escape(r.text)}</a>"
            if r.url
            else html.escape(r.text)
            for r in term.references
        )
        name, meaning, where = (terms.words(t) for t in (term.name, term.meaning, term.where))
        parts.append(
            f'<dt id="{slug(term)}">{html.escape(name)}</dt><dd>{html.escape(meaning)}'
            f'<span class="where">Where: {titled(html.escape(where))}.</span>'
            + (f'<span class="refs">See: {refs}</span>' if refs else "")
            + "</dd>"
        )
    parts.append("</dl></div></aside>")
    return "".join(parts)


def page_texts(result: Report) -> dict[str, str]:
    """The texts the page carries as files: the short and full reports, the feature
    discovery's tests, the answers for each feature and condition and the contrast table, as CSV,
    when there are."""
    texts = {
        "report_short.txt": result.summary() + "\n",
        "report_full.txt": result.summary(detail="full") + "\n",
    }
    if result.discovery is not None and len(result.discovery.tests):
        texts["feature_discovery.csv"] = result.discovery.tests.to_csv(
            index=False, lineterminator="\n"
        )
    answers = result.results.get("answers")
    if answers is not None and len(answers.table):  # the numbers of "What should I add?"
        texts[ANSWERS_CSV] = answers.table.to_csv(index=False, lineterminator="\n")
    if result.setup.contrast_table is not None:  # one row per test (owner, 2026-10-05)
        texts["contrasts.csv"] = result.setup.contrast_table.to_csv(
            index=False, lineterminator="\n"
        )
    return texts


def how_to_read(units: str, one: str, repeats: bool, in_fields: bool) -> str:
    """The fold-out under the page's title: what a card holds and how each thing is counted;
    ``repeats``: the tables name biological repeats."""
    said = [
        (
            "Each card has a question, the result, and what the result assumes. “Details” has the "
            "tests and the full tables. Underlined words open the glossary."
        ),
        ("A field (field of view, FOV) is one position that you imaged. " if in_fields else "")
        + ("A repeat is one independent experiment." if repeats else ""),
        (
            f"Each {one} is counted once, as its own measurement. A test on all {units} describes "
            f"the {units} measured and finds candidates. To claim that a difference is "
            "reproducible, you need at least 3 biological repeats."
        ),
        (
            "An adjusted p is corrected for the number of comparisons. A large p does not prove "
            "that there is no difference."
        ),
    ]
    lines = "".join(f"<p>{html.escape(line)}</p>" for line in said if line.strip())
    return f"<details><summary>How to read this report</summary>{lines}</details>"


def page_markup(
    title: str, nav: str, how: str, cards: list[str], files: dict[str, Any], ends: tuple[str, ...]
) -> str:
    """The page: its head and style, the menu, how to read it (``how``), the cards and the
    glossary drawer, then the files' data and the scripts (``ends``: the drawer, the plotly
    scripts and the version)."""
    drawer, plotly, version = ends
    linked = any(entry[1] == LINKED for entry in files.values())
    beside = " The larger files are in the figures folder beside it." if linked else ""
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"
        f'<div class="layout">{nav}<main>'
        '<header class="top"><button type="button" class="theme-toggle">Light / dark</button>'
        f"<h1>{html.escape(title)}</h1>"
        f'<p class="meta">Generated {stamp} by {html.escape(version)}.{beside}</p>{how}</header>'
        + "".join(cards)
        + "</main></div>"
        + drawer
        + '<script type="application/json" id="files-data">'
        + json_island(files)
        + f"</script><script>{SCRIPT}</script>"
        + plotly
        + "</body></html>"
    )


def plotly_scripts(specs: list[dict], embedding: bool) -> str:
    """plotly.js, the feature figures' data and the script that draws them; nothing when
    the page has no interactive figure."""
    if not specs and not embedding:
        return ""
    data = json_island(specs)
    return (
        f'<script type="application/json" id="feature-data">{data}</script>'
        f"<script>{plotly_js()}</script><script>{HIGHLIGHT_SCRIPT}{PLOTLY_SCRIPT}</script>"
    )


def settings_line(result: Report) -> str:
    """The report's closing settings sentence; empty without."""
    text = report_settings(result.settings)
    return text if text.startswith("Settings") else ""
